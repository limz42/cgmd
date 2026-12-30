#!/usr/bin/env python3
"""方案K 实验预检（无 GPU 也能跑）：判断是否满足启动条件。

检查项：MODEL_ROOT、3 个 venv、配置文件解析、scheme_k per-model 权重、
数据集 + gold DAG、A0 adapter（按 --a0_source）、judge 模型、关键脚本语法、GPU 状态（仅提示）。
输出 ✓/✗/⚠ 清单 + 最终 READY / NOT READY 判定。

用法：
  .venv/bin/python scripts/preflight_check.py                  # 检查默认（两模型×7数据集）
  .venv/bin/python scripts/preflight_check.py --models gemma --datasets MATH
  DDST_MODEL_ROOT=/new/path .venv/bin/python scripts/preflight_check.py
"""
import argparse, json, os, sys, ast, subprocess
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parent.parent
MODEL_ROOT = Path(os.environ.get("DDST_MODEL_ROOT", "/workspace/models"))

MODELS = {
    "gemma": {"model_name": "gemma-7b-it", "hf": "google/gemma-7b-it"},
    "mistral": {"model_name": "mistral-7b-it", "hf": "mistralai/Mistral-7B-Instruct-v0.3"},
}
DEFAULT_DATASETS = ["ANLI", "ARC", "CSQA", "Date", "GSM8K", "MATH", "SQA"]
A0_MULTI_TASK = "train/adapters/{model_name}/{dataset}/multi_task/final"
A0_SCHEMEA = "train/adapters/schemeA/{model_name}/A0/final"

# 检查结果：(级别, 消息)；级别 OK/WARN/FAIL
results = []
def ok(msg): results.append(("OK", msg))
def warn(msg): results.append(("WARN", msg))
def fail(msg): results.append(("FAIL", msg))


def check_env_model_root():
    """MODEL_ROOT 存在 + 含模型子目录。"""
    print(f"\n[1/8] MODEL_ROOT = {MODEL_ROOT}")
    if not MODEL_ROOT.exists():
        fail(f"MODEL_ROOT 不存在: {MODEL_ROOT}（用 env DDST_MODEL_ROOT 设置）")
        return
    ok(f"MODEL_ROOT 存在")
    for sub in ["google/gemma-7b-it", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3.5-4B"]:
        if (MODEL_ROOT / sub).exists(): ok(f"  模型存在: {sub}")
        else: fail(f"  模型缺失: {MODEL_ROOT / sub}")
    if "DDST_MODEL_ROOT" not in os.environ:
        warn("  未设置 env DDST_MODEL_ROOT（用默认值；迁移机器请设置）")


def check_venvs():
    """3 个 venv。"""
    print("[2/8] venv")
    for v in [".venv", ".venv-infer", ".venv-train"]:
        py = REPO / v / "bin" / "python"
        if py.exists(): ok(f"  {v}: {py}")
        else: fail(f"  {v} 缺失: {py}")


def check_configs(models):
    """配置文件解析 + scheme_k 段。"""
    print("[3/8] 配置文件")
    for cfg in ["configs/train/base.yaml", "configs/train/registry.yaml", "configs/eval/config.yaml"]:
        p = REPO / cfg
        if not p.exists(): fail(f"  缺失: {cfg}"); continue
        try: yaml.safe_load(open(p, encoding="utf-8")); ok(f"  解析 OK: {cfg}")
        except Exception as e: fail(f"  解析失败: {cfg}: {e}")
    print("[4/8] per-model scheme_k 权重")
    for mt in models:
        p = REPO / "train" / "config" / "models" / f"{MODELS[mt]['model_name']}.yaml"
        if not p.exists(): fail(f"  model yaml 缺失: {p}"); continue
        try:
            sk = yaml.safe_load(open(p, encoding="utf-8")).get("scheme_k", {})
        except Exception as e:
            fail(f"  {mt} yaml 解析失败: {e}"); continue
        if not sk: fail(f"  {mt} 缺 scheme_k 段"); continue
        hw, lr, kl = sk.get("high_weight"), sk.get("lr"), sk.get("kl_weight", 0.0)
        if hw is None or lr is None: fail(f"  {mt} scheme_k 缺 high_weight/lr (got hw={hw}, lr={lr})")
        else: ok(f"  {mt}: high_weight={hw}, lr={lr}, kl_weight={kl}")
        # model_name 应为相对（依赖 MODEL_ROOT）
        mn = yaml.safe_load(open(p, encoding="utf-8")).get("model", {}).get("model_name", "")
        if mn and os.path.isabs(mn): warn(f"  {mt} model_name 是绝对路径（建议改相对，依赖 MODEL_ROOT）")


def check_datasets(datasets):
    """数据集文件 + gold DAG。"""
    print("[5/8] 数据集 + gold DAG")
    ddir = REPO / "train" / "data" / "input"
    for d in datasets:
        f = ddir / f"{d}.json"
        if not f.exists(): fail(f"  {d}: 缺失 {f}"); continue
        try:
            data = json.load(open(f, encoding="utf-8"))
            data = data if isinstance(data, list) else data.get("data", [])
            s0 = data[0] if data else {}
            has = bool(s0.get("fused_dag") or s0.get("positive", {}).get("dag"))
            if has: ok(f"  {d}: {len(data)} 条, gold DAG ✓")
            else: fail(f"  {d}: 无 fused_dag/positive.dag（K judge 无法用）")
        except Exception as e: fail(f"  {d}: 读取失败 {e}")


def check_a0(models, datasets, a0_source, a0_retrain):
    """A0 adapter 存在性（按 a0_source）；a0_retrain=ensure/force 时缺失仅 WARN。"""
    print("[6/8] A0 基线 adapter")
    for mt in models:
        mn = MODELS[mt]["model_name"]
        for d in datasets:
            if a0_source == "schemeA":
                a0 = REPO / A0_SCHEMEA.format(model_name=mn)
            elif a0_source == "multi_task":
                a0 = REPO / A0_MULTI_TASK.format(model_name=mn, dataset=d)
            else:
                a0 = REPO / a0_source.format(model_name=mn, dataset=d)
            safetensors = a0 / "adapter_model.safetensors"
            if safetensors.exists(): ok(f"  {mt}/{d}: {a0.relative_to(REPO)}")
            elif a0_retrain in ("ensure", "force"):
                warn(f"  {mt}/{d}: A0 缺失，将由 --a0_retrain={a0_retrain} 训练: {a0.relative_to(REPO)}")
            else:
                fail(f"  {mt}/{d}: A0 缺失（--a0_retrain=skip 会跳过）: {a0.relative_to(REPO)}")


def check_scripts():
    """关键脚本语法。"""
    print("[7/8] 脚本语法")
    for s in ["scripts/run_schemeK_experiment.py", "scripts/schemeK_judge.py",
              "scripts/jlight_sample.py", "scripts/aggregate_multi_scheme.py",
              "train/train.py", "eval/src/evaluate.py"]:
        p = REPO / s
        if not p.exists(): fail(f"  缺失: {s}"); continue
        try: ast.parse(open(p, encoding="utf-8").read()); ok(f"  {s}")
        except SyntaxError as e: fail(f"  {s}: 语法错误 {e}")


def check_gpu():
    """GPU 状态（仅提示，不决定 READY）。"""
    print("[8/8] GPU 状态（提示）")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if out.returncode != 0: warn("  nvidia-smi 不可用"); return
        for line in out.stdout.strip().splitlines():
            idx, free, total = [x.strip() for x in line.split(",")]
            free_mb, total_mb = int(free), int(total)
            tag = "✓ 充裕" if free_mb >= 26000 else ("~ 可跑 eval/采样" if free_mb >= 19000 else "✗ 拥塞")
            print(f"    GPU{idx}: free={free_mb}MB / total={total_mb}MB  {tag}")
        ok("  GPU 检测完成（见上；驱动会耐心轮询等窗口）")
    except Exception as e:
        warn(f"  GPU 检测失败: {e}")


def main():
    ap = argparse.ArgumentParser(description="方案K 实验无卡预检")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--a0_source", default="multi_task", help="同驱动 --a0_source")
    ap.add_argument("--a0_retrain", default="skip", choices=["skip", "ensure", "force"])
    args = ap.parse_args()

    print("=" * 64)
    print(f"方案K 预检  models={args.models}  datasets={args.datasets}")
    print(f"a0_source={args.a0_source}  a0_retrain={args.a0_retrain}")
    print("=" * 64)
    check_env_model_root()
    check_venvs()
    check_configs(args.models)
    check_datasets(args.datasets)
    check_a0(args.models, args.datasets, args.a0_source, args.a0_retrain)
    check_scripts()
    check_gpu()

    # 汇总
    n_fail = sum(1 for lv, _ in results if lv == "FAIL")
    n_warn = sum(1 for lv, _ in results if lv == "WARN")
    n_ok = sum(1 for lv, _ in results if lv == "OK")
    print("\n" + "=" * 64)
    for lv, msg in results:
        if lv != "OK": print(f"  [{lv}] {msg}")
    print(f"\n汇总: ✓ {n_ok} OK / ⚠ {n_warn} WARN / ✗ {n_fail} FAIL")
    print("=" * 64)
    if n_fail == 0:
        print("判定: ✅ READY — 可启动实验（GPU 拥塞时驱动自动等窗口）")
        sys.exit(0)
    else:
        print("判定: ❌ NOT READY — 请修复上述 FAIL 项")
        sys.exit(1)


if __name__ == "__main__":
    main()
