#!/usr/bin/env python3
"""方案A 实验驱动：A0(baseline) vs A1(结构token加权) × gemma/mistral，GPU0/GPU1 并行。

每个模型流（顺序）：train A0 → eval A0 → train A1 → eval A1
两个模型流并行（gemma→GPU0, mistral→GPU1）。全部完成后跑离线 DAG 指标并出对比表。

用法（repo 根）：
  nohup .venv/bin/python scripts/run_schemeA.py > workspace/schemeA.log 2>&1 &
  # 或同步前台：
  .venv/bin/python scripts/run_schemeA.py --max_eval_samples 500 --train_samples 500 --num_epochs 2
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

VENV_TRAIN = REPO / ".venv-train" / "bin" / "python"
VENV_INFER = REPO / ".venv-infer" / "bin" / "python"
MODEL_BASE = "/workspace/models"

STREAMS = {
    "gemma-7b-it": {
        "gpu": "0",
        "hf_name": "google/gemma-7b-it",
    },
    "mistral-7b-it": {
        "gpu": "1",
        "hf_name": "mistralai/Mistral-7B-Instruct-v0.3",
    },
}
VARIANTS = ["A0", "A1"]


def run(cmd, log_path, env=None, cwd=None):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {' '.join(str(c) for c in cmd)}\n      -> log: {log_path}")
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                              cwd=str(cwd) if cwd else str(REPO))
    if proc.returncode != 0:
        print(f"[FAIL rc={proc.returncode}] {log_path}")
        return False
    return True


TRAIN_PY = REPO / "train" / "train.py"
EVAL_PY = REPO / "eval" / "src" / "evaluate.py"
BASE_CFG = REPO / "configs" / "train" / "base.yaml"
REGISTRY = REPO / "configs" / "train" / "registry.yaml"
EVAL_CFG = REPO / "configs" / "eval" / "config.yaml"
TRAIN_CWD = REPO / "train"
EVAL_CWD = REPO / "eval"


def train_cmd(model, variant, gpu, train_samples, num_epochs, out_root):
    is_a1 = variant == "A1"
    out_dir = str(out_root / model / variant)
    cmd = [
        str(VENV_TRAIN), str(TRAIN_PY),
        "--base_config", str(BASE_CFG),
        "--registry", str(REGISTRY),
        "--model", model, "--dataset", "MATH",
        "--num_epochs", str(num_epochs),
        "--train_samples", str(train_samples),
        "--no_gpu_fallback",
        "--gpu", gpu,                       # 指定物理GPU（驱动 set_gpu_device，避免被 default_gpu=0 覆盖）
        "--output_dir", out_dir,
    ]
    if is_a1:
        cmd.append("--structure_weighted")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    return cmd, env, TRAIN_CWD, out_dir


def eval_cmd(model, variant, gpu, hf_name, adapter_final, max_eval_samples, out_root):
    # 用 per-variant 模板名区分结果目录（内容相同）；--template 只给文件名，eval 内部拼 template_dir
    template = f"eval_lora_template_{variant}.txt"
    cmd = [
        str(VENV_INFER), str(EVAL_PY),
        "--config", str(EVAL_CFG),
        "--model-base-path", MODEL_BASE,
        "--model-name", hf_name,
        "--use-lora", "--lora-path", str(adapter_final),
        "--datasets", "MATH_test.json",
        "--template", template,
        "--max-samples", str(max_eval_samples),
        "--temperature", "0.0",
        "--max-tokens", "2048",
        "--gpu-memory-utilization", "0.5",
        "--max-model-len", "4096",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, VLLM_USE_FLASHINFER_SAMPLER="0")
    return cmd, env, EVAL_CWD


def eval_results_path(hf_name, variant):
    template_name = f"eval_lora_template_{variant}"
    return REPO / "eval/results/MATH_test" / hf_name / template_name / "final" / "results.json"


def stream(model, cfg, args, out_root, log_root):
    gpu = cfg["gpu"]
    hf_name = cfg["hf_name"]
    results = {}
    for variant in VARIANTS:
        tcmd, tenv, tcwd, out_dir = train_cmd(model, variant, gpu, args.train_samples, args.num_epochs, out_root)
        adapter_final = Path(out_dir) / "final"
        ok_t = run(tcmd, log_root / f"train_{model}_{variant}.log", env=tenv, cwd=tcwd)
        if not ok_t or not adapter_final.exists():
            print(f"[{model}/{variant}] 训练失败，跳过 eval")
            results[variant] = None
            continue
        ecmd, eenv, ecwd = eval_cmd(model, variant, gpu, hf_name, adapter_final, args.max_eval_samples, out_root)
        ok_e = run(ecmd, log_root / f"eval_{model}_{variant}.log", env=eenv, cwd=ecwd)
        rpath = eval_results_path(hf_name, variant)
        results[variant] = str(rpath) if (ok_e and rpath.exists()) else None
    return results


def aggregate(all_results, log_root):
    """跑离线 DAG 指标，输出对比表。"""
    print("\n" + "=" * 70)
    print("方案A 结果汇总")
    print("=" * 70)
    rows = []
    for model, vr in all_results.items():
        for variant, rpath in vr.items():
            if not rpath:
                rows.append({"model": model, "variant": variant, "accuracy": None,
                             "dag_acyclic_rate": None, "dag_avg_edges": None, "results_path": None})
                continue
            ana = subprocess.run(
                [str(REPO / ".venv" / "bin" / "python"), "eval/script/analyze_schemeA_dag.py",
                 "--results", rpath, "--tag", f"{model}-{variant}"],
                cwd=str(REPO), capture_output=True, text=True)
            # 直接读 dag_metrics.json
            mp = Path(rpath).parent / "dag_metrics.json"
            m = json.load(open(mp)) if mp.exists() else {}
            rows.append({
                "model": model, "variant": variant,
                "accuracy": m.get("accuracy"),
                "dag_acyclic_rate": m.get("dag_acyclic_rate"),
                "dag_avg_edges": m.get("dag_avg_edges"),
                "dag_avg_nodes": m.get("dag_avg_nodes"),
                "dag_parse_rate": m.get("dag_parse_rate"),
                "results_path": rpath,
            })
            print(ana.stdout)
    # 对比表
    print("=" * 70)
    print(f"{'model':<16}{'variant':<8}{'accuracy':>10}{'acyclic':>10}{'avg_edges':>11}{'avg_nodes':>11}")
    print("-" * 70)
    for r in rows:
        def fmt(x, p=".4f"):
            return f"{x:{p}}" if isinstance(x, (int, float)) else "  N/A "
        print(f"{r['model']:<16}{r['variant']:<8}{fmt(r['accuracy']):>10}{fmt(r['dag_acyclic_rate']):>10}"
              f"{fmt(r['dag_avg_edges'],'.2f'):>11}{fmt(r['dag_avg_nodes'],'.2f'):>11}")
    out = log_root / "schemeA_summary.json"
    json.dump(rows, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n汇总写入: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_samples", type=int, default=500)
    ap.add_argument("--num_epochs", type=int, default=2)
    ap.add_argument("--max_eval_samples", type=int, default=500)
    ap.add_argument("--models", nargs="+", default=list(STREAMS.keys()),
                    help="只跑部分模型，如 --models gemma-7b-it")
    args = ap.parse_args()

    out_root = REPO / "train/adapters/schemeA"
    log_root = REPO / "workspace/schemeA"
    log_root.mkdir(parents=True, exist_ok=True)

    # 两个模型流并行
    import concurrent.futures
    selected = {m: STREAMS[m] for m in args.models}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as ex:
        futures = {ex.submit(stream, m, c, args, out_root, log_root): m for m, c in selected.items()}
        all_results = {}
        for fut in concurrent.futures.as_completed(futures):
            m = futures[fut]
            all_results[m] = fut.result()
    print(f"\n全部训练+eval 完成，耗时 {((time.time()-t0)/60):.1f} 分钟")
    aggregate(all_results, log_root)


if __name__ == "__main__":
    main()
