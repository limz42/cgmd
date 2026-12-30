#!/usr/bin/env python3
"""
方案K 大规模编排器: 7 数据集 x 2 模型，逐 (model,dataset) 完成 sample→judge→train→eval。

镜像 run_experiment.py 的「按模型并行、每模型内数据集顺序」结构。
两流并行: gemma→GPU0, mistral→GPU1；每流内 7 数据集顺序执行。

GPU 耐心轮询: 每步前 poll 目标 GPU free ≥ 阈值才跑（拥塞环境必需）。
Resume: 产物已存在则跳过对应步骤。

Usage:
  # 全量跑（默认两模型 x 7 数据集 x 500 nqs x 500 eval）
  nohup .venv/bin/python scripts/run_schemeK_experiment.py > workspace/schemeK/experiment.log 2>&1 &
  setsid .venv/bin/python scripts/run_schemeK_experiment.py >> workspace/schemeK/experiment.log 2>&1 < /dev/null &

  # 只跑 gemma + MATH
  .venv/bin/python scripts/run_schemeK_experiment.py --models gemma --datasets MATH

  # 覆盖 GPU 分配
  .venv/bin/python scripts/run_schemeK_experiment.py --gpu_gemma 1 --gpu_mistral 0

  # 大规模采样/eval
  .venv/bin/python scripts/run_schemeK_experiment.py --nqs 1000 --eval_samples 1500
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ──────────────────────────── 常量 ────────────────────────────

REPO = Path(__file__).resolve().parent.parent

# 模型存储根目录：唯一需在迁移机器上设置的全局路径。通过 env var DDST_MODEL_ROOT 覆盖。
# 默认指向当前机器路径（向后兼容）。模型路径 = MODEL_ROOT / <org/model 相对>。
MODEL_ROOT = os.environ.get("DDST_MODEL_ROOT", "/workspace/models")

# 3 个 venv
INFER_VENV = str(REPO / ".venv-infer" / "bin" / "python")
TRAIN_VENV = str(REPO / ".venv-train" / "bin" / "python")
BASE_VENV = str(REPO / ".venv" / "bin" / "python")

# 工作目录
WS = REPO / "workspace" / "schemeK"
WS.mkdir(parents=True, exist_ok=True)

# 模型配置字典（仅结构信息；per-model 权重 high_weight/lr/kl_weight 由 model yaml 的 scheme_k 段配置）
# main() 启动时从 yaml 读取 scheme_k.kl_weight 填入 cfg["kl_weight"]（用于 GPU 阈值判定）。
MODELS = {
    "gemma": {
        "model_name": "gemma-7b-it",           # train.py --model 值
        "hf_name": "google/gemma-7b-it",        # evaluate.py --model-name 值；也是 MODEL_ROOT 下的相对路径
        "base_path": os.path.join(MODEL_ROOT, "google/gemma-7b-it"),
    },
    "mistral": {
        "model_name": "mistral-7b-it",
        "hf_name": "mistralai/Mistral-7B-Instruct-v0.3",
        "base_path": os.path.join(MODEL_ROOT, "mistralai/Mistral-7B-Instruct-v0.3"),
    },
}

# 默认数据集（7 个，均有 positive.dag）
DEFAULT_DATASETS = ["ANLI", "ARC", "CSQA", "Date", "GSM8K", "MATH", "SQA"]

# 测试集大小（eval 采样上限参考）
TEST_SIZES = {
    "SQA": 229, "CSQA": 1221, "ARC": 1172, "MATH": 5000,
    "GSM8K": 1319, "ANLI": 1200, "Date": 169,
}

# GPU 轮询阈值 (MiB)
GPU_THRESH_INFER = 19000   # 采样 / judge / eval (vLLM enforce_eager + gpu_mem 0.45)
GPU_THRESH_TRAIN = 26000   # 训练 (QLoRA)
GPU_THRESH_TRAIN_KL = 30000  # 训练 + KL 锚定（多一个冻结 ref model，约 +8GB）
GPU_POLL_INTERVAL = 150   # 秒（仿 wait_and_run_K_stage2.sh 的 sleep 150）

# 路径模板
A0_ADAPTER_TPL_DEFAULT = "train/adapters/{model_name}/{dataset}/multi_task/final"
A0_ADAPTER_TPL_SCHEMEA = "train/adapters/schemeA/{model_name}/A0/final"
DATA_INPUT_TPL = "train/data/input/{dataset}.json"
JUDGE_PATH = os.path.join(MODEL_ROOT, "Qwen/Qwen3.5-4B")


# ──────────────────────────── 工具函数 ────────────────────────────

def resolve_a0_path(a0_source: str, model_name: str, dataset: str) -> Path:
    """根据 --a0_source 预设或自定义模板解析 A0 adapter 的绝对路径。

    预设:
      "multi_task" → train/adapters/{model_name}/{dataset}/multi_task/final
      "schemeA"     → train/adapters/schemeA/{model_name}/A0/final（忽略 dataset）
    自定义: 包含 {model_name} 和/或 {dataset} 的模板字符串。
    """
    if a0_source == "schemeA":
        return REPO / A0_ADAPTER_TPL_SCHEMEA.format(model_name=model_name)
    elif a0_source == "multi_task":
        return REPO / A0_ADAPTER_TPL_DEFAULT.format(model_name=model_name, dataset=dataset)
    else:
        # 自定义模板（可能含 {model_name} 和/或 {dataset}）
        return REPO / a0_source.format(model_name=model_name, dataset=dataset)


def log(msg: str, log_file: Path | None = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_file:
        with log_file.open("a") as f:
            f.write(line + "\n")


def poll_gpu(gpu_id: int, threshold_mb: int, label: str = "", log_file: Path | None = None) -> None:
    """耐心轮询: 等待指定 GPU free ≥ threshold 才返回。"""
    while True:
        free = 0
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu_id)],
                timeout=10,
            )
            free = int(out.strip())
        except Exception:
            pass
        if free >= threshold_mb:
            log(f"GPU{gpu_id} free={free}MB ≥ {threshold_mb}MB, OK ({label})", log_file)
            return
        log(f"GPU{gpu_id} free={free}MB < {threshold_mb}MB, wait... ({label})", log_file)
        time.sleep(GPU_POLL_INTERVAL)


def cleanup_orphans(log_file: Path | None = None) -> None:
    """清理 vLLM/训练孤儿进程。按 PID 精确杀，避免 pkill -f 自匹配。"""
    try:
        # vLLM EngineCore 孤儿
        out = subprocess.check_output(
            ["ps", "-eo", "pid,args"],
            timeout=5,
        ).decode(errors="replace")
        for line in out.splitlines():
            if "VLLM::EngineCore" in line and "run_schemeK_experiment" not in line:
                pid = int(line.split()[0])
                try:
                    os.kill(pid, 9)
                    log(f"Killed orphan vLLM pid={pid}", log_file)
                except ProcessLookupError:
                    pass
    except Exception:
        pass


def run_cmd(cmd: list[str], cwd: str, env: dict[str, str], label: str, log_file: Path) -> int:
    """运行子进程，stdout/stderr 写 log_file，返回 rc。"""
    with log_file.open("a") as lf:
        lf.write(f"===== [{datetime.now():%Y-%m-%d %H:%M:%S}] RUN: {label} =====\n")
        lf.write(f"  cmd: {' '.join(cmd)}\n")
        lf.write(f"  cwd: {cwd}\n\n")
    log(f"START: {label}")
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env,
        stdout=log_file.open("a"),
        stderr=subprocess.STDOUT,
    )
    rc = proc.wait()
    log(f"END: {label} rc={rc}")
    return rc


# ──────────────────────────── 步骤 A: 采样 ────────────────────────────

def step_a_sample(model_tag: str, cfg: dict, dataset: str, nqs: int, gpu_id: int, a0_source: str, log_file: Path) -> bool:
    """Step A: 从 A0 adapter greedy 采样 DAG（jlight_sample --keep_all）。"""
    gen_path = WS / f"gen_dag_{model_tag}_{dataset}.json"
    if gen_path.exists():
        log(f"  [A] SKIP: {gen_path} exists")
        return True

    a0 = resolve_a0_path(a0_source, cfg["model_name"], dataset)
    data_path = str(REPO / DATA_INPUT_TPL.format(dataset=dataset))
    if not a0.exists():
        log(f"  [A] SKIP: A0 adapter not found: {a0}")
        return False
    if not Path(data_path).exists():
        log(f"  [A] SKIP: data input not found: {data_path}")
        return False

    poll_gpu(gpu_id, GPU_THRESH_INFER, f"{model_tag}/{dataset} sample", log_file)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    cmd = [
        INFER_VENV, str(REPO / "scripts" / "jlight_sample.py"),
        "--base", cfg["base_path"],
        "--adapter", str(a0),
        "--data", data_path,
        "--n", "1",
        "--temp", "0",
        "--keep_all",
        "--nqs", str(nqs),
        "--gpu_mem", "0.45",
        "--output", str(gen_path),
    ]
    rc = run_cmd(cmd, str(REPO), env, f"Sample {model_tag}/{dataset}", log_file)
    cleanup_orphans(log_file)
    return rc == 0 and gen_path.exists()


# ──────────────────────────── 步骤 B: Judge ────────────────────────────

def step_b_judge(model_tag: str, cfg: dict, dataset: str, judge_path: str, gpu_id: int, log_file: Path) -> bool:
    """Step B: judge 逐对比对，输出 missing_pairs。"""
    gen_path = WS / f"gen_dag_{model_tag}_{dataset}.json"
    missing_path = WS / f"missing_pairs_{model_tag}_{dataset}.json"
    if missing_path.exists():
        log(f"  [B] SKIP: {missing_path} exists")
        return True

    if not gen_path.exists():
        log(f"  [B] SKIP: gen_dag not found: {gen_path}")
        return False

    data_path = str(REPO / DATA_INPUT_TPL.format(dataset=dataset))

    poll_gpu(gpu_id, GPU_THRESH_INFER, f"{model_tag}/{dataset} judge", log_file)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    cmd = [
        INFER_VENV, str(REPO / "scripts" / "schemeK_judge.py"),
        "--judge", judge_path,
        "--generated", str(gen_path),
        "--gold", data_path,
        "--output", str(missing_path),
        "--gpu_mem", "0.45",
        "--spot_check", "0",
    ]
    rc = run_cmd(cmd, str(REPO), env, f"Judge {model_tag}/{dataset}", log_file)
    cleanup_orphans(log_file)
    return rc == 0 and missing_path.exists()


# ──────────────────────────── 步骤 C: 训练 K ────────────────────────────

def step_c_train(model_tag: str, cfg: dict, dataset: str, gpu_id: int, a0_source: str, log_file: Path) -> bool:
    """Step C: Stage-2 从 A0 续训 1 epoch（missing 对加权）。"""
    missing_path = WS / f"missing_pairs_{model_tag}_{dataset}.json"
    adapter_dir = REPO / "train" / "adapters" / "schemeK" / model_tag / dataset
    final_dir = adapter_dir / "final"

    if final_dir.exists():
        log(f"  [C] SKIP: {final_dir} exists")
        return True

    if not missing_path.exists():
        log(f"  [C] SKIP: missing_pairs not found: {missing_path}")
        return False

    a0 = resolve_a0_path(a0_source, cfg["model_name"], dataset)
    if not a0.exists():
        log(f"  [C] SKIP: A0 adapter not found: {a0}")
        return False

    _kl = cfg.get("kl_weight", 0.0)
    thresh = GPU_THRESH_TRAIN_KL if _kl > 0 else GPU_THRESH_TRAIN
    poll_gpu(gpu_id, thresh, f"{model_tag}/{dataset} train" + (" (+KL)" if _kl > 0 else ""), log_file)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        TRAIN_VENV, "train.py",
        "--base_config", str(REPO / "configs" / "train" / "base.yaml"),
        "--registry", str(REPO / "configs" / "train" / "registry.yaml"),
        "--model", cfg["model_name"],
        "--dataset", dataset,
        "--missing_pairs", str(missing_path),
        # high_weight / lr / kl_weight 不传 CLI —— train.py 自动从 model yaml 的 scheme_k 段读取（per-model 个性化）
        "--cap", "0.25",
        "--init_adapter", str(a0),
        "--num_epochs", "1",
        "--no_gpu_fallback",
        "--gpu", str(gpu_id),
        "--output_dir", str(adapter_dir),
    ]
    rc = run_cmd(cmd, str(REPO / "train"), env, f"Train {model_tag}/{dataset}", log_file)
    cleanup_orphans(log_file)
    return rc == 0 and final_dir.exists()


# ──────────────────────────── 步骤 D: Eval ────────────────────────────

def step_d_eval(model_tag: str, cfg: dict, dataset: str, eval_samples: int, gpu_id: int, log_file: Path) -> bool:
    """Step D: eval K adapter → results.json → analyze_schemeA_dag.py → dag_metrics.json。"""
    adapter_final = REPO / "train" / "adapters" / "schemeK" / model_tag / dataset / "final"
    if not adapter_final.exists():
        log(f"  [D] SKIP: adapter not found: {adapter_final}")
        return False

    # eval 结果目录
    hf = cfg["hf_name"]
    tmpl_dir = f"eval_lora_template_K"
    dag_metrics_path = REPO / "eval" / "results" / f"{dataset}_test" / hf / tmpl_dir / "final" / "dag_metrics.json"
    if dag_metrics_path.exists():
        log(f"  [D] SKIP: dag_metrics exists: {dag_metrics_path}")
        return True

    poll_gpu(gpu_id, GPU_THRESH_INFER, f"{model_tag}/{dataset} eval", log_file)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    cmd = [
        INFER_VENV, "src/evaluate.py",
        "--config", str(REPO / "configs" / "eval" / "config.yaml"),
        "--model-base-path", MODEL_ROOT,
        "--model-name", hf,
        "--use-lora",
        "--lora-path", str(adapter_final),
        "--datasets", f"{dataset}_test.json",
        "--template", "eval_lora_template_K.txt",
        "--max-samples", str(eval_samples),
        "--temperature", "0.0",
        "--max-tokens", "2048",
        "--gpu-memory-utilization", "0.45",
        "--max-model-len", "2048",
        "--enforce-eager",
    ]
    rc = run_cmd(cmd, str(REPO / "eval"), env, f"Eval {model_tag}/{dataset}", log_file)
    cleanup_orphans(log_file)

    # 运行 analyze_schemeA_dag.py
    results_json = REPO / "eval" / "results" / f"{dataset}_test" / hf / tmpl_dir / "final" / "results.json"
    if results_json.exists():
        analyze_cmd = [
            BASE_VENV, str(REPO / "eval" / "script" / "analyze_schemeA_dag.py"),
            "--results", str(results_json),
            "--tag", f"{model_tag}-K-{dataset}",
        ]
        run_cmd(analyze_cmd, str(REPO / "eval"), dict(os.environ), f"Analyze dag {model_tag}/{dataset}", log_file)

    return dag_metrics_path.exists()


# ──────────────────────────── Step 0: A0 ensure/retrain ────────────────────────────

def step_0_ensure_a0(
    model_tag: str,
    cfg: dict,
    dataset: str,
    gpu_id: int,
    a0_source: str,
    a0_retrain: str,
    log_file: Path,
) -> bool:
    """Step 0: 确保 A0 adapter 存在。根据 --a0_retrain 模式决定行为。

    "skip"  : 不存在→return False（后续 Step A SKIP）；存在→True。
    "ensure": 存在→True；不存在→训练 Stage-1 标准 SFT（无 K 标志）→成功且 final 存在→True。
    "force" : 删旧 final→训练 Stage-1→True/False。
    """
    a0_path = resolve_a0_path(a0_source, cfg["model_name"], dataset)
    final_dir = a0_path  # resolve_a0_path 已指向 final

    if a0_retrain == "skip":
        if final_dir.exists():
            return True
        log(f"  [A0] SKIP (a0_retrain=skip): A0 not found: {a0_path}")
        return False

    if a0_retrain == "force":
        if final_dir.exists():
            log(f"  [A0] FORCE: 删除旧 A0: {a0_path}")
            shutil.rmtree(str(final_dir), ignore_errors=True)

    # a0_retrain in ("ensure", "force") → 需要训练
    if final_dir.exists():
        log(f"  [A0] EXISTS (skip train): {a0_path}")
        return True

    log(f"  [A0] 训练 Stage-1 标准 SFT → {a0_path}")
    # 确定 output_dir: a0_path 的父目录（去掉 /final）
    if a0_path.name == "final":
        output_dir = a0_path.parent
    else:
        output_dir = a0_path
    output_dir.mkdir(parents=True, exist_ok=True)

    poll_gpu(gpu_id, GPU_THRESH_TRAIN, f"{model_tag}/{dataset} A0 train", log_file)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        TRAIN_VENV, "train.py",
        "--base_config", str(REPO / "configs" / "train" / "base.yaml"),
        "--registry", str(REPO / "configs" / "train" / "registry.yaml"),
        "--model", cfg["model_name"],
        "--dataset", dataset,
        "--no_gpu_fallback",
        "--gpu", str(gpu_id),
        "--output_dir", str(output_dir),
    ]
    rc = run_cmd(cmd, str(REPO / "train"), env, f"A0 Train {model_tag}/{dataset}", log_file)
    cleanup_orphans(log_file)

    ok = final_dir.exists()
    if not ok:
        log(f"  [A0] FAIL: Stage-1 训练后 final 不存在: {a0_path} (rc={rc})")
    return ok


# ──────────────────────────── 单模型流水线 ────────────────────────────

def run_model_pipeline(
    model_tag: str,
    cfg: dict,
    datasets: list[str],
    gpu_id: int,
    nqs: int,
    eval_samples: int,
    judge_path: str,
    a0_source: str,
    a0_retrain: str,
    main_log: Path,
) -> list[str]:
    """执行单模型的全部 (dataset) 流水线，返回完成的 dataset 列表。"""
    completed = []
    for dataset in datasets:
        log_file = WS / f"run_{model_tag}_{dataset}.log"
        log(f"═══ {model_tag}/{dataset} ═══", main_log)

        # Step 0: 确保 A0 存在
        ok = step_0_ensure_a0(model_tag, cfg, dataset, gpu_id, a0_source, a0_retrain, log_file)
        if not ok:
            log(f"  {model_tag}/{dataset}: FAIL at Step 0 (A0)", main_log)
            continue

        # Step A: 采样
        ok = step_a_sample(model_tag, cfg, dataset, nqs, gpu_id, a0_source, log_file)
        if not ok:
            log(f"  {model_tag}/{dataset}: FAIL at Step A", main_log)
            continue

        # Step B: judge
        ok = step_b_judge(model_tag, cfg, dataset, judge_path, gpu_id, log_file)
        if not ok:
            log(f"  {model_tag}/{dataset}: FAIL at Step B", main_log)
            continue

        # Step C: 训练
        ok = step_c_train(model_tag, cfg, dataset, gpu_id, a0_source, log_file)
        if not ok:
            log(f"  {model_tag}/{dataset}: FAIL at Step C", main_log)
            continue

        # Step D: eval
        ok = step_d_eval(model_tag, cfg, dataset, eval_samples, gpu_id, log_file)
        if not ok:
            log(f"  {model_tag}/{dataset}: FAIL at Step D", main_log)
            continue

        log(f"  {model_tag}/{dataset}: ALL DONE ✓", main_log)
        completed.append(dataset)

    return completed


# ──────────────────────────── 可选: A0 baseline eval ────────────────────────────

def run_a0_baseline_eval(
    model_tag: str,
    cfg: dict,
    datasets: list[str],
    gpu_id: int,
    eval_samples: int,
    a0_source: str,
    main_log: Path,
) -> None:
    """可选：为 A0 baseline 生成 dag_metrics（用于后续 A0 vs K 对比）。"""
    for dataset in datasets:
        hf = cfg["hf_name"]
        tmpl_dir = "eval_lora_template_A0"
        dag_metrics_path = REPO / "eval" / "results" / f"{dataset}_test" / hf / tmpl_dir / "final" / "dag_metrics.json"
        if dag_metrics_path.exists():
            log(f"  [A0 baseline] SKIP {model_tag}/{dataset}: dag_metrics exists", main_log)
            continue

        a0_final = resolve_a0_path(a0_source, cfg["model_name"], dataset)
        if not a0_final.exists():
            log(f"  [A0 baseline] SKIP {model_tag}/{dataset}: no A0 adapter", main_log)
            continue

        results_json = REPO / "eval" / "results" / f"{dataset}_test" / hf / tmpl_dir / "final" / "results.json"
        if results_json.exists() and not dag_metrics_path.exists():
            # results.json 存在但 dag_metrics 不存在，跑 analyze
            log(f"  [A0 baseline] Analyze dag {model_tag}/{dataset}", main_log)
            analyze_cmd = [
                BASE_VENV, str(REPO / "eval" / "script" / "analyze_schemeA_dag.py"),
                "--results", str(results_json),
                "--tag", f"{model_tag}-A0-{dataset}",
            ]
            subprocess.run(analyze_cmd, cwd=str(REPO / "eval"), capture_output=True)
            continue

        # results.json 也不存在，需要跑 eval
        poll_gpu(gpu_id, GPU_THRESH_INFER, f"{model_tag}/{dataset} A0 eval", main_log)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
        cmd = [
            INFER_VENV, "src/evaluate.py",
            "--config", str(REPO / "configs" / "eval" / "config.yaml"),
            "--model-base-path", MODEL_ROOT,
            "--model-name", hf,
            "--use-lora",
            "--lora-path", str(a0_final),
            "--datasets", f"{dataset}_test.json",
            "--template", "eval_lora_template_A0.txt",
            "--max-samples", str(eval_samples),
            "--temperature", "0.0",
            "--max-tokens", "2048",
            "--gpu-memory-utilization", "0.45",
            "--max-model-len", "2048",
            "--enforce-eager",
        ]
        log_file = WS / f"run_{model_tag}_{dataset}_A0.log"
        rc = run_cmd(cmd, str(REPO / "eval"), env, f"Eval A0 {model_tag}/{dataset}", log_file)
        cleanup_orphans(main_log)

        if results_json.exists():
            analyze_cmd = [
                BASE_VENV, str(REPO / "eval" / "script" / "analyze_schemeA_dag.py"),
                "--results", str(results_json),
                "--tag", f"{model_tag}-A0-{dataset}",
            ]
            subprocess.run(analyze_cmd, cwd=str(REPO / "eval"), capture_output=True)


# ──────────────────────────── main ────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="方案K大规模编排: 7数据集×2模型 sample→judge→train→eval")
    ap.add_argument("--models", nargs="+", choices=["gemma", "mistral"], default=["gemma", "mistral"],
                    help="要跑的模型 (default: gemma mistral)")
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    help="数据集列表 (default: ANLI ARC CSQA Date GSM8K MATH SQA)")
    ap.add_argument("--nqs", type=int, default=500, help="采样数 (default: 500)")
    ap.add_argument("--eval_samples", type=int, default=500, help="eval 样本数 (default: 500)")
    ap.add_argument("--judge", default=JUDGE_PATH, help="judge 模型路径")
    ap.add_argument("--gpu_gemma", type=int, default=0, help="gemma 绑定 GPU (default: 0)")
    ap.add_argument("--gpu_mistral", type=int, default=1, help="mistral 绑定 GPU (default: 1)")
    ap.add_argument("--skip_A0_eval", type=bool, default=True,
                    help="跳过 A0 baseline eval (default: True)")
    ap.add_argument("--parallel_models", type=bool, default=True,
                    help="True=两模型并行(ThreadPoolExecutor), False=串行(一个模型跑完再跑下一个) (default: True)")
    ap.add_argument("--a0_source", default="multi_task",
                    help='A0 来源预设/模板: "multi_task"(默认) | "schemeA" | 自定义含{model_name}/{dataset}的模板')
    ap.add_argument("--a0_retrain", default="skip", choices=["skip", "ensure", "force"],
                    help='A0 baseline 重训模式: "skip"(默认,不存在则跳过) | "ensure"(不存在则训Stage-1) | "force"(总是重训)')
    # 注：per-model 权重（high_weight/lr/kl_weight）由 model yaml 的 scheme_k 段配置，无需 CLI。
    args = ap.parse_args()

    # 从 model yaml 的 scheme_k 段读取 per-model kl_weight（用于 GPU 阈值判定 + 日志）
    import yaml as _yaml
    for _mt in args.models:
        _cfg = MODELS[_mt]
        _yp = REPO / "train" / "config" / "models" / f"{_cfg['model_name']}.yaml"
        _sk = {}
        if _yp.exists():
            _sk = _yaml.safe_load(open(_yp, encoding="utf-8")).get("scheme_k", {}) or {}
        _cfg["kl_weight"] = float(_sk.get("kl_weight", 0.0) or 0.0)
        _cfg["scheme_k"] = _sk

    main_log = WS / "experiment.log"

    log("=" * 60, main_log)
    log(f"方案K大规模实验启动", main_log)
    log(f"  模型: {args.models}", main_log)
    log(f"  数据集: {args.datasets}", main_log)
    log(f"  nqs={args.nqs}, eval_samples={args.eval_samples}", main_log)
    log(f"  GPU分配: gemma→{args.gpu_gemma}, mistral→{args.gpu_mistral}", main_log)
    log(f"  parallel_models={args.parallel_models}", main_log)
    log(f"  a0_source={args.a0_source}, a0_retrain={args.a0_retrain}", main_log)
    log(f"  skip_A0_eval={args.skip_A0_eval}", main_log)
    for _mt in args.models:
        _sk = MODELS[_mt].get("scheme_k", {})
        log(f"  {_mt} per-model 权重(from yaml): high_weight={_sk.get('high_weight')}, "
            f"lr={_sk.get('lr')}, kl_weight={_sk.get('kl_weight')}", main_log)
    log("=" * 60, main_log)

    gpu_map = {"gemma": args.gpu_gemma, "mistral": args.gpu_mistral}

    # 并行或串行执行两模型流
    results_all: dict[str, list[str]] = {}

    def _run_one_stream(mt: str) -> list[str]:
        """执行单个模型流（供并行/串行复用）。"""
        cfg = MODELS[mt]
        gpu = gpu_map[mt]
        log(f"提交流: {mt} → GPU{gpu}", main_log)
        return run_model_pipeline(
            mt, cfg, args.datasets, gpu,
            args.nqs, args.eval_samples, args.judge,
            args.a0_source, args.a0_retrain, main_log,
        )

    if args.parallel_models and len(args.models) > 1:
        # 并行模式（现有行为）
        with ThreadPoolExecutor(max_workers=len(args.models)) as executor:
            futures = {}
            for mt in args.models:
                fut = executor.submit(_run_one_stream, mt)
                futures[fut] = mt

            for fut in as_completed(futures):
                mt = futures[fut]
                try:
                    completed = fut.result()
                    results_all[mt] = completed
                    log(f"流 {mt} 完成: {len(completed)}/{len(args.datasets)} datasets: {completed}", main_log)
                except Exception as e:
                    log(f"流 {mt} 异常: {e}", main_log)
    else:
        # 串行模式
        for mt in args.models:
            try:
                completed = _run_one_stream(mt)
                results_all[mt] = completed
                log(f"流 {mt} 完成: {len(completed)}/{len(args.datasets)} datasets: {completed}", main_log)
            except Exception as e:
                log(f"流 {mt} 异常: {e}", main_log)

    # 可选: A0 baseline eval
    if not args.skip_A0_eval:
        log("\n===== A0 Baseline Eval =====", main_log)
        for mt in args.models:
            cfg = MODELS[mt]
            gpu = gpu_map[mt]
            run_a0_baseline_eval(mt, cfg, args.datasets, gpu, args.eval_samples, args.a0_source, main_log)

    # 聚合（自动调用 aggregate_multi_scheme.py）
    log("\n===== 聚合结果 =====", main_log)
    agg_cmd = [sys.executable, str(REPO / "scripts" / "aggregate_multi_scheme.py")]
    subprocess.run(agg_cmd, capture_output=True)

    log("\n===== 实验完成 =====", main_log)
    for mt in args.models:
        ds_done = results_all.get(mt, [])
        log(f"  {mt}: {len(ds_done)}/{len(args.datasets)} completed: {ds_done}", main_log)


if __name__ == "__main__":
    main()
