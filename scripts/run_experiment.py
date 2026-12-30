#!/usr/bin/env python3
"""
Batch experiment: combined-only task training on 7 datasets x 2 models, then eval.

Orchestration:
  1. Train gemma-7b-it (GPU0) and mistral-7b-it (GPU1) IN PARALLEL.
     Each runs its 7 datasets sequentially via train.py's cartesian product.
  2. After BOTH finish, eval each (model, dataset) on its test set
     (full set if <=1500 samples, else sampled to 1500).
  3. Aggregate accuracy into workspace/results_summary.md + .json.

Driven by configs/train/base.yaml (tasks: combined-only). Registry already has
both models + 7 datasets registered. GPU pinning via per-process registry files
(set_gpu_device overrides CUDA_VISIBLE_DEVICES, so we swap registry gpu blocks).

Usage:
  nohup .venv/bin/python scripts/run_experiment.py > workspace/experiment.log 2>&1 &
"""
from __future__ import annotations
import json, os, subprocess, sys, time, shutil
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAIN_VENV = str(REPO / ".venv-train" / "bin" / "python")
INFER_VENV = str(REPO / ".venv-infer" / "bin" / "python")
WS = REPO / "workspace"
WS.mkdir(exist_ok=True)

DATASETS = ["GSM8K", "CSQA", "MATH", "SQA", "ARC", "ANLI", "Date"]
MODELS = {
    "gemma-7b-it": "google/gemma-7b-it",
    "mistral-7b-it": "mistralai/Mistral-7B-Instruct-v0.3",
}
EVAL_CAP = 1500
TEST_SIZES = {"SQA": 229, "CSQA": 1221, "ARC": 1172, "MATH": 5000,
              "GSM8K": 1319, "ANLI": 1200, "Date": 169}
EVAL_ENV = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_VISIBLE_DEVICES": "0"}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def make_gpu_registry(gpu_id: int) -> Path:
    """Clone configs/train/registry.yaml into workspace/ with a single-GPU block."""
    import yaml
    src = yaml.safe_load((REPO / "configs" / "train" / "registry.yaml").read_text())
    src["gpu"] = {"available_gpus": [gpu_id], "default_gpu": gpu_id, "oom_retry_wait_minutes": 20}
    out = WS / f"registry_gpu{gpu_id}.yaml"
    out.write_text(yaml.safe_dump(src, allow_unicode=True, sort_keys=False))
    return out


# --------------------------------------------------------------------- train
def train_one(model: str, gpu_id: int, registry: Path) -> subprocess.Popen:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id),
           "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    cmd = [TRAIN_VENV, "train.py",
           "--base_config", str(REPO / "configs" / "train" / "base.yaml"),
           "--registry", str(registry),
           "--model", model, "--no_gpu_fallback"]
    logf = (WS / f"train_{model}.log").open("w")
    log(f"TRAIN start: {model} on GPU{gpu_id} -> log train_{model}.log")
    return subprocess.Popen(cmd, cwd=str(REPO / "train"), env=env,
                            stdout=logf, stderr=subprocess.STDOUT)


def run_training() -> bool:
    reg0 = make_gpu_registry(0)
    reg1 = make_gpu_registry(1)
    procs = [
        train_one("gemma-7b-it", 0, reg0),
        train_one("mistral-7b-it", 1, reg1),
    ]
    ok = True
    for model, p in zip(["gemma-7b-it", "mistral-7b-it"], procs):
        rc = p.wait()
        log(f"TRAIN done: {model} rc={rc}")
        ok = ok and (rc == 0)
    return ok


# ----------------------------------------------------------------------- eval
def eval_one(model_key: str, model_name: str, dataset: str) -> dict | None:
    lora = REPO / "train" / "adapters" / model_key / dataset / "multi_task" / "final"
    if not lora.exists():
        log(f"EVAL skip {model_key}/{dataset}: no adapter dir")
        return None
    n = min(TEST_SIZES[dataset], EVAL_CAP)
    cmd = [INFER_VENV, "src/evaluate.py",
           "--config", str(REPO / "configs" / "eval" / "config.yaml"),
           "--model-base-path", "/workspace/models",
           "--model-name", model_name,
           "--use-lora", "--lora-path", str(lora),
           "--datasets", f"{dataset}_test.json",
           "--max-samples", str(n),
           "--temperature", "0.0", "--max-tokens", "512",
           "--gpu-memory-utilization", "0.5", "--max-model-len", "4096"]
    log(f"EVAL start: {model_key}/{dataset} (n={n})")
    rc = subprocess.run(cmd, cwd=str(REPO / "eval"), env=EVAL_ENV,
                        stdout=(WS / f"eval_{model_key}_{dataset}.log").open("w"),
                        stderr=subprocess.STDOUT).returncode
    log(f"EVAL done: {model_key}/{dataset} rc={rc}")
    return read_eval_result(dataset, model_name)


def read_eval_result(dataset: str, model_name: str) -> dict | None:
    # results path: eval/results/{ds}_test/{model_name}/eval_lora_template/final/results.json
    rj = REPO / "eval" / "results" / f"{dataset}_test" / model_name / "eval_lora_template" / "final" / "results.json"
    if not rj.exists():
        return None
    data = json.loads(rj.read_text())
    if isinstance(data, list) and data:
        d = data[0]
        return {"dataset": dataset, "total": d.get("total_samples"),
                "correct": d.get("correct"), "accuracy": d.get("accuracy"),
                "elapsed": d.get("elapsed_seconds")}
    return None


def run_eval() -> list[dict]:
    results = []
    for model_key, model_name in MODELS.items():
        for ds in DATASETS:
            r = eval_one(model_key, model_name, ds)
            if r:
                r["model"] = model_key
                results.append(r)
    return results


# ------------------------------------------------------------------ summarize
def summarize(results: list[dict]) -> None:
    (WS / "experiment_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))
    # markdown table
    by_model: dict[str, list] = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    lines = ["# 实验结果：combined-only 任务", "",
             f"生成时间: {datetime.now():%Y-%m-%d %H:%M}", "",
             "| 模型 | 数据集 | 样本数 | 正确 | 准确率 | 耗时(s) |",
             "|---|---|---|---|---|---|"]
    for model in MODELS:
        for r in sorted(by_model.get(model, []), key=lambda x: DATASETS.index(x["dataset"])):
            lines.append(f"| {model} | {r['dataset']} | {r['total']} | {r['correct']} | "
                         f"{r['accuracy']:.4f} | {r['elapsed']:.0f} |")
    out = "\n".join(lines) + "\n"
    (WS / "results_summary.md").write_text(out)
    print("\n" + out)


# ----------------------------------------------------------------------- main
def main():
    t0 = time.time()
    log("=== STAGE 1: TRAIN (parallel, 2 GPUs) ===")
    train_ok = run_training()
    if not train_ok:
        log("WARNING: training had non-zero exit; continuing to eval on whatever adapters exist")
    log(f"=== STAGE 2: EVAL (sequential, GPU0, cap={EVAL_CAP}) ===  elapsed {time.time()-t0:.0f}s")
    results = run_eval()
    log(f"=== STAGE 3: SUMMARIZE ===  elapsed {time.time()-t0:.0f}s")
    summarize(results)
    log(f"=== DONE: {len(results)} eval results, total {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
