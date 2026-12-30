#!/usr/bin/env python3
"""Re-eval GSM8K/MATH/Date with max_tokens=2048 (fixes the 512 truncation artifact),
then regenerate the full 14-result summary (CSQA/SQA/ARC/ANLI keep their existing results)."""
import json, os, subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
INFER_VENV = str(REPO / ".venv-infer" / "bin" / "python")
WS = REPO / "workspace"
REDATASETS = ["GSM8K", "MATH", "Date"]
ALL_DATASETS = ["GSM8K", "CSQA", "MATH", "SQA", "ARC", "ANLI", "Date"]
TEST_SIZES = {"SQA": 229, "CSQA": 1221, "ARC": 1172, "MATH": 5000,
              "GSM8K": 1319, "ANLI": 1200, "Date": 169}
EVAL_CAP = 1500
MAX_TOKENS = 2048
MODELS = {"gemma-7b-it": "google/gemma-7b-it",
          "mistral-7b-it": "mistralai/Mistral-7B-Instruct-v0.3"}
ENV = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_VISIBLE_DEVICES": "0"}


def log(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def eval_one(model_key, model_name, dataset):
    lora = REPO / "train" / "adapters" / model_key / dataset / "multi_task" / "final"
    n = min(TEST_SIZES[dataset], EVAL_CAP)
    cmd = [INFER_VENV, "src/evaluate.py",
           "--config", str(REPO / "configs" / "eval" / "config.yaml"),
           "--model-base-path", "/workspace/models",
           "--model-name", model_name, "--use-lora", "--lora-path", str(lora),
           "--datasets", f"{dataset}_test.json", "--max-samples", str(n),
           "--temperature", "0.0", "--max-tokens", str(MAX_TOKENS),
           "--gpu-memory-utilization", "0.5", "--max-model-len", "4096"]
    logf = (WS / f"reeval_{model_key}_{dataset}.log").open("w")
    log(f"EVAL {model_key}/{dataset} (n={n}, max_tokens={MAX_TOKENS})")
    rc = subprocess.run(cmd, cwd=str(REPO / "eval"), env=ENV,
                        stdout=logf, stderr=subprocess.STDOUT).returncode
    log(f"  done rc={rc}")


def read_result(dataset, model_name):
    rj = REPO / "eval" / "results" / f"{dataset}_test" / model_name / "eval_lora_template" / "final" / "results.json"
    if not rj.exists():
        return None
    d = json.loads(rj.read_text())
    if isinstance(d, list) and d:
        x = d[0]
        return {"dataset": dataset, "model": None, "total": x.get("total_samples"),
                "correct": x.get("correct"), "accuracy": x.get("accuracy"),
                "elapsed": x.get("elapsed_seconds")}
    return None


def summarize():
    results = []
    for model_key, model_name in MODELS.items():
        for ds in ALL_DATASETS:
            r = read_result(ds, model_name)
            if r:
                r["model"] = model_key
                results.append(r)
    (WS / "experiment_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    by_model = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    lines = ["# 实验结果：combined-only 任务（max_tokens=2048 重评 GSM8K/MATH/Date）", "",
             f"生成时间: {datetime.now():%Y-%m-%d %H:%M}", "",
             "| 模型 | 数据集 | 样本数 | 正确 | 准确率 | 耗时(s) |",
             "|---|---|---|---|---|---|"]
    for model in MODELS:
        for r in sorted(by_model.get(model, []), key=lambda x: ALL_DATASETS.index(x["dataset"])):
            lines.append(f"| {model} | {r['dataset']} | {r['total']} | {r['correct']} | "
                         f"{r['accuracy']:.4f} | {r['elapsed']:.0f} |")
    out = "\n".join(lines) + "\n"
    (WS / "results_summary.md").write_text(out)
    print("\n" + out)


def main():
    log(f"=== RE-EVAL (max_tokens={MAX_TOKENS}) on {REDATASETS} ===")
    for model_key, model_name in MODELS.items():
        for ds in REDATASETS:
            eval_one(model_key, model_name, ds)
    log("=== REGENERATE SUMMARY (all 14) ===")
    summarize()
    log("=== DONE ===")


if __name__ == "__main__":
    main()
