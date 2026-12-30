#!/usr/bin/env python3
"""让验证器模型 Qwen3-1.7B 自己答题（与 zero-shot 完全相同的提示与解码）。

用途：给 dag-val 表加一行"仅 Qwen3-1.7B 回答"，用来看验证器本身的解题能力。

题目与 key 取自 v3-n1000 的结果文件（两个学生共用同一批题），
输出 <out>/<DS>.json = {accuracy, correct, total, n, samples}。

用法：
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_verifier_zero_shot.py \
      --out workspace/dag_val_table/verifier_zero_shot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402
from src.evaluators import get_evaluator  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dagval", EVAL_ROOT / "context_test" / "src" / "dag_val_table.py")
dagval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dagval)

RUN_DIR = REPO_ROOT / "workspace" / "dag_val_table" / "v3-n1000"
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)
    client = VLLMClient(model_path=model_path, temperature=0.0,
                        max_tokens=args.max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True)
    print(f"[cfg] {model_path} zero-shot, batch={args.batch_size}", flush=True)

    summary = {}
    for ds in args.datasets:
        t0 = time.time()
        rows = json.loads((RUN_DIR / "gemma-7b-it" / f"{ds}.json")
                          .read_text(encoding="utf-8"))["rows"]
        instr = dagval.DATASET_INSTRUCT[ds]
        tpl = f"# Instruct\n{instr}\n\n# Question\n{{question}}\n"
        prompts = [dagval.render(tpl, r["question"]) for r in rows]

        resp = []
        for i in range(0, len(prompts), args.batch_size):
            resp.extend(client.generate_batch_with_chat(prompts[i:i + args.batch_size]))
            print(f"  [{ds}] {min(i + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)

        ev = get_evaluator(f"{ds}_test.json", client,
                           template_path=str(dagval.TEMPLATE_DIR / "zero_shot.md"))
        res = dagval.score_all(ev, rows, resp)
        res["n"] = len(rows)
        res["elapsed_s"] = round(time.time() - t0, 1)
        (out_dir / f"{ds}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[ds] = {"acc": res["accuracy"], "correct": res["correct"], "n": res["n"]}
        print(f"[{ds}] {res['accuracy'] * 100:.2f}% ({res['correct']}/{res['n']}) "
              f"{res['elapsed_s']}s", flush=True)

    (out_dir / "_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
