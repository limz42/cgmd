#!/usr/bin/env python3
"""只重跑指定条件（默认 dag_val），其它条件原样保留。

输入用的是已保存的 rows（含每题实际注入的图），所以这是"同一输入再解码一次"，
可以直接当复现性检查看。

用法：
  CUDA_VISIBLE_DEVICES=0 python scripts/rerun_condition.py \
      --model-name google/gemma-7b-it --datasets GSM8K --conditions dag_val \
      --out-dir workspace/dag_val_table/v3-n1000/gemma-7b-it
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402
from src.evaluators import get_evaluator  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dagval", EVAL_ROOT / "context_test" / "src" / "dag_val_table.py")
dagval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dagval)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["GSM8K"])
    ap.add_argument("--conditions", nargs="+", default=["dag_val"],
                    choices=["zero_shot", "dag_gen", "dag_val", "dag_llama",
                             "dag_qwen", "dag_mistral"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = out_dir / f"_prev_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)
    client = VLLMClient(model_path=model_path, temperature=0.0,
                        max_tokens=args.max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True)
    print(f"[cfg] {model_path} cond={args.conditions} bs={args.batch_size}", flush=True)

    for ds in args.datasets:
        path = out_dir / f"{ds}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["rows"]
        instr = dagval.DATASET_INSTRUCT[ds]
        dag_tpl = (f"# Instruct\n{instr}\n{{hint}}\n\n# Question\n{{question}}\n\n"
                   f"# Causal Graph\n{{dag}}\n")

        shutil.copy2(path, backup_dir / f"{ds}.json")
        evaluator = get_evaluator(f"{ds}_test.json", client,
                                  template_path=str(dagval.TEMPLATE_DIR / "zero_shot.md"))

        for cond in args.conditions:
            if cond == "zero_shot":
                prompts = [dagval.render(
                    f"# Instruct\n{instr}\n\n# Question\n{{question}}\n", r["question"])
                    for r in rows]
            else:
                # dag_gen 的图不在 rows[i]["graphs"] 里，而是按位置存在 generated_dags
                if cond == "dag_gen":
                    gen = data.get("generated_dags") or [""] * len(rows)
                    g_list = [gen[i] if i < len(gen) else "" for i in range(len(rows))]
                else:
                    g_list = [r["graphs"].get(cond) or "" for r in rows]
                prompts = [dagval.render(dag_tpl, r["question"], g or "(no causal graph)")
                           for r, g in zip(rows, g_list)]

            t0 = time.time()
            resp = []
            for i in range(0, len(prompts), args.batch_size):
                resp.extend(client.generate_batch_with_chat(prompts[i:i + args.batch_size]))
                print(f"  [{ds}/{cond}] {min(i + args.batch_size, len(prompts))}/{len(prompts)}",
                      flush=True)
            res = dagval.score_all(evaluator, rows, resp)
            res["elapsed_s"] = round(time.time() - t0, 1)

            old = data["conditions"].get(cond, {})
            data["samples"][cond] = res["samples"]
            data["conditions"][cond] = {k: v for k, v in res.items() if k != "samples"}
            data.setdefault("reruns", []).append({
                "condition": cond, "at": stamp,
                "old_accuracy": old.get("accuracy"), "new_accuracy": res["accuracy"],
            })
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

            print(f"[{ds}/{cond}] old={old.get('accuracy', 0) * 100:.2f}% "
                  f"new={res['accuracy'] * 100:.2f}% ({res['correct']}/{res['total']})", flush=True)

    print(f"备份: {backup_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
