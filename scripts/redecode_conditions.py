#!/usr/bin/env python3
"""把规范结果里指定的条件"用同一批输入重新解码一遍"（只换解码，不换图、不重做验证）。

用途：某个格上 dag_gen_<gen> > dag_<gen> 时，先确认它是不是解码抖动——把这两列各重解码一次，
图仍取 rows 里已经记录的那张（与上一次逐字相同），因此两列之间的差纯属调度噪声。

  python scripts/redecode_conditions.py --student google/gemma-7b-it \
      --canonical workspace/dag_val_table/v4-studentverify/gemma-7b-it \
      --datasets SQA GSM8K --conditions dag_gen_qwen dag_qwen \
      --backup-dir workspace/dag_val_table/backup_v4_before_v7
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dvt = _load("dag_val_table", REPO / "eval" / "context_test" / "src" / "dag_val_table.py")


def main() -> int:
    ap = argparse.ArgumentParser(description="同一批图上重解码指定条件")
    ap.add_argument("--student", required=True)
    ap.add_argument("--canonical", required=True, help="目录：<canonical>/<DS>.json")
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--model-base-path", default="/workspace/models")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.43)
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    root = Path(args.canonical)
    model_path = (str(Path(args.model_base_path) / args.student)
                  if args.model_base_path else args.student)
    print(f"[cfg] {model_path} conds={args.conditions} ds={args.datasets}", flush=True)
    client = dvt.VLLMClient(model_path=model_path, temperature=0.0,
                            max_tokens=args.max_tokens,
                            gpu_memory_utilization=args.gpu_memory_utilization,
                            max_model_len=args.max_model_len, enforce_eager=True)
    evaluators = {ds: dvt.get_evaluator(f"{ds}_test.json", client,
                                        template_path=str(dvt.TEMPLATE_DIR / "zero_shot.md"))
                  for ds in args.datasets}

    for ds in args.datasets:
        path = root / f"{ds}.json"
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = d["rows"]
        instr = dvt.DATASET_INSTRUCT[ds]
        dag_tpl = (f"# Instruct\n{instr}\n{{hint}}\n\n# Question\n{{question}}\n\n"
                   f"# Causal Graph\n{{dag}}\n")
        if args.backup_dir:
            bd = Path(args.backup_dir)
            bd.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(path, bd / f"{root.name}__{ds}.{stamp}.json")

        history = d.setdefault("redecode", [])
        for cond in args.conditions:
            prompts = [dvt.render(dag_tpl, r["question"],
                                  (r.get("graphs") or {}).get(cond)
                                  or "(no causal graph)") for r in rows]
            t0 = time.time()
            resp = dvt.chunked_generate(client, prompts, args.batch_size, f"{ds}/{cond}")
            res = dvt.score_all(evaluators[ds], rows, resp)
            old = (d.get("conditions", {}).get(cond) or {}).get("accuracy")
            d.setdefault("conditions", {})[cond] = {k: v for k, v in res.items()
                                                    if k != "samples"}
            d.setdefault("samples", {})[cond] = res["samples"]
            print(f"  [{ds}/{cond}] acc={res['accuracy'] * 100:.2f}% "
                  f"（上次 {old * 100:.2f}%） {time.time() - t0:.0f}s", flush=True)
            history.append({"condition": cond, "dataset": ds,
                            "old_accuracy": old, "new_accuracy": res["accuracy"],
                            "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "tag": args.tag, "batch_size": args.batch_size})
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [{ds}] 写入 {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
