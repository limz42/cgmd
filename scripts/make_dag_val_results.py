#!/usr/bin/env python3
"""把 n=1000 的 dag-val 结果导出成干净的结果集（表格 md/csv）。

只读 `workspace/dag_val_table/v3-n1000/<model>/<DS>.json`，不重新推理。
输出目录应当只放最终产物：table.md / table.csv / figure-*.png / README.md。

用法：
  python scripts/make_dag_val_results.py \
      --root workspace/dag_val_table/v3-n1000 \
      --out ../results/dag-val --decimals 1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
ROWS = [
    ("Zero-shot", "zero_shot"),
    ("DAG-gen (llama)", "dag_gen"),
    ("DAG-gen (qwen)", "dag_gen_qwen"),
    ("DAG-gen (mistral)", "dag_gen_mistral"),
    ("DAG-val (fused, 3 teachers)", "dag_val"),
    ("DAG-val (llama)", "dag_llama"),
    ("DAG-val (qwen)", "dag_qwen"),
    ("DAG-val (mistral)", "dag_mistral"),
]
NAMES = {"gemma-7b-it": "Gemma-7B-Instruct", "mistral-7b": "Mistral-7B-Instruct"}


def load(root: Path, model: str) -> dict[str, dict]:
    out = {}
    for ds in DATASETS:
        p = root / model / f"{ds}.json"
        if p.exists():
            out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table/v3-n1000")
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--out", default="../results/dag-val")
    ap.add_argument("--decimals", type=int, default=1)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = lambda x: f"{x:.{args.decimals}f}"  # noqa: E731

    data = {m: load(root, m) for m in args.models}
    data = {m: d for m, d in data.items() if d}
    if not data:
        raise SystemExit(f"{root} 下没有结果")

    ds_list = [d for d in DATASETS if all(d in v for v in data.values())]
    ns = {d: next(iter(data.values()))[d]["n"] for d in ds_list}

    # ---- markdown
    lines = [
        "# DAG-augmented inference: zero-shot vs injected dependency graphs",
        "",
        f"Inference **n per dataset**: "
        + ", ".join(f"{d} {ns[d]}" for d in ds_list)
        + ". Greedy decoding, base checkpoints (no fine-tuning, no adapter), "
        "chat template, 128 prompts per vLLM call.",
        "",
    ]
    for model, d in data.items():
        lines.append(f"## {NAMES.get(model, model)}")
        lines.append("")
        lines.append("| Condition | " + " | ".join(ds_list) + " | Avg |")
        lines.append("|---" * (len(ds_list) + 2) + "|")
        for label, cond in ROWS:
            cells, accs = [], []
            for ds in ds_list:
                c = d[ds]["conditions"].get(cond)
                if not c:
                    cells.append("–")
                    continue
                cells.append(fmt(c["accuracy"] * 100))
                accs.append(c["accuracy"])
            lines.append(f"| {label} | " + " | ".join(cells)
                         + f" | {fmt(sum(accs) / len(accs) * 100) if accs else '–'} |")
        lines.append("")

    # ---- verification failure rates
    lines += [
        "## Verification failure rate",
        "",
        "Share of questions for which that generator produced **no** candidate that passed "
        "executability verification; those cells receive the generator's last graph, unverified.",
        "",
        "| Generator | " + " | ".join(ds_list) + " | Overall |",
        "|---" * (len(ds_list) + 2) + "|",
    ]
    verify = {ds: (next(iter(data.values()))[ds].get("verify_fail") or {}) for ds in ds_list}
    total_n = sum(ns.values())
    for name, key in (("Qwen3.5-4B", "qwen"),
                      ("Llama-3.1-8B", "llama"),
                      ("Mistral-7B", "mistral")):
        cells, tot = [], 0
        for ds in ds_list:
            v = verify[ds].get(key, 0)
            tot += v
            cells.append(fmt(v / ns[ds] * 100))
        lines.append(f"| {name} | " + " | ".join(cells)
                     + f" | {fmt(tot / total_n * 100)} |")
    lines.append("")

    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- csv（长表，便于画图/复查）
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "dataset", "n", "accuracy_pct"])
        for model, d in data.items():
            for label, cond in ROWS:
                for ds in ds_list:
                    c = d[ds]["conditions"].get(cond)
                    if c:
                        w.writerow([NAMES.get(model, model), cond, ds, c["total"],
                                    fmt(c["accuracy"] * 100)])

    print("\n".join(lines))
    print(f"\n写入: {out/'table.md'}  {out/'table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
