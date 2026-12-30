#!/usr/bin/env python3
"""对 dag-val 表做逐题配对检验：dag_val 与其它条件的差值是否显著。

七集等权平均；每个数据集的差值标准误用该集逐题差分的方差估计，
再按 1/7 权重合成（与表里的 Avg 列口径一致）。

用法：
  python scripts/paired_dag_significance.py --root workspace/dag_val_table/v3-n1000
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
CONDS = ["dag_qwen", "dag_llama", "dag_mistral", "zero_shot", "dag_gen"]


def vec(data: dict, cond: str) -> list[int]:
    return [1 if s["is_correct"] else 0 for s in data["samples"][cond]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table/v2")
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    args = ap.parse_args()

    root = Path(args.root)
    for model in args.models:
        files = {ds: root / model / f"{ds}.json" for ds in DATASETS}
        if not all(p.exists() for p in files.values()):
            print(f"[skip] {model}: 结果不全")
            continue
        data = {ds: json.loads(p.read_text(encoding="utf-8")) for ds, p in files.items()}
        print(f"\n## {model}\n")
        print("| 对比 | 差值(pp) | SE | z | 逐集差值(pp) |")
        print("|---|---|---|---|---|")
        for cond in CONDS:
            diffs, ses = [], []
            for ds in DATASETS:
                a, b = vec(data[ds], "dag_val"), vec(data[ds], cond)
                n = len(a)
                d = [x - y for x, y in zip(a, b)]
                m = sum(d) / n
                var = sum((x - m) ** 2 for x in d) / max(n - 1, 1)
                diffs.append(m)
                ses.append(math.sqrt(var / n))
            m = sum(diffs) / len(diffs)
            se = math.sqrt(sum(s * s for s in ses)) / len(ses)
            per = " ".join(f"{x * 100:+.1f}" for x in diffs)
            star = "**" if abs(m / se) >= 1.96 else ""
            print(f"| dag_val − {cond} | {star}{m * 100:+.2f}{star} | {se * 100:.2f} | "
                  f"{m / se:.2f} | {per} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
