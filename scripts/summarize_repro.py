#!/usr/bin/env python3
"""汇总复现实验的评测结果，打印与论文 Table 1/2 的对照表。

扫描 `eval/results/GSM8K_test/google/gemma-7b-it/*/final/results.json`，
按模板名识别变体，并读取论文数值做逐行对照。

用法：
    python scripts/summarize_repro.py
    python scripts/summarize_repro.py --dataset GSM8K_test
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# 论文 Table 2（Gemma-7B-Instruct, GSM8K 列）与 Table 1（Full 行）
PAPER = {
    "SKD": 52.24,
    "w/o DMASW": 55.45,
    "w/o multi-task": 58.76,
    "Full (CGMD)": 72.51,
}

# 模板名 -> 变体名（本仓库复现时使用）
VARIANT_OF = {
    "eval_lora_template_A0": "A0（归档 stage-1，500 子集）",
    "eval_lora_template_A0_full": "A0（归档 stage-1，全集）",
    "eval_lora_template_K": "DMASW（stage-2 1200 样本，500 子集）",
    "eval_lora_template_K_full": "DMASW（stage-2 全量 5948，全集）",
    "eval_lora_template_stage1_fused": "stage-1 论文口径（fused + multi_loss，全集）",
    "eval_lora_template": "其它/历史运行",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="GSM8K_test")
    ap.add_argument("--model", default="google/gemma-7b-it")
    ap.add_argument("--root", default=str(REPO / "eval" / "results"))
    args = ap.parse_args()

    base = os.path.join(args.root, args.dataset, args.model)
    rows = []
    for p in sorted(glob.glob(os.path.join(base, "*", "final", "results.json"))):
        env = p.split(os.sep)[-3]
        try:
            s = json.load(open(p))[0]
        except Exception:
            continue
        dm = {}
        dmp = os.path.join(os.path.dirname(p), "dag_metrics.json")
        if os.path.exists(dmp):
            dm = json.load(open(dmp))
        rows.append({
            "template": env,
            "variant": VARIANT_OF.get(env, env),
            "n": s.get("total_samples"),
            "correct": s.get("correct"),
            "acc": s.get("accuracy", 0.0) * 100,
            "parse": dm.get("dag_parse_rate"),
            "acyclic": dm.get("dag_acyclic_rate"),
            "edges": dm.get("dag_avg_edges"),
        })

    print("=" * 104)
    print(f"复现结果汇总 — {args.dataset} / {args.model}")
    print("=" * 104)
    print(f"{'variant':<48}{'n':>6}{'correct':>9}{'acc%':>8}{'parse':>8}{'acyclic':>9}{'edges':>7}")
    for r in rows:
        def f(v, fmt="{:.2f}"):
            return fmt.format(v) if isinstance(v, (int, float)) else "-"
        print(f"{r['variant']:<48}{str(r['n']):>6}{str(r['correct']):>9}"
              f"{r['acc']:>8.2f}{f(r['parse']):>8}{f(r['acyclic']):>9}{f(r['edges']):>7}")

    print("\n" + "-" * 104)
    print("论文（Gemma-7B-Instruct / GSM8K）")
    print("-" * 104)
    for k, v in PAPER.items():
        print(f"  {k:<20}{v:>8.2f}")
    # 只统计样本数 >=100 的运行，避免 20 样本冒烟跑污染「最高」
    solid = [r for r in rows if isinstance(r["n"], int) and r["n"] >= 100]
    best = max((r["acc"] for r in solid), default=0.0)
    if rows:
        print(f"\n本次最高（任一变体）: {best:.2f}%   论文 Full: {PAPER['Full (CGMD)']:.2f}%"
              f"   gap: {best - PAPER['Full (CGMD)']:+.2f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
