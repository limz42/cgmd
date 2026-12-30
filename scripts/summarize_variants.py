#!/usr/bin/env python3
"""汇总验证器变体实验（v12）：每个变体一套 11 行 × 7 数据集 × 2 学生，抽出 4 个 dag-val 行做对比。

用法：
  python scripts/summarize_variants.py \
      --variant student=workspace/dag_val_table/v12-student \
      --variant self=workspace/dag_val_table/v12-self \
      --variant qwen17b=workspace/dag_val_table/v10-dagval-1202 \
      --variant qwen4b=workspace/dag_val_table/v12-qwen4b \
      --variant qwen9b=workspace/dag_val_table/v12-qwen9b \
      --out ../results/dag-val-1202-variants
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUD = [("gemma-7b-it", "Gemma-7B-Instruct"), ("mistral-7b", "Mistral-7B-Instruct")]
ROWS = [("DAG-val (llama)", "dag_llama", "#5f9c4a"),
        ("DAG-val (qwen)", "dag_qwen", "#a1659a"),
        ("DAG-val (mistral)", "dag_mistral", "#e0a01f"),
        ("DAG-val (fused)", "dag_val", "#2f5d9e")]
VARIANTS = [("student", "Student self-verify"), ("selfgen", "Generator self-verify"),
            ("qwen17b", "Qwen3-1.7B"), ("qwen4b", "Qwen3.5-4B"), ("qwen9b", "Qwen3.5-9B")]


def acc(payload: dict, cond: str):
    c = (payload.get("conditions") or {}).get(cond)
    if not c or c.get("accuracy") is None:
        return None
    return c["accuracy"] * 100.0, c.get("total")


def wavg(pairs):
    num = den = 0
    for v, n in pairs:
        if v is None:
            continue
        num += v * n
        den += n
    return None if not den else num / den


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True, help="tag=dir，顺序即呈现顺序")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = [v.split("=", 1) for v in args.variant]
    LBL = dict(VARIANTS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {}  # tag -> short -> ds -> payload
    for tag, d in variants:
        data[tag] = {}
        for short, _ in STUD:
            data[tag][short] = {}
            for ds in DS:
                p = Path(d) / short / f"{ds}.json"
                if p.exists():
                    data[tag][short][ds] = json.loads(p.read_text(encoding="utf-8"))

    # ---- 长表 ----
    rows = []
    for tag, _ in variants:
        for short, _ in STUD:
            for _lbl, cond, _col in ROWS:
                for ds in DS:
                    payload = data[tag][short].get(ds)
                    if not payload:
                        continue
                    r = acc(payload, cond)
                    if r is None:
                        continue
                    v, n = r
                    rows.append({"verifier": tag, "student": short, "condition": cond,
                                 "dataset": ds, "n": n, "accuracy_pct": round(v, 2)})
    with open(out / "table-verifier-variants.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["verifier", "student", "condition", "dataset",
                                          "n", "accuracy_pct"])
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 markdown：每学生一块，行=验证器，列=4 个 dag-val 行（7 集加权）+ CGMD 的 7 集 ----
    lines = ["# 验证器变体（7 数据集，加权平均，单位 %）", "",
             "n = SQA 1000 / CSQA 1000 / ARC 1000 / MATH 514 / GSM8K 1000 / ANLI 883 / Date 199；"
             "`—` = 该格未跑。", ""]
    for short, title in STUD:
        lines.append(f"## {title}")
        lines.append("")
        head = "| 验证器 | " + " | ".join(LBL[t] for t, _ in variants) + " |"
        lines.append(head)
        lines.append("|---" * (len(variants) + 1) + "|")
        # 行 = 4 个 dag-val 条件，列 = 5 个验证器
        for lbl, cond, _col in ROWS:
            cells = []
            for tag, _ in variants:
                pairs = [(acc(data[tag][short][ds], cond)[0], acc(data[tag][short][ds], cond)[1])
                         if ds in data[tag][short] and acc(data[tag][short][ds], cond) else (None, 1)
                         for ds in DS]
                a = wavg(pairs)
                cells.append("—" if a is None else f"{a:.1f}")
            lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
        # CGMD 的逐数据集
        lines.append("")
        lines.append("CGMD（fused）逐数据集：")
        lines.append("")
        lines.append("| 验证器 | " + " | ".join(DS) + " | Avg |")
        lines.append("|---" * (len(DS) + 2) + "|")
        for tag, _ in variants:
            cells = []
            for ds in DS:
                payload = data[tag][short].get(ds)
                r = acc(payload, "dag_val") if payload else None
                cells.append("—" if not r else f"{r[0]:.1f}")
            pairs = [(acc(data[tag][short][ds], "dag_val")[0], acc(data[tag][short][ds], "dag_val")[1])
                     if ds in data[tag][short] and acc(data[tag][short][ds], "dag_val") else (None, 1)
                     for ds in DS]
            a = wavg(pairs)
            lines.append(f"| {LBL[tag]} | " + " | ".join(cells) + f" | {'—' if a is None else f'{a:.1f}'} |")
        lines.append("")
    (out / "table-verifier-variants.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- 图：两学生子图，x=验证器，分组柱=4 个 dag-val 行 ----
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.2))
    x = np.arange(len(variants))
    w = 0.2
    for ax, (short, title) in zip(axes, STUD):
        for i, (lbl, cond, col) in enumerate(ROWS):
            vals = []
            for tag, _ in variants:
                pairs = [(acc(data[tag][short][ds], cond)[0], acc(data[tag][short][ds], cond)[1])
                         if ds in data[tag][short] and acc(data[tag][short][ds], cond) else (None, 1)
                         for ds in DS]
                vals.append(wavg(pairs))
            xs = [xi + (i - 1.5) * w for xi in x]
            ys = [np.nan if v is None else v for v in vals]
            ax.bar(xs, ys, width=w, color=col, label=lbl, edgecolor="#333", linewidth=0.5)
            for xi, y in zip(xs, ys):
                if not np.isnan(y):
                    ax.text(xi, y + 0.4, f"{y:.1f}", ha="center", va="bottom", fontsize=8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANTS[[v[0] for v in variants].index(t)][1]
                            for t, _ in variants], fontsize=11)
        ax.set_ylabel(title, fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=9, ncol=4, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-verifier-variants-average.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("写出:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
