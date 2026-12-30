#!/usr/bin/env python3
"""画 dag-val-1202（7 数据集 / Qwen3-1.7B 验证器）的两张图。

  figure-dag-val-1202-average.png/.pdf  两子图（Gemma / Mistral）横条图：11 个条件的加权平均
  figure-dag-val-1202-heatmap.png/.pdf  两幅热力图：11 条件 × 7 数据集

用法：
  python scripts/plot_dag_val_1202.py \
      --root workspace/dag_val_table/v10-dagval-1202 --out ../results/dag-val-1202
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUDENTS = [("gemma-7b-it", "Gemma-7B-Instruct"), ("mistral-7b", "Mistral-7B-Instruct")]

# 行标签、条件键、颜色：同一生成器同色系（浅 = 未验证 qc，深 = 验证后），q 行用虚线边框
ROWS = [
    ("Zero-shot", "zero_shot", "#9e9e9e", False),
    ("DAG-gen (llama, q)", "dag_q_llama", "#c6e0ba", True),
    ("DAG-gen (llama, qc)", "dag_gen", "#c6e0ba", False),
    ("DAG-val (llama)", "dag_llama", "#5f9c4a", False),
    ("DAG-gen (mistral, q)", "dag_q_mistral", "#f9d99a", True),
    ("DAG-gen (mistral, qc)", "dag_gen_mistral", "#f9d99a", False),
    ("DAG-val (mistral)", "dag_mistral", "#e0a01f", False),
    ("DAG-gen (qwen, q)", "dag_q_qwen", "#dcc7da", True),
    ("DAG-gen (qwen, qc)", "dag_gen_qwen", "#dcc7da", False),
    ("DAG-val (qwen)", "dag_qwen", "#a1659a", False),
    ("DAG-val (fused)", "dag_val", "#2f5d9e", False),
]
FS = 13


def load(root: Path, short: str) -> dict[str, dict]:
    out = {}
    for ds in DS:
        p = root / short / f"{ds}.json"
        out[ds] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out


def acc(data, ds, cond):
    c = (data[ds].get("conditions") or {}).get(cond)
    return None if not c or c.get("accuracy") is None else c["accuracy"] * 100.0


def avg(data, cond):
    num = den = 0
    for ds in DS:
        v = acc(data, ds, cond)
        if v is None:
            continue
        num += v * N[ds]
        den += N[ds]
    return None if not den else num / den


def plot_average(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.4))
    ys = np.arange(len(ROWS))[::-1]
    for ax, (short, title) in zip(axes, STUDENTS):
        data = load(root, short)
        vals = [avg(data, c) for _l, c, _col, _q in ROWS]
        for y, v, (_l, _c, col, isq) in zip(ys, vals, ROWS):
            if v is None:
                continue
            ax.barh(y, v, color=col, edgecolor="#333333", linewidth=0.7,
                    hatch="//" if isq else None, height=0.68)
            ax.text(v + 0.8, y, f"{v:.1f}", va="center", fontsize=11)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=12)
        ax.set_xlim(0, 100)
        ax.set_xlabel(title, fontsize=FS, labelpad=6)
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(axis="x", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-dag-val-1202-average.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.2))
    for ax, (short, title) in zip(axes, STUDENTS):
        data = load(root, short)
        m = np.array([[np.nan if acc(data, ds, c) is None else acc(data, ds, c) for ds in DS]
                      for _l, c, _col, _q in ROWS])
        im = ax.imshow(m, cmap="viridis", aspect="auto", vmin=0, vmax=100)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if v < 65 else "black")
        ax.set_xticks(range(len(DS)))
        ax.set_xticklabels(DS, fontsize=11, rotation=25, ha="right")
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=11)
        ax.set_title(title, fontsize=13, pad=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-dag-val-1202-heatmap.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_average(root, out)
    plot_heatmap(root, out)
    print("写图:", out / "figure-dag-val-1202-average.{png,pdf}", out / "figure-dag-val-1202-heatmap.{png,pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
