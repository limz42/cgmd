#!/usr/bin/env python3
"""画 dag-val-1220 的平均值横条图、热力图与逐数据集分组柱状图。"""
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

ROWS = [
    ("Zero-shot", "zero_shot", "#9e9e9e", False),
    ("DAG-q (student, unverified)", "dag_q", "#c6e0ba", True),
    ("DAG-qc (student, unverified)", "dag_qc", "#c6e0ba", False),
    ("DAG-qca (student, verified)", "dag_qca", "#5f9c4a", False),
    ("CGMD (fused, teacher candidates + student verify)", "dag_val", "#2f5d9e", False),
]
FS = 12
TAG = "dag-val-1220"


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
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.8))
    ys = np.arange(len(ROWS))[::-1]
    for ax, (short, title) in zip(axes, STUDENTS):
        data = load(root, short)
        vals = [avg(data, c) for _l, c, _col, _q in ROWS]
        for y, v, (_l, _c, col, isq) in zip(ys, vals, ROWS):
            if v is None:
                continue
            ax.barh(y, v, color=col, edgecolor="#333333", linewidth=0.7,
                    hatch="//" if isq else None, height=0.66)
            ax.text(v + 0.8, y, f"{v:.1f}", va="center", fontsize=11)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_xlabel(title, fontsize=FS, labelpad=6)
        ax.tick_params(axis="x", labelsize=10)
        ax.grid(axis="x", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-{TAG}-average.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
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
        ax.set_xticklabels(DS, fontsize=10, rotation=25, ha="right")
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=9)
        ax.set_title(title, fontsize=12, pad=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-{TAG}-heatmap.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_per_dataset(root: Path, out: Path) -> None:
    """每个数据集单独一张图：5 个条件下两学生的分组柱状图。"""
    short_labels = ["Zero-shot", "DAG-q", "DAG-qc", "DAG-qca", "CGMD"]
    colors = {STUDENTS[0][0]: "#5f9c4a", STUDENTS[1][0]: "#2f5d9e"}
    datasets = {short: load(root, short) for short, _title in STUDENTS}
    x = np.arange(len(ROWS))
    width = 0.37
    for ds in DS:
        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        for k, (short, title) in enumerate(STUDENTS):
            vals = [acc(datasets[short], ds, c) for _l, c, _col, _q in ROWS]
            offset = (k - 0.5) * width
            heights = [0 if v is None else v for v in vals]
            bars = ax.bar(x + offset, heights, width=width, label=title,
                          color=colors[short], edgecolor="#333333", linewidth=0.7)
            for bar, v in zip(bars, vals):
                if v is None:
                    continue
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)", fontsize=FS)
        ax.set_title(f"{ds} (n={N[ds]})", fontsize=13, pad=8)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=10, frameon=False, loc="upper left", ncol=2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"figure-{TAG}-{ds}.{ext}", dpi=220,
                        bbox_inches="tight")
        plt.close(fig)


def _style_axes(ax) -> None:
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_by_model_dataset(root: Path, out: Path) -> None:
    """按模型 × 数据集分组：每个 (模型, 数据集) 单独一张 5 条件柱状图，并拼接总览网格。"""
    short_labels = ["Zero-shot", "DAG-q", "DAG-qc", "DAG-qca", "CGMD"]
    out.mkdir(parents=True, exist_ok=True)
    data = {short: load(root, short) for short, _t in STUDENTS}
    x = np.arange(len(ROWS))

    # 每个 (模型, 数据集) 单独一张
    for short, title in STUDENTS:
        for ds in DS:
            vals = [acc(data[short], ds, c) for _l, c, _col, _q in ROWS]
            fig, ax = plt.subplots(figsize=(8.8, 4.6))
            for xi, v, (_l, _c, col, isq) in zip(x, vals, ROWS):
                if v is None:
                    continue
                ax.bar(xi, v, width=0.62, color=col, edgecolor="#333333",
                       linewidth=0.7, hatch="//" if isq else None)
                ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=11)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Accuracy (%)", fontsize=FS)
            ax.set_title(f"{title} — {ds} (n={N[ds]})", fontsize=13, pad=8)
            _style_axes(ax)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(out / f"figure-{TAG}-{short}-{ds}.{ext}",
                            dpi=220, bbox_inches="tight")
            plt.close(fig)

    # 2 模型 × 7 数据集总览网格
    fig, axes = plt.subplots(len(STUDENTS), len(DS), figsize=(19.5, 6.8),
                             sharey=True)
    for i, (short, title) in enumerate(STUDENTS):
        for j, ds in enumerate(DS):
            ax = axes[i, j]
            vals = [acc(data[short], ds, c) for _l, c, _col, _q in ROWS]
            for xi, v, (_l, _c, col, isq) in zip(x, vals, ROWS):
                if v is None:
                    continue
                ax.bar(xi, v, width=0.62, color=col, edgecolor="#333333",
                       linewidth=0.5, hatch="//" if isq else None)
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6)
            if i == 0:
                ax.set_title(f"{ds} (n={N[ds]})", fontsize=10, pad=5)
            if j == 0:
                ax.set_ylabel(f"{title}\nAccuracy (%)", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(["ZS", "q", "qc", "qca", "CGMD"], fontsize=7)
            ax.set_ylim(0, 100)
            ax.tick_params(axis="y", labelsize=7)
            _style_axes(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-{TAG}-grid.{ext}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="dag-val-1220")
    args = ap.parse_args()
    global TAG
    TAG = args.tag
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_average(root, out)
    plot_heatmap(root, out)
    plot_per_dataset(root, out)
    plot_by_model_dataset(root, out)
    print("写图:", out / f"figure-{TAG}-average.{{png,pdf}}",
          out / f"figure-{TAG}-heatmap.{{png,pdf}}",
          out / f"figure-{TAG}-<DATASET>.{{png,pdf}}",
          out / f"figure-{TAG}-<MODEL>-<DATASET>.{{png,pdf}}",
          out / f"figure-{TAG}-grid.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
