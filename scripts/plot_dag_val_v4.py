#!/usr/bin/env python3
"""Plot v4 figures from the dag-val-1224 result package.

Outputs:
  fig2.pdf : average accuracy of the five inference-time conditions, two models
             (two stacked panels, vertical bars, labels without parentheticals)
  fig6.pdf : per-dataset x per-model collection (7 rows = datasets, 2 columns = models)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
MODELS = [("gemma-7b-it", "Gemma-7B-Instruct"),
          ("mistral-7b", "Mistral-7B-Instruct")]
CONDS = ["zero_shot", "dag_q", "dag_qc", "dag_qca", "dag_val"]
LABELS = ["Zero-shot", "DAG-q", "DAG-qc", "DAG-qca", "DGMD"]
SHORT = ["ZS", "q", "qc", "qca", "DGMD"]
# Figure-2 style palette (bar colors per condition).
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#c44e52"]
MODEL_COLORS = {"gemma-7b-it": "#5f9c4a", "mistral-7b": "#2f5d9e"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def read_csv(path: Path):
    per: dict[tuple[str, str, str], float] = {}
    avg: dict[tuple[str, str], float] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            model, cond = row["model"], row["condition"]
            if "dataset" in row:
                per[(model, cond, row["dataset"])] = float(row["accuracy_pct"])
            else:
                avg[(model, cond)] = float(row["accuracy_pct"])
    return per, avg


def plot_fig2(avg, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.4))
    x = np.arange(len(CONDS))
    for ax, (short, title) in zip(axes, MODELS):
        vals = [avg[(short, c)] for c in CONDS]
        ax.bar(x, vals, width=0.62, color=COLORS, edgecolor="#333333", linewidth=0.7)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=9, rotation=25, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Accuracy (%)", fontsize=9)
        ax.set_title(title, fontsize=9, pad=5)
        ax.grid(axis="y", alpha=0.35, linestyle="-", linewidth=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.35, h_pad=0.8)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=9, pad=2)
        ax.tick_params(axis="y", labelsize=9)
    fig.savefig(out / "fig2.pdf", bbox_inches="tight")
    fig.savefig(Path("/tmp/v4fig/fig2_new.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fig6(per, out: Path) -> None:
    # 7 datasets x 2 models: rows are datasets, columns are student models.
    # Every panel reports the five inference-time conditions; all text uses 8pt.
    fig, axes = plt.subplots(7, 2, figsize=(7.2, 8.8), sharey=True)
    x = np.arange(len(CONDS))
    for row, ds in enumerate(DS):
        for col, (short, title) in enumerate(MODELS):
            ax = axes[row, col]
            vals = [per[(short, c, ds)] for c in CONDS]
            ax.bar(x, vals, width=0.62, color=COLORS, edgecolor="#333333",
                   linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(SHORT, fontsize=8)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            ax.set_title(f"{title}: {ds} (n={N[ds]})", fontsize=8, pad=3)
            ax.tick_params(axis="y", labelsize=8)
            if col == 0:
                ax.set_ylabel("Accuracy (%)", fontsize=8)
            ax.grid(axis="y", alpha=0.3, linestyle=":")
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3, h_pad=0.55, w_pad=0.6)
    fig.savefig(out / "fig6.pdf", bbox_inches="tight")
    fig.savefig(Path("/tmp/v4fig/fig6.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../../paper/data/results/dag-val-1224")
    ap.add_argument("--out", default="../../paper/papers/v4/figures")
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per, avg = read_csv(results / "table.csv")
    _, avg_from_avg = read_csv(results / "table-average.csv")
    # table-average.csv rows have no dataset column; use the average table.
    avg = avg_from_avg
    plot_fig2(avg, out)
    plot_fig6(per, out)
    print("wrote", out / "fig2.pdf", out / "fig6.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
