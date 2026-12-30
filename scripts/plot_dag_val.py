#!/usr/bin/env python3
"""画 dag-val 表的柱状图：两子图上下排列，每组最后一根柱子是 dag-val。

设计要点（为了缩小后仍清晰）：
- 图幅偏小、字号偏大 —— 决定可读性的是"字号 / 图幅"的比值，不是绝对像素；
- 模型名放在子图**下方**（作为 xlabel），顶部不再放标题；
- 图例 4 列 2 行：前三列每列是同一生成器的"未验证（上）/ 验证后（下）"配对，第四列是零样本与融合。

用法：
  python scripts/plot_dag_val.py --root workspace/dag_val_table/v3-n1000 \
      --datasets SQA MATH GSM8K --vertical --out ../results/dag-val

--ref-root 会额外画一根参考柱：单独用一个小模型（如 Qwen3-1.7B）按 zero-shot
设置直接作答的结果。该柱与"哪个学生"无关，所以两个子图里数值相同。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
# dag-val 放最后（论文里作高亮收尾）
# 同一生成器 = 同一色相、且在图上相邻：浅色是未验证（DAG-gen），深色是该生成器验证后（only）
ROWS = [
    ("Zero-shot", "zero_shot", "#9e9e9e"),
    ("DAG-gen (llama)", "dag_gen", "#c6e0ba"),
    ("DAG-val (llama)", "dag_llama", "#5f9c4a"),
    ("DAG-gen (qwen)", "dag_gen_qwen", "#dcc7da"),
    ("DAG-val (qwen)", "dag_qwen", "#a1659a"),
    ("DAG-gen (mistral)", "dag_gen_mistral", "#f9d99a"),
    ("DAG-val (mistral)", "dag_mistral", "#e0a01f"),
    ("DAG-val (fused)", "dag_val", "#2f5d9e"),
]
NAMES = {"gemma-7b-it": "Gemma-7B-Instruct", "mistral-7b": "Mistral-7B-Instruct"}

# 参考柱：单模型独立作答（与两个学生无关，两个子图数值相同）
REF_LABEL = "Qwen3-1.7B (alone)"
REF_COLOR = "#2a9d8f"
REF_COND = "zero_shot"

FS_TICK = 15
FS_LABEL = 15
FS_VALUE = 13
FS_LEGEND = 13
FS_MODEL = 16


def load(root: Path, model: str) -> dict[str, dict]:
    out = {}
    for ds in DATASETS:
        p = root / model / f"{ds}.json"
        if p.exists():
            out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def load_ref(root: Path) -> dict[str, dict]:
    """参考模型的结果目录：直接放 <DS>.json（没有 <model>/ 这一层）。"""
    out = {}
    for ds in DATASETS:
        p = root / f"{ds}.json"
        if p.exists():
            out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table/v3-n1000")
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--out", default="../results/dag-val")
    ap.add_argument("--stem", default="figure-dag-val")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="只画这些数据集（按 DATASETS 的原始顺序）")
    ap.add_argument("--vertical", action="store_true", help="两个子图上下排列")
    ap.add_argument("--ref-root", default=None,
                    help="额外画一根参考柱的目录（内含 <DS>.json，只取 zero_shot），"
                         "默认不画")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {m: load(root, m) for m in args.models}
    data = {m: d for m, d in data.items() if d}

    ref = None
    if args.ref_root:
        ref = load_ref(Path(args.ref_root)) or None

    keep = args.datasets or DATASETS
    ds_list = [d for d in DATASETS if d in keep and all(d in v for v in data.values())
               and (ref is None or d in ref)]

    n_panels = len(data)
    if args.vertical:
        fig, axes = plt.subplots(n_panels, 1, figsize=(7.6, 3.5 * n_panels + 1.9),
                                 sharey=True, squeeze=False)
        axes = axes[:, 0]
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(6.6 * n_panels, 4.6),
                                 sharey=True, squeeze=False)
        axes = axes[0]

    # 参考柱放在最前，dag-val 仍收尾；(来源, cond, 图例, 颜色)
    series = ([("ref", REF_COND, REF_LABEL, REF_COLOR)] if ref else []) + \
             [("student", cond, lbl, col) for lbl, cond, col in ROWS]

    width = 0.105
    gap = 1.08
    x = np.concatenate([np.arange(len(ds_list), dtype=float),
                        [len(ds_list) - 1 + gap]])
    xticks, xticklabels = list(x), ds_list + ["Avg"]

    for ax, (model, d) in zip(axes, data.items()):
        for k, (kind, cond, label, color) in enumerate(series):
            src = ref if kind == "ref" else d
            vals, accs = [], []
            for ds in ds_list:
                c = (src.get(ds) or {}).get("conditions", {}).get(cond)
                vals.append(c["accuracy"] * 100 if c else np.nan)
                if c:
                    accs.append(c["accuracy"])
            vals.append(sum(accs) / len(accs) * 100 if accs else np.nan)

            off = (k - (len(series) - 1) / 2) * width
            bars = ax.bar(x + off, vals, width=width * 0.92, label=label,
                          color=color, edgecolor="white", linewidth=0.4, zorder=3)
            # 只标 dag-val：参考柱不标数字，避免两组数字在窄间距下叠字
            if cond == "dag_val":
                for b, v in zip(bars, vals):
                    if not np.isnan(v):
                        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                                ha="center", va="bottom", fontsize=FS_VALUE,
                                color="#1f3f6e", zorder=4)

        ax.set_xlim(x[0] - 0.8, x[-1] + 0.8)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=FS_TICK)
        ax.set_ylim(0, 114)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.set_ylabel("Accuracy (%)", fontsize=FS_LABEL)
        ax.set_xlabel(NAMES.get(model, model), fontsize=FS_MODEL, labelpad=10)
        ax.axvline(len(ds_list) - 1 + gap / 2, color="#cccccc", lw=1.0, zorder=1)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    # 图例按列和柱子配成对：每列 = 同一生成器的"未验证 / 验证后"，最后一列是零样本与融合
    # （matplotlib 按列填充，所以按 [上1,下1,上2,下2,...] 的顺序传）
    order = ["DAG-gen (llama)", "DAG-val (llama)", "DAG-gen (qwen)", "DAG-val (qwen)",
             "DAG-gen (mistral)", "DAG-val (mistral)", "Zero-shot", "DAG-val (fused)"]
    by_label = dict(zip(labels, handles))
    order = [lbl for lbl in order if lbl in by_label] + \
            [lbl for lbl in labels if lbl not in order]
    handles, labels = [by_label[l] for l in order], order
    ncol = 4 if args.vertical else len(series)
    fig.legend(handles, labels, loc="lower center", ncol=ncol,
               frameon=False, fontsize=FS_LEGEND, bbox_to_anchor=(0.5, 0.005),
               columnspacing=1.4, handlelength=1.4, handletextpad=0.5,
               labelspacing=0.5)
    fig.tight_layout(rect=(0, 0.195 if args.vertical else 0.10, 1, 1))

    png, pdf = out / f"{args.stem}.png", out / f"{args.stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"写入: {png}\n      {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
