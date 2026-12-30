#!/usr/bin/env python3
"""画 DAG-val 验证器消融（v4 / v9 / v8）的图，输出到 results/dag-val-verifier-ablation/。

三个"格"：
  v4 = 学生本人验证 + 学生自己的 chat template（主结果，results/dag-val/）
  v9 = 学生本人验证 + Qwen3-1.7B 的 ChatML 模板
  v8 = Qwen3-1.7B 验证 + Qwen3-1.7B 的 ChatML 模板
（2x2 的第四格"Qwen3-1.7B 验证 + 学生模板"没有跑。）

产出：
  figure-verifier-ablation-accuracy.{png,pdf}
  figure-verifier-ablation-behavior.{png,pdf}
  table.csv      四个 DAG-val 条件 × 3 数据集 × 3 格的准确率
  verify.csv     验证阶段的回落率 / 解析失败率 / 每题候选数

用法：
  python scripts/plot_verifier_ablation.py --root workspace/dag_val_table \
      --out ../results/dag-val-verifier-ablation
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-cgmd")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

DATASETS = ["SQA", "ARC", "GSM8K"]
STUDENTS = [("gemma-7b-it", "Gemma-7B-Instruct"),
            ("mistral-7b", "Mistral-7B-Instruct")]
# (键, 结果目录名, 图例)
COMBOS = [
    ("v4", "v4-studentverify", "v4 · student verifier\n+ student template"),
    ("v9", "v9-qwenfmt-verifier", "v9 · student verifier\n+ Qwen template"),
    ("v8", "v8-qwen17b-verifier", "v8 · Qwen3-1.7B verifier\n+ Qwen template"),
]
COMBO_COLOR = {"v4": "#9e9e9e", "v9": "#4c9bd6", "v8": "#e08a1e"}
ROWS = [("dag_llama", "DAG-val (llama)"),
        ("dag_qwen", "DAG-val (qwen)"),
        ("dag_mistral", "DAG-val (mistral)"),
        ("dag_val", "DAG-val (fused)")]
GENERATORS = ["llama", "qwen", "mistral"]

FS_TICK = 11
FS_LABEL = 12
FS_LEGEND = 10
FS_ANNOT = 8.5


def load(root: Path, model: str) -> dict[str, dict]:
    out = {}
    for ds in DATASETS:
        p = root / model / f"{ds}.json"
        if p.exists():
            out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def avg_acc(data: dict, cond: str) -> float:
    vals = [data[ds]["conditions"][cond]["accuracy"] * 100 for ds in DATASETS]
    return float(np.mean(vals))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table")
    ap.add_argument("--out", default="../results/dag-val-verifier-ablation")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {ck: {m: load(root / cdir, m) for m, _ in STUDENTS}
            for ck, cdir, _ in COMBOS}

    # ---------------------------------------------------------------- CSV
    with (out / "table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["combo", "student", "dataset", "condition", "n", "accuracy_pct"])
        for ck, _, _ in COMBOS:
            for m, _ in STUDENTS:
                for ds in DATASETS:
                    for cond, _ in ROWS:
                        c = data[ck][m][ds]["conditions"][cond]
                        w.writerow([ck, m, ds, cond, c["total"],
                                    f"{c['accuracy'] * 100:.1f}"])
                    row_avg = np.mean([data[ck][m][ds]["conditions"][c]["accuracy"]
                                       for c, _ in ROWS]) * 100
                    w.writerow([ck, m, ds, "AVG_4_ROWS", 1000, f"{row_avg:.1f}"])

    with (out / "verify.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["combo", "student", "dataset", "candidates", "parse_fail",
                    "parse_fail_pct", "fallback_llama", "fallback_qwen",
                    "fallback_mistral", "fallback_mean",
                    "cands_per_q_llama", "cands_per_q_qwen",
                    "cands_per_q_mistral"])
        for ck, _, _ in COMBOS:
            for m, _ in STUDENTS:
                for ds in DATASETS:
                    vs = data[ck][m][ds].get("verify_stats") or {}
                    if not vs:
                        continue
                    fb = vs.get("fallback_rate") or {}
                    cpq = vs.get("cands_per_q") or {}
                    pf = vs.get("parse_fail", 0)
                    cands = vs.get("candidates", 0)
                    w.writerow([
                        ck, m, ds, cands, pf,
                        f"{pf / cands * 100:.2f}" if cands else "",
                        f"{fb.get('llama', 0):.1f}", f"{fb.get('qwen', 0):.1f}",
                        f"{fb.get('mistral', 0):.1f}",
                        f"{np.mean(list(fb.values())):.1f}" if fb else "",
                        f"{cpq.get('llama', 0):.2f}", f"{cpq.get('qwen', 0):.2f}",
                        f"{cpq.get('mistral', 0):.2f}",
                    ])

    # ------------------------------------------------- Figure 1: accuracy
    fig = plt.figure(figsize=(9.8, 7.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.42)
    ax = fig.add_subplot(gs[0])

    width = 0.24
    xs = np.arange(len(STUDENTS) * len(ROWS), dtype=float)
    for k, (ck, _, _) in enumerate(COMBOS):
        off = (k - 1) * width
        vals = [avg_acc(data[ck][m], cond) for m, _ in STUDENTS for cond, _ in ROWS]
        ax.bar(xs + off, vals, width=width * 0.9, color=COMBO_COLOR[ck],
               edgecolor="white", linewidth=0.4, zorder=3, label=ck)
        # 只在 fused 那几根柱上标数值（每个学生最后一组）
        for si, m in enumerate([m for m, _ in STUDENTS]):
            i = si * len(ROWS) + (len(ROWS) - 1)
            v = vals[i]
            ax.text(xs[i] + off, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                    rotation=90, fontsize=8.0, color="#333333", zorder=4)

    ax.set_xlim(-0.62, len(xs) - 0.38)
    ax.set_xticks(xs)
    ax.set_xticklabels(["llama", "qwen", "mistral", "fused"] * len(STUDENTS),
                       fontsize=10)
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel("Accuracy (%)", fontsize=FS_LABEL)
    ax.axvline(len(ROWS) - 0.5, color="#cccccc", lw=1.0, zorder=1)
    ax.grid(axis="y", color="#e9e9e9", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("(a) DAG-val rows under three verifier settings (3-dataset mean)",
                 fontsize=11, loc="left", pad=8)
    for si, (_, name) in enumerate(STUDENTS):
        ax.text(si * len(ROWS) + (len(ROWS) - 1) / 2, -0.18, name,
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=10.5)

    handles = [Patch(facecolor=COMBO_COLOR[ck], label=COMBOS[i][2], edgecolor="white")
               for i, (ck, _, _) in enumerate(COMBOS)]
    ax.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
              fontsize=8.4, handlelength=1.1, columnspacing=1.1,
              handletextpad=0.5, borderaxespad=0.2)

    # --------------------------------------------- Figure 1: effect sizes
    ax2 = fig.add_subplot(gs[1])
    ypos = np.arange(len(STUDENTS) * len(ROWS), dtype=float)
    d_fmt, d_mod = [], []
    for m, _ in STUDENTS:
        for cond, _ in ROWS:
            a4, a9, a8 = (avg_acc(data[ck][m], cond) for ck, _, _ in COMBOS)
            d_fmt.append(a9 - a4)
            d_mod.append(a8 - a9)

    ax2.axvspan(-1.0, 1.0, color="#000000", alpha=0.055, zorder=0)
    ax2.axvline(0.0, color="#666666", lw=0.9, zorder=1)
    ax2.scatter(d_fmt, ypos + 0.13, s=48, marker="o", color="#2b7bba",
                zorder=3, label="Δformat (v9 − v4)")
    ax2.scatter(d_mod, ypos - 0.13, s=54, marker="^", color="#d2691e",
                zorder=3, label="Δmodel (v8 − v9)")
    labels = []
    for m, _ in STUDENTS:
        for _, lbl in ROWS:
            labels.append(f"{'Gemma' if m.startswith('gemma') else 'Mistral'} · "
                          f"{lbl.split('(')[1][:-1]}")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.set_ylim(len(ypos) - 0.35, -0.65)
    ax2.set_xlim(-1.6, 1.6)
    ax2.set_xticks(np.arange(-1.5, 1.51, 0.5))
    ax2.tick_params(axis="x", labelsize=FS_TICK)
    ax2.set_xlabel("Δ accuracy vs. previous setting (pp)", fontsize=FS_LABEL)
    ax2.grid(axis="x", color="#eeeeee", lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.set_title("(b) Cell-to-cell changes (3-dataset means)", fontsize=11,
                  loc="left", pad=8)
    band = Patch(facecolor="#000000", alpha=0.10, label="±1 pp")
    h, l = ax2.get_legend_handles_labels()
    ax2.legend(h + [band], l + ["±1 pp"], loc="lower right", frameon=False,
               fontsize=9, borderaxespad=0.4)

    # 单格（24 格）的均值与符号计数，供图注引用
    cells_fmt, cells_mod = [], []
    for m, _ in STUDENTS:
        for ds in DATASETS:
            for cond, _ in ROWS:
                a4 = data["v4"][m][ds]["conditions"][cond]["accuracy"] * 100
                a9 = data["v9"][m][ds]["conditions"][cond]["accuracy"] * 100
                a8 = data["v8"][m][ds]["conditions"][cond]["accuracy"] * 100
                cells_fmt.append(a9 - a4)
                cells_mod.append(a8 - a9)

    def signs(v):
        return (sum(x < 0 for x in v), sum(x > 0 for x in v),
                sum(abs(x) < 1e-9 for x in v), min(v), max(v))

    sf, sm = signs(cells_fmt), signs(cells_mod)
    box = (f"24 single cells\n"
           f"Δformat: {np.mean(cells_fmt):+.2f} pp ({sf[0]}− / {sf[1]}+ / {sf[2]}0)\n"
           f"Δmodel: {np.mean(cells_mod):+.2f} pp ({sm[0]}− / {sm[1]}+)")
    ax2.text(0.995, 0.97, box, transform=ax2.transAxes, fontsize=8.6,
             va="top", ha="right", color="#444444",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dddddd", lw=0.7))

    fig.tight_layout()
    png = out / "figure-verifier-ablation-accuracy.png"
    pdf = out / "figure-verifier-ablation-accuracy.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"写入: {png}\n      {pdf}")

    # ------------------------------------------- Figure 2: verifier behavior
    ROW_LAB_PROBE = [
        ("Gemma · v4", "gemma-7b-it", "v4"),
        ("Mistral · v4", "mistral-7b", "v4"),
        ("Gemma · v9", "gemma-7b-it", "v9"),
        ("Mistral · v9", "mistral-7b", "v9"),
        ("v8 · Qwen3-1.7B\n(both students)", "gemma-7b-it", "v8"),
    ]
    fb_mat, pf_mat, cpq_mat = [], [], []
    for _, m, ck in ROW_LAB_PROBE:
        fb_row, pf_row, cpq_row = [], [], []
        for ds in DATASETS:
            vs = data[ck][m][ds]["verify_stats"]
            fb_row.append(np.mean(list(vs["fallback_rate"].values())))
            pf_row.append(vs.get("parse_fail", 0) / vs["candidates"] * 100)
            cpq_row.append(np.mean(list(vs["cands_per_q"].values())))
        fb_mat.append(fb_row)
        pf_mat.append(pf_row)
        cpq_mat.append(cpq_row)

    fig2 = plt.figure(figsize=(12.8, 4.35))
    gs2 = fig2.add_gridspec(1, 3, width_ratios=[1.02, 0.98, 0.60], wspace=0.30)
    ax_a = fig2.add_subplot(gs2[0])
    ax_b = fig2.add_subplot(gs2[1], sharey=ax_a)
    ax3 = fig2.add_subplot(gs2[2])

    panels = [
        (ax_a, np.array(fb_mat), "Blues",
         "(a) Fallback rate (% of questions)", "{:.0f}", 100),
        (ax_b, np.array(pf_mat), "YlOrRd",
         "(b) Unparseable candidate answers (%)", "{:.1f}", 35),
    ]
    for i, (axi, mat, cmap, title, fmt, vmax) in enumerate(panels):
        im = axi.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        axi.set_xticks(range(len(DATASETS)))
        axi.set_xticklabels(DATASETS, fontsize=FS_TICK)
        axi.set_yticks(range(len(ROW_LAB_PROBE)))
        if i == 0:
            axi.set_yticklabels([r[0] for r in ROW_LAB_PROBE], fontsize=9.5)
        else:
            axi.tick_params(axis="y", labelleft=False, length=0)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                dark = v > vmax * 0.6
                axi.text(c, r, fmt.format(v), ha="center", va="center",
                         fontsize=9.5, color="white" if dark else "#222222")
        axi.set_title(title, fontsize=10.5, loc="left", pad=8)
        axi.tick_params(length=0)
        axi.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
        axi.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
        axi.grid(which="minor", color="white", lw=1.2)
        axi.tick_params(which="minor", length=0)

    cpq = np.mean(np.array(cpq_mat), axis=0)
    bars = ax3.bar(range(len(DATASETS)), cpq, width=0.55,
                   color=["#8c96c6", "#8c96c6", "#8c96c6"], edgecolor="white")
    for b, v in zip(bars, cpq):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=9.5)
    ax3.set_xticks(range(len(DATASETS)))
    ax3.set_xticklabels(DATASETS, fontsize=FS_TICK)
    ax3.set_ylim(0, 1.75)
    ax3.set_ylabel("Candidates per question", fontsize=10.5)
    ax3.grid(axis="y", color="#e9e9e9", lw=0.7, zorder=0)
    ax3.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax3.spines[s_].set_visible(False)
    ax3.set_title("(c) Candidate pool size", fontsize=10.5, loc="left", pad=8)

    fig2.tight_layout(w_pad=2.4)
    png2 = out / "figure-verifier-ablation-behavior.png"
    pdf2 = out / "figure-verifier-ablation-behavior.pdf"
    fig2.savefig(png2, dpi=300, bbox_inches="tight")
    fig2.savefig(pdf2, bbox_inches="tight")
    print(f"写入: {png2}\n      {pdf2}")

    # ------------------------------------------------------------- summary
    print("\n三集均值（4 个 DAG-val 行）:")
    print("  combo student  " + "  ".join(f"{lbl.split(' (')[1][:-1]:>10}"
                                          for _, lbl in ROWS))
    for ck, _, _ in COMBOS:
        for m, _ in STUDENTS:
            vals = "  ".join(f"{avg_acc(data[ck][m], cond):>10.1f}"
                             for cond, _ in ROWS)
            print(f"  {ck:>5} {m:>12}  {vals}")
    print(f"\nΔformat 24 格: mean {np.mean(cells_fmt):+.2f} pp, "
          f"{sf[0]} negative / {sf[1]} positive / {sf[2]} tie")
    print(f"Δmodel  24 格: mean {np.mean(cells_mod):+.2f} pp, "
          f"{sm[0]} negative / {sm[1]} positive")
    print("\n回落率（三生成器平均, %）:")
    for (lbl, _, _), row in zip(ROW_LAB_PROBE, fb_mat):
        print(f"  {lbl:>18}  " + "  ".join(f"{v:5.1f}" for v in row))
    print("\n解析失败率（%, 占候选数）:")
    for (lbl, _, _), row in zip(ROW_LAB_PROBE, pf_mat):
        print(f"  {lbl:>18}  " + "  ".join(f"{v:5.2f}" for v in row))
    print("\n每题候选数（三生成器平均）:",
          "  ".join(f"{d}={v:.2f}" for d, v in zip(DATASETS, cpq)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
