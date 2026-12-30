#!/usr/bin/env python3
"""验证器「通过率」对比：同一批候选图（v3 精选候选池），不同验证模型接受的比例。

通过率 = 该生成器的候选中被验证器判为正确的数量 / 候选总数。
它只依赖验证产物（verify_v12_*），与下游解码无关，所以能在解码前先出一版对比。

用法：
  python3 scripts/plot_verifier_passrate.py --workdir workspace/dag_val_table \
      --out results/dag-val-1202-variants
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
SHORTS = ["llama", "qwen", "mistral"]
SHORT_LABEL = {"llama": "Llama-3.1-8B", "qwen": "Qwen3.5-4B", "mistral": "Mistral-7B"}
VARIANT_DIRS = [
    ("qwen17b", "verify_v10_qwen17b", "Qwen3-1.7B"),
    ("qwen4b", "verify_v12_qwen4b", "Qwen3.5-4B"),
    ("qwen9b", "verify_v12_qwen9b", "Qwen3.5-9B"),
    ("student_gemma", "verify_v12_student_gemma", "Gemma-7B-IT"),
    ("student_mistral", "verify_v12_student_mistral", "Mistral-7B-Instruct"),
    ("self", "verify_v12_self", "同生成器"),
]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860", "#DA8BC3"]


def pass_stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    rows = d.get("rows", [])
    out = {}
    for s in SHORTS:
        cands = sum(1 for r in rows if (r.get("graphs") or {}).get(f"dag_{s}"))
        passed = sum(1 for r in rows if (r.get("passing") or {}).get(s))
        out[s] = (cands, passed)
    return out


def label(name: str, variant: str, ds: str) -> str:
    return f"{variant}/{ds}/{name}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="workspace/dag_val_table")
    ap.add_argument("--out", default="results/dag-val-1202-variants")
    ap.add_argument("--min-generators", type=int, default=2,
                    help="某变体在某数据集上至少有多少个生成器有数据才纳入图")
    args = ap.parse_args()

    work = Path(args.workdir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    data = {}   # variant -> ds -> short -> (cands, passed)
    for tag, dname, _ in VARIANT_DIRS:
        data[tag] = {}
        for ds in DATASETS:
            st = pass_stats(work / dname / f"{ds}.json")
            if st:
                data[tag][ds] = st

    # ---------- 长表 ----------
    rows = []
    for tag, _, full in VARIANT_DIRS:
        for ds in DATASETS:
            for s in SHORTS:
                v = data[tag].get(ds, {}).get(s)
                if not v or v[0] == 0:
                    continue
                cands, passed = v
                rows.append({
                    "verifier": tag, "verifier_model": full, "dataset": ds,
                    "generator": SHORT_LABEL[s], "candidates": cands,
                    "passed": passed, "pass_rate_pct": round(100.0 * passed / cands, 2),
                })
    with open(out / "table-verifier-passrate.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------- markdown ----------
    lines = ["# 验证器通过率（同一候选池）", "",
             "同一批候选图（v3 精选候选池，三生成器），被不同验证模型判为正确并接受的比例。",
             "通过率高 = 验证器更宽松；MATH / GSM8K 这类需要实际求解，差异最明显。", ""]
    for tag, _, full in VARIANT_DIRS:
        if not data[tag]:
            continue
        lines += [f"## {full}（`{tag}`）", "",
                  "| dataset | " + " | ".join(SHORT_LABEL[s] for s in SHORTS) + " |",
                  "|---|" + "---|" * len(SHORTS)]
        for ds in DATASETS:
            st = data[tag].get(ds)
            if not st:
                continue
            cells = []
            for s in SHORTS:
                v = st.get(s)
                cells.append("—" if not v or v[0] == 0 else f"{100.0 * v[1] / v[0]:.1f}%")
            lines.append(f"| {ds} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "table-verifier-passrate.md").write_text("\n".join(lines) + "\n")

    # ---------- 图：变体 × 数据集 热力图 ----------
    tags = [t for t, _, _ in VARIANT_DIRS if data[t]]
    grid = []
    for t in tags:
        row = []
        for ds in DATASETS:
            st = data[t].get(ds)
            den = sum(x[0] for x in st.values()) if st else 0
            num = sum(x[1] for x in st.values()) if st else 0
            row.append(100.0 * num / den if den else float("nan"))
        grid.append(row)

    fig, ax = plt.subplots(figsize=(1.15 * len(DATASETS) + 2.2, 0.75 * len(tags) + 1.6))
    im = ax.imshow(grid, cmap="viridis", vmin=50, vmax=100, aspect="auto")
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS, fontsize=9)
    short_name = {"qwen17b": "Qwen3-1.7B", "qwen4b": "Qwen3.5-4B", "qwen9b": "Qwen3.5-9B",
                  "student_gemma": "Gemma-7B-IT 自验", "student_mistral": "Mistral-7B 自验",
                  "self": "同生成器"}
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([short_name.get(t, t) for t in tags], fontsize=9)
    for i in range(len(tags)):
        for j, ds in enumerate(DATASETS):
            v = grid[i][j]
            if v != v:
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color="0.6")
            else:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v >= 72 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("通过率 (%)", fontsize=9)
    ax.set_title("验证器通过率（同一候选池，三生成器合并）", fontsize=11, pad=8)
    fig.tight_layout()
    fig.savefig(out / "figure-verifier-passrate.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "figure-verifier-passrate.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/table-verifier-passrate.csv ({len(rows)} rows)")
    print(f"wrote {out}/table-verifier-passrate.md")
    print(f"wrote {out}/figure-verifier-passrate.png")


if __name__ == "__main__":
    main()
