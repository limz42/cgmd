#!/usr/bin/env python3
"""生成验证器变体实验（v12）的对比报告：长表 CSV、汇总 Markdown、两张图和 README。

五个变体（验证模型）：
  student   学生模型自己验证全部候选（Gemma / Mistral 各一套，只在各自学生的结果里出现）
  selfgen   每个生成器的候选用它自己验证（Llama→Llama-3.1-8B，Qwen→Qwen3.5-4B，Mistral→Mistral-7B），再合并
  qwen17b   Qwen3-1.7B（论文设置，= results/dag-val-1202）
  qwen4b    Qwen3.5-4B（论文的生成器，也是"教师"验证器）
  qwen9b    Qwen3.5-9B（论文的融合模型）

只统计 4 个依赖验证器的行（dag_llama / dag_qwen / dag_mistral / dag_val），其余 7 行与验证器无关。

用法：
  python scripts/build_variants_report.py --out ../results/dag-val-1202-variants
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if Path(_f).exists():
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUD = [("gemma-7b-it", "Gemma-7B-Instruct"), ("mistral-7b", "Mistral-7B-Instruct")]
ROWS = [("DAG-val (llama)", "dag_llama", "#5f9c4a"),
        ("DAG-val (qwen)", "dag_qwen", "#a1659a"),
        ("DAG-val (mistral)", "dag_mistral", "#e0a01f"),
        ("DAG-val (fused, CGMD)", "dag_val", "#2f5d9e")]
# tag -> (显示名, 目录)
VARIANT_DIRS = [
    ("student", "学生自验", "v12-student"),
    ("selfgen", "生成器自验", "v12-self"),
    ("qwen17b", "Qwen3-1.7B", "v10-dagval-1202"),
    ("qwen4b", "Qwen3.5-4B", "v12-qwen4b"),
    ("qwen9b", "Qwen3.5-9B", "v12-qwen9b"),
]
DESC = {
    "student": "学生模型自己验证全部候选（Gemma-7B / Mistral-7B 各一套，只作用于该学生）",
    "selfgen": "每个生成器的候选用它自己验证：Llama→Llama-8B、Qwen→Qwen3.5-4B、Mistral→Mistral-7B，再合并",
    "qwen17b": "Qwen3-1.7B（论文设置，即 `results/dag-val-1202`）",
    "qwen4b": "Qwen3.5-4B（论文的生成器模型，也是旧实验里的“教师”验证器）",
    "qwen9b": "Qwen3.5-9B（论文的融合模型）",
}


def acc(payload: dict | None, cond: str):
    if not payload:
        return None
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
    ap.add_argument("--root", default=".", help="ddst-dag-distill 根目录")
    ap.add_argument("--workdir", default="workspace/dag_val_table", help="结果目录（相对 --root）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--digits", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data: dict[str, dict[str, dict]] = {}
    have: dict[str, bool] = {}
    for tag, _lbl, rel in VARIANT_DIRS:
        data[tag] = {short: {} for short, _ in STUD}
        have[tag] = False
        for short, _ in STUD:
            for ds in DS:
                p = root / args.workdir / rel / short / f"{ds}.json"
                if p.exists():
                    data[tag][short][ds] = json.loads(p.read_text(encoding="utf-8"))
                    have[tag] = True

    def val(tag, short, cond):
        pairs = []
        for ds in DS:
            r = acc(data[tag][short].get(ds), cond)
            if r is None:      # 数据不齐时不给“部分数据集平均”，直接留空，避免误读
                return None
            pairs.append((r[0], r[1]))
        return wavg(pairs)

    tags = [t for t, _l, _d in VARIANT_DIRS]
    labels = {t: l for t, l, _d in VARIANT_DIRS}

    # ---------------- 长表 ----------------
    rows = []
    for tag in tags:
        for short, _ in STUD:
            for _lbl, cond, _c in ROWS:
                for ds in DS:
                    r = acc(data[tag][short].get(ds), cond)
                    if r is None:
                        continue
                    rows.append({"verifier": tag, "student": short, "condition": cond,
                                 "dataset": ds, "n": r[1], "accuracy_pct": round(r[0], 2)})
    with open(out / "table-verifier-variants.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["verifier", "student", "condition", "dataset", "n", "accuracy_pct"])
        w.writeheader()
        w.writerows(rows)

    # ---------------- 汇总 markdown ----------------
    D = args.digits
    L: list[str] = ["# 验证器变体（7 数据集，加权平均，单位 %）", "",
                    "n = SQA 1000 / CSQA 1000 / ARC 1000 / MATH 514 / GSM8K 1000 / ANLI 883 / Date 199；"
                    "`—` = 该格未跑（受显存限制）。", ""]
    for short, title in STUD:
        L.append(f"## {title}")
        L.append("")
        L.append("| DAG-val 行 | " + " | ".join(labels[t] for t in tags) + " |")
        L.append("|---" * (len(tags) + 1) + "|")
        for lbl, cond, _c in ROWS:
            cells = []
            for t in tags:
                a = val(t, short, cond)
                cells.append("—" if a is None else f"{a:.{D}f}")
            L.append(f"| {lbl} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("CGMD（fused）逐数据集：")
        L.append("")
        L.append("| 验证器 | " + " | ".join(DS) + " | Avg |")
        L.append("|---" * (len(DS) + 2) + "|")
        for t in tags:
            cells = []
            for ds in DS:
                r = acc(data[t][short].get(ds), "dag_val")
                cells.append("—" if not r else f"{r[0]:.{D}f}")
            a = val(t, short, "dag_val")
            L.append(f"| {labels[t]} | " + " | ".join(cells) + f" | {'—' if a is None else f'{a:.{D}f}'} |")
        L.append("")
    (out / "table-verifier-variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- 图 1：分组柱（每学生 4 个 dag-val 行 × 5 变体） ----------------
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.4))
    x = np.arange(len(tags))
    w = 0.2
    for ax, (short, title) in zip(axes, STUD):
        for i, (lbl, cond, col) in enumerate(ROWS):
            ys = [np.nan if (v := val(t, short, cond)) is None else v for t in tags]
            xs = [xi + (i - 1.5) * w for xi in x]
            ax.bar(xs, ys, width=w, color=col, label=lbl, edgecolor="#333", linewidth=0.5)
            for xi, y in zip(xs, ys):
                if not np.isnan(y):
                    ax.text(xi, y + 0.5, f"{y:.{D}f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[t] for t in tags], fontsize=10.5)
        ax.set_ylabel(title, fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8.5, ncol=4, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure-verifier-variants-average.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 图 2：CGMD 相对 Qwen3-1.7B 的 Δ 热力图 ----------------
    if have.get("qwen17b"):
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.4))
        for ax, (short, title) in zip(axes, STUD):
            mat, ylab = [], []
            for t in tags:
                base = [acc(data["qwen17b"][short].get(ds), "dag_val") for ds in DS]
                cur = [acc(data[t][short].get(ds), "dag_val") for ds in DS]
                if not any(base) or not any(cur):
                    continue
                row = [np.nan if (b is None or c is None) else c[0] - b[0] for b, c in zip(base, cur)]
                mat.append(row)
                ylab.append(labels[t])
            if not mat:
                ax.set_visible(False)
                continue
            M = np.array(mat, dtype=float)
            vmax = np.nanmax(np.abs(M)) if not np.all(np.isnan(M)) else 1
            vmax = max(float(vmax), 0.5)
            im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(DS)))
            ax.set_xticklabels(DS, fontsize=9, rotation=30, ha="right")
            ax.set_yticks(range(len(ylab)))
            ax.set_yticklabels(ylab, fontsize=9)
            ax.set_title(title + "：CGMD Δ vs Qwen3-1.7B", fontsize=11)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isnan(M[i, j]):
                        ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#555")
                    else:
                        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7.5,
                                color="white" if abs(M[i, j]) > vmax * 0.35 else "#222")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"figure-verifier-variants-delta.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # ---------------- README ----------------
    def fmt(v):
        return "—" if v is None else f"{v:.{D}f}"

    R = [f"# 验证器变体实验（7 数据集，{len(tags)} 种验证模型）", "",
         "同一批 DAG 候选（三个生成器、同一候选池、同一 Qwen3.5-9B 融合器），只换**门控验证模型**，"
         "看“验证”这一步到底该由谁来做。", "",
         "## 实验设置", "",
         "| 项 | 值 |", "|---|---|",
         "| 学生 | Gemma-7B-Instruct、Mistral-7B-Instruct-v0.3（QLoRA） |",
         "| 图生成器 | Llama-3.1-8B-Instruct、Qwen3.5-4B、Mistral-7B-Instruct-v0.3 |",
         "| 融合 | Qwen3.5-9B，主轮 + 漏题补轮 |",
         "| 验证提示 | `dag_validation.md` + 3-shot + 逐数据集作答格式，T=0.1、max_tokens 1024 |",
         "| 数据集 | 7 个，n 见上；行 = 表的 11 行里依赖验证器的 4 行 | ", ""]
    R += ["## 变体定义", "", "| 键 | 显示名 | 说明 |", "|---|---|---|"]
    for t, l, _d in VARIANT_DIRS:
        R.append(f"| `{t}` | {l} | {DESC[t]} |")
    R += ["", "## 结果（加权平均）", ""]
    for short, title in STUD:
        R.append(f"**{title}**")
        R.append("")
        R.append("| DAG-val 行 | " + " | ".join(labels[t] for t in tags) + " |")
        R.append("|---" * (len(tags) + 1) + "|")
        for lbl, cond, _c in ROWS:
            R.append(f"| {lbl} | " + " | ".join(fmt(val(t, short, cond)) for t in tags) + " |")
        R.append("")
    R += ["## 文件", "",
          "| 文件 | 内容 |", "|---|---|",
          "| `table-verifier-variants.csv` | 长表：verifier, student, condition, dataset, n, accuracy_pct |",
          "| `table-verifier-variants.md` | 汇总表：每学生 4 个 dag-val 行 × 各验证器 + CGMD 逐数据集 |",
          "| `figure-verifier-variants-average.png/.pdf` | 加权平均分组柱图 |",
          "| `figure-verifier-variants-delta.png/.pdf` | CGMD 相对 Qwen3-1.7B 的逐数据集 Δ |",
          "| `table-verifier-passrate.csv/.md` | 附加分析：同一候选池下各验证器的通过率（与解码无关） |",
          "| `figure-verifier-passrate.png/.pdf` | 附加分析：验证器 × 数据集 通过率热力图 |", "",
          "## 复现", "",
          "```bash",
          "# 队列与调度（workspace/dag_val_table/tmp/）",
          "bash make_v12_jobs.sh                       # 生成 186 个作业",
          "python3 v12_preflight.py                    # 静态自检",
          "bash run_v12_scheduler.sh 2                 # 两条 lane，按显存空闲自动起停",
          "",
          "# 报告",
          "python3 scripts/build_variants_report.py \\",
          "  --out ../results/dag-val-1202-variants",
          "python3 scripts/plot_verifier_passrate.py \\",
          "  --out ../results/dag-val-1202-variants",
          "```", "",
          "## 说明与偏差", "",
          "- 只有 4 个依赖验证器的行会变；`zero_shot / *-q / *-qc` 等 7 行与验证器无关，直接从 "
          "`results/dag-val-1202` 继承，因此跨变体完全一致。",
          "- `student` 变体里 Gemma 与 Mistral 各自验证全池，两个学生的结果来自不同的验证器，不能跨学生比较。",
          "- 验证器不同，回退率不同（回落用最后一次生成的图），这是“验证做得好不好”的一部分结果，不是噪声。",
          "- 受共享显存限制，大模型档（7B/9B）可能长时间缺格，表格用 `—` 标出，不补造数字。",
          "- 通过率表只依赖验证产物、不依赖解码：Qwen3.5-4B 明显比 Qwen3-1.7B 宽松"
          "（SQA 93.6% vs 87.6%，ARC 93.5% vs 89.7%），9B 与两个学生自验的结论以生成时数据为准。"]
    (out / "README.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"写出 {out}（{len(rows)} 行 CSV；已有变体：" +
          ", ".join(t for t in tags if have[t]) + "）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
