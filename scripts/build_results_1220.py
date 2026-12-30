#!/usr/bin/env python3
"""整理 dag-val-1220（7 数据集 / 学生作为生成器与验证器 / CGMD 沿用学生验证的三教师融合）。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUDENTS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b-it")]

ROWS = [
    ("无", "无", "无验证", "只给问题", "zero_shot"),
    ("学生模型", "使模型参考问题生成", "无验证", "给问题和未经验证的图", "dag_q"),
    ("学生模型", "使模型参考问题和思维链生成", "无验证",
     "给问题和未经验证的图", "dag_qc"),
    ("学生模型", "使模型参考问题和思维链生成", "学生模型", "给问题和经过验证的图", "dag_qca"),
    ("融合", "使模型参考问题和思维链生成", "学生模型", "给问题和经过验证的图", "dag_val"),
]


def load(root: Path, short: str) -> dict[str, dict]:
    out = {}
    for ds in DS:
        p = root / short / f"{ds}.json"
        out[ds] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out


def acc(data: dict[str, dict], ds: str, cond: str) -> float | None:
    c = (data[ds].get("conditions") or {}).get(cond)
    return None if not c or c.get("accuracy") is None else c["accuracy"] * 100.0


def avg(data: dict[str, dict], cond: str) -> float | None:
    num = den = 0
    for ds in DS:
        v = acc(data, ds, cond)
        if v is None:
            continue
        num += v * N[ds]
        den += N[ds]
    return num / den if den else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qca-detail-root", default="")
    ap.add_argument("--digits", type=int, default=2)
    ap.add_argument("--tag", default="dag-val-1220")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = args.digits

    with (out / "table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "dataset", "n", "accuracy_pct"])
        for short, _title in STUDENTS:
            data = load(root, short)
            for _gm, _how, _ver, _data, cond in ROWS:
                for ds in DS:
                    v = acc(data, ds, cond)
                    if v is not None:
                        w.writerow([short, cond, ds, N[ds], f"{v:.{d}f}"])

    lines = ["dag有效性实验（7 数据集 / DAG 生成器 = 学生模型 / 验证器 = 学生模型 / 融合 = Qwen3.5-9B）", ""]
    for short, title in STUDENTS:
        data = load(root, short)
        lines.append("\t".join(["生成dag的模型", "dag生成方式", "dag验证模型",
                                "提供给学生模型的数据", title] + DS + ["Avg"]))
        for gm, how, ver, data_desc, cond in ROWS:
            cells = [("—" if acc(data, ds, cond) is None else f"{acc(data, ds, cond):.{d}f}") for ds in DS]
            a = avg(data, cond)
            lines.append("\t".join([gm, how, ver, data_desc, cond] + cells + [
                "—" if a is None else f"{a:.{d}f}"]))
        lines.append("")

    text = "\n".join(lines) + "\n"
    (out / "table.txt").write_text(text, encoding="utf-8")

    # 平均值汇总（7 数据集加权 Avg）
    total_n = sum(N.values())
    avg_rows = []
    with (out / "table-average.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "n_total", "accuracy_pct"])
        for short, _title in STUDENTS:
            data = load(root, short)
            for _gm, _how, _ver, _data, cond in ROWS:
                a = avg(data, cond)
                if a is None:
                    continue
                avg_rows.append((short, cond, a))
                w.writerow([short, cond, total_n, f"{a:.{d}f}"])

    label = {"zero_shot": "zero_shot", "dag_q": "dag-q",
             "dag_qc": "dag-qc", "dag_qca": "dag-qca", "dag_val": "CGMD"}
    cond_order = [r[4] for r in ROWS]
    md = [f"# {args.tag} 加权平均（7 数据集, n={total_n}）", "",
          "| model | " + " | ".join(label[c] for c in cond_order) + " |",
          "|---|" + "---:|" * len(cond_order)]
    for short, _title in STUDENTS:
        vals = {c: next((a for m, cc, a in avg_rows if m == short and cc == c), None)
                for c in cond_order}
        md.append("| " + short + " | " + " | ".join(
            "—" if vals[c] is None else f"{vals[c]:.{d}f}" for c in cond_order) + " |")
    md.append("")
    (out / "table-average.md").write_text("\n".join(md), encoding="utf-8")

    # 验证统计
    if args.qca_detail_root:
        vr = Path(args.qca_detail_root)
        slines = ["qca 候选验证统计（学生验证；候选 1 复用 dag-qc 的单张图，最多 3 轮）",
                  "数据集\t题数\t候选数/题\t通过率%\t回落率%\t无有效候选题数"]
        for short, title in STUDENTS:
            slines.append(f"--- {title} ---")
            for ds in DS:
                p = vr / short / "qca_detail" / f"{ds}.json"
                if not p.exists():
                    continue
                s = json.loads(p.read_text(encoding="utf-8")).get("stats", {})
                slines.append("\t".join([
                    ds, str(s.get("n", "")), f"{s.get('attempts_per_q', 0):.2f}",
                    f"{s.get('pass_attempt_rate', 0):.1f}",
                    f"{s.get('fallback_rate', 0):.1f}",
                    str(s.get("no_valid_chosen", "")),
                ]))
        slines.append("")
        (out / "verify.txt").write_text("\n".join(slines) + "\n", encoding="utf-8")

    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
