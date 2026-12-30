#!/usr/bin/env python3
"""把 1220 自生成 DAG 实验填写成 markdown / TSV。

行 ← 1220 表：
  zero_shot      只给问题
  dag-q          学生模型参考问题生成，无验证，未验证的图
  dag-qc         学生模型参考问题和思维链生成，无验证，未验证的图
  dag-qca        学生模型参考问题和思维链生成，学生模型验证，经过验证的图
  CGMD           融合模型参考问题和思维链生成，学生模型验证，经过验证的图
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUDENTS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b-it")]
ROWS = [
    ("无", "无", "无验证", "只给问题", "zero_shot", "zero_shot"),
    ("学生模型", "使模型参考问题生成", "无验证", "给问题和未经验证的图", "dag-q", "dag_q"),
    ("学生模型", "使模型参考问题和思维链生成", "无验证", "给问题和未经验证的图", "dag-qc", "dag_qc"),
    ("学生模型", "使模型参考问题和思维链生成", "学生模型", "给问题和经过验证的图", "dag-qca", "dag_qca"),
    ("融合", "使模型参考问题和思维链生成", "学生模型", "给问题和经过验证的图", "CGMD", "dag_val"),
]


def load(root: Path, short: str) -> dict[str, dict]:
    return {ds: (json.loads((root / short / f"{ds}.json").read_text(encoding="utf-8"))
                 if (root / short / f"{ds}.json").exists() else {}) for ds in DS}


def acc(data: dict[str, dict], ds: str, cond: str):
    c = (data[ds].get("conditions") or {}).get(cond)
    if not c:
        return None
    return c["accuracy"] * 100.0


def fmt(v, d):
    return "—" if v is None else f"{v:.{d}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--digits", type=int, default=1)
    ap.add_argument("--avg", action="store_true")
    ap.add_argument("--tsv", action="store_true")
    args = ap.parse_args()
    root, d = Path(args.results_root), args.digits
    out = Path(args.out)

    if args.tsv:
        blocks = []
        for short, title in STUDENTS:
            data = load(root, short)
            lines = ["dag有效性实验", "",
                     "\t".join(["生成dag的模型", "dag生成方式", "dag验证模型",
                                "提供给学生模型的数据", title] + DS +
                               (["Avg"] if args.avg else []))]
            for gm, how, ver, given, label, cond in ROWS:
                vals = [acc(data, ds, cond) for ds in DS]
                cells = [fmt(v, d) for v in vals]
                if args.avg:
                    pairs = [(v, N[ds]) for v, ds in zip(vals, DS) if v is not None]
                    a = sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None
                    cells.append(fmt(a, d))
                lines.append("\t".join([gm, how, ver, given, label] + cells))
            blocks.append("\n".join(lines))
        text = "\n\n".join(blocks) + "\n"
    else:
        lines = ["# dag-val-1220（自动填充）", "",
                 "> 学生自生成 DAG：7 数据集；生成器 / 验证器均为学生模型；融合（CGMD）为 Qwen3.5-9B 融合的三教师候选并用学生模型验证。",
                 "> dag-qc 按旧 1202 协议为未验证单图（1220 模板该行的验证列/数据列互相矛盾，按旧协议与结果集定义处理）；dag-qca 为最多 3 轮生成后首个通过学生验证的候选，全部不通过则回退最后一次生成的图。",
                 "> 学生解码：T=0, max_tokens=2048；每格为准确率（%），第 5 列为条件代码；n = SQA 1000 / CSQA 1000 / ARC 1000 / MATH 514 / GSM8K 1000 / ANLI 883 / Date 199。", ""]
        for short, title in STUDENTS:
            data = load(root, short)
            lines += [f"## {title}", "",
                      f"| 生成dag的模型 | dag生成方式 | dag验证模型 | 提供给学生模型的数据 | {title} | " +
                      " | ".join(DS + (["Avg"] if args.avg else [])) + " |",
                      "|" + "---|" * (5 + len(DS) + (1 if args.avg else 0))]
            for gm, how, ver, given, label, cond in ROWS:
                vals = [acc(data, ds, cond) for ds in DS]
                cells = [fmt(v, d) for v in vals]
                if args.avg:
                    pairs = [(v, N[ds]) for v, ds in zip(vals, DS) if v is not None]
                    a = sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None
                    cells.append(fmt(a, 2))
                lines.append(f"| {gm} | {how} | {ver} | {given} | {label} | " + " | ".join(cells) + " |")
            lines.append("")
        text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
