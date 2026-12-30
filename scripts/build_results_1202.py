#!/usr/bin/env python3
"""把 v10（Qwen3-1.7B 验证器 / 7 数据集 / q-qc-qca-CGMD）整理成 results/ 的格式。

产物（默认写 ../results/dag-val-1202/）：
  table.txt   制表符分隔主表（两位小数，每学生一块，7 数据集 + Avg）
  table.csv   长表 model,condition,dataset,n,accuracy_pct
  verify.txt  验证不通过率与候选数（按数据集 × 生成器）

用法：
  python scripts/build_results_1202.py \
      --root workspace/dag_val_table/v10-dagval-1202 \
      --verify-root workspace/dag_val_table/verify_v10_qwen17b \
      --out ../results/dag-val-1202
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
N = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
     "GSM8K": 1000, "ANLI": 883, "Date": 199}
STUDENTS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b-it")]
GENS = [("llama", "Llama-3.1-8B"), ("qwen", "Qwen3.5-4B"), ("mistral", "Mistral-7B-Instruct-v0.3")]

# (行标签, 条件键) —— 顺序与 table/dag-val-1202 一致
ROWS = [
    ("只给问题", "zero_shot"),
    ("给问题和未经验证的图（llama，参考问题生成）", "dag_q_llama"),
    ("给问题和未经验证的图（llama，参考问题+思维链生成）", "dag_gen"),
    ("给问题和经过llama验证的图", "dag_llama"),
    ("给问题和未经验证的图（mistral，参考问题生成）", "dag_q_mistral"),
    ("给问题和未经验证的图（mistral，参考问题+思维链生成）", "dag_gen_mistral"),
    ("给问题和经过mistral验证的图", "dag_mistral"),
    ("给问题和未经验证的图（qwen，参考问题生成）", "dag_q_qwen"),
    ("给问题和未经验证的图（qwen，参考问题+思维链生成）", "dag_gen_qwen"),
    ("给问题和经过qwen验证的图", "dag_qwen"),
    ("给问题和经过验证的图（三教师融合）", "dag_val"),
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
    ap.add_argument("--verify-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--digits", type=int, default=2)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = args.digits

    # ---------------- table.csv（长表）
    with (out / "table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "dataset", "n", "accuracy_pct"])
        for short, _title in STUDENTS:
            data = load(root, short)
            for _label, cond in ROWS:
                for ds in DS:
                    v = acc(data, ds, cond)
                    if v is not None:
                        w.writerow([short, cond, ds, N[ds], f"{v:.{d}f}"])

    # ---------------- table.txt（宽表）
    lines = ["dag有效性实验（7 数据集 / 验证器 = Qwen3-1.7B / 融合 = Qwen3.5-9B）", ""]
    for short, title in STUDENTS:
        data = load(root, short)
        lines.append("\t" + "\t".join([title] + DS + ["Avg"]))
        for label, cond in ROWS:
            cells = []
            for ds in DS:
                v = acc(data, ds, cond)
                cells.append("—" if v is None else f"{v:.{d}f}")
            a = avg(data, cond)
            lines.append("\t".join([label, cond] + cells + ["—" if a is None else f"{a:.{d}f}"]))
        lines.append("")

    # ---------------- verify.txt
    if args.verify_root:
        vroot = Path(args.verify_root)
        lines.append("验证不通过率（%，Qwen3-1.7B 关思考，重放 data-generate 候选池）")
        lines.append("\t".join(["数据集", "候选数", "通过数", "权重",
                                "llama", "qwen", "mistral", "候选/题"]))
        for ds in DS:
            p = vroot / f"{ds}.json"
            if not p.exists():
                continue
            s = json.loads(p.read_text(encoding="utf-8"))["stats"]
            fr = s.get("fallback_rate", {})
            cp = s.get("cands_per_q", {})
            lines.append("\t".join([
                ds, str(s.get("candidates")), str(s.get("passed")), str(N[ds]),
                *(f"{fr.get(g, 0):.1f}" for g, _ in GENS),
                "/".join(f"{cp.get(g, 0):.2f}" for g, _ in GENS),
            ]))
        lines.append("")
        lines.append("候选池 = data-generate/data/format/<DS>.json 中该生成器的完整尝试历史"
                     "（negative 按轮次在前、positive 收尾），按原序重放，第一个被判定可执行的即通过；"
                     "fallback_rate = 该生成器没有任何候选通过、只能注入最后一次生成的图的题占比。")
        lines.append("分母：SQA=1000，CSQA=1000，ARC=1000，MATH=514，GSM8K=1000，ANLI=883，Date=199")

    text = "\n".join(lines) + "\n"
    (out / "table.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
