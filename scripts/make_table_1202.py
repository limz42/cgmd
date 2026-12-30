#!/usr/bin/env python3
"""把 v10 结果拼成 table/dag-val-1202 的完整表格（两个学生各一块）。

行 ← 条件映射：
  zero_shot              zero_shot
  <gen>-q                dag_q_<gen>          （只给问题生成、未验证）
  <gen>-qc               dag_gen（llama）/ dag_gen_<gen>（qwen/mistral）
  <gen>-qca              dag_<gen>            （Qwen3-1.7B 验证通过）
  CGMD                   dag_val              （Qwen3.5-9B 融合）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
STUDENTS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b-it")]
GENS = ["llama", "mistral", "qwen"]
GEN_FULL = {"llama": "llama", "mistral": "mistral", "qwen": "qwen"}


def conds_for(gen: str) -> dict[str, str]:
    q = f"dag_q_{gen}"
    qc = "dag_gen" if gen == "llama" else f"dag_gen_{gen}"
    return {"q": q, "qc": qc, "qca": f"dag_{gen}"}


def load(root: Path, short: str) -> dict[str, dict]:
    out = {}
    for ds in DS:
        p = root / short / f"{ds}.json"
        out[ds] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out


def acc(data: dict[str, dict], ds: str, cond: str) -> float | None:
    c = (data[ds].get("conditions") or {}).get(cond)
    if not c:
        return None
    return c["accuracy"] * 100.0


def _tsv_rows(data, with_avg, d):
    n = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
         "GSM8K": 1000, "ANLI": 883, "Date": 199}
    rows = [("无", "无", "无", "只给问题", "zero_shot", "zero_shot")]
    for gen in GENS:
        c = conds_for(gen)
        rows.append((GEN_FULL[gen], "使模型参考问题生成", "否", "给问题和未经验证的图", f"{gen}-q", c["q"]))
        rows.append((GEN_FULL[gen], "使模型参考问题和思维链生成", "否", "给问题和未经验证的图", f"{gen}-qc", c["qc"]))
        rows.append((GEN_FULL[gen], "使模型参考问题和思维链生成", "是", f"图仅通过{gen}生成", f"{gen}-qca", c["qca"]))
    rows.append(("融合", "使模型参考问题和思维链生成", "是", "图仅通过融合生成", "CGMD", "dag_val"))
    out = []
    for g, how, ver, given, label, cond in rows:
        vals = [acc(data, ds, cond) for ds in DS]
        cells = [f"{v:.{d}f}" if v is not None else "—" for v in vals]
        if with_avg:
            pairs = [(v, n[ds]) for v, ds in zip(vals, DS) if v is not None]
            a = sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None
            cells.append(f"{a:.{d}f}" if a is not None else "—")
        out.append("\t".join([g, how, ver, given, label] + cells))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--digits", type=int, default=1)
    ap.add_argument("--avg", action="store_true", help="末尾追加按 n 加权的平均列")
    ap.add_argument("--tsv", action="store_true", help="输出制表符分隔（与原表同格式，便于粘贴）")
    args = ap.parse_args()
    root = Path(args.results_root)
    d = args.digits

    def fmt(v):
        return "—" if v is None else f"{v:.{d}f}"

    lines = []
    lines.append("# dag-val-1202（自动填充）\n")
    _v = None
    for _s in ("gemma-7b-it", "mistral-7b"):
        _p = root / _s / "SQA.json"
        if _p.exists():
            try:
                _d = json.loads(_p.read_text(encoding="utf-8"))
                _v = _d.get("verifier") or _d.get("student")
                break
            except Exception:
                pass
    _v = (_v or "Qwen3-1.7B").split("/")[-1]
    lines.append(f"> 验证器：{_v}（重放 data-generate 候选池，取第一个通过验证的图）；"
                 "融合：Qwen3.5-9B；生成：T=0.3, top-p=0.9；学生解码：T=0, max_tokens=2048。")
    lines.append("> 每格为该数据集准确率（%），第 5 列为条件代码（对应 results 里的 conditions 键），n = SQA 1000 / CSQA 1000 / ARC 1000 / "
                 "MATH 514 / GSM8K 1000 / ANLI 883 / Date 199。\n")

    for short, title in STUDENTS:
        data = load(root, short)
        rows = [
            ("无", "无", "无", "只给问题", "zero_shot", "zero_shot"),
        ]
        for gen in GENS:
            c = conds_for(gen)
            rows.append((GEN_FULL[gen], "使模型参考问题生成", "否",
                         "给问题和未经验证的图", f"{gen}-q", c["q"]))
            rows.append((GEN_FULL[gen], "使模型参考问题和思维链生成", "否",
                         "给问题和未经验证的图", f"{gen}-qc", c["qc"]))
            rows.append((GEN_FULL[gen], "使模型参考问题和思维链生成", "是",
                         f"图仅通过{gen}生成", f"{gen}-qca", c["qca"]))
        rows.append(("融合", "使模型参考问题和思维链生成", "是", "图仅通过融合生成", "CGMD", "dag_val"))

        lines.append(f"## {title}\n")
        head = "| 生成dag的模型 | dag生成方式 | dag是否验证 | 提供给学生模型的数据 | " + \
               " | ".join([title] + DS + (["平均"] if args.avg else [])) + " |"
        sep = "|" + "---|" * (4 + 1 + len(DS) + (1 if args.avg else 0))
        lines.append(head)
        lines.append(sep)
        n = {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514,
             "GSM8K": 1000, "ANLI": 883, "Date": 199}
        for g, how, ver, given, label, cond in rows:
            cells = [fmt(acc(data, ds, cond)) for ds in DS]
            if args.avg:
                vals = [(acc(data, ds, cond), n[ds]) for ds in DS if acc(data, ds, cond) is not None]
                a = sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None
                cells.append(f"{a:.2f}" if a is not None else "—")
            lines.append(f"| {g} | {how} | {ver} | {given} | {label} | " + " | ".join(cells) + " |")
        lines.append("")

    if args.tsv:
        blocks = []
        for short, title in STUDENTS:
            data = load(root, short)
            out = ["dag有效性实验", "",
                   "\t".join(["生成dag的模型", "dag生成方式", "dag是否验证",
                               "提供给学生模型的数据", title] + DS + (["平均"] if args.avg else []))]
            out.extend(_tsv_rows(data, args.avg, args.digits))
            blocks.append("\n".join(out))
        text = "\n\n".join(blocks) + "\n"
    else:
        text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
