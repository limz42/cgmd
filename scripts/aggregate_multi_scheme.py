#!/usr/bin/env python3
"""多 benchmark 多 scheme 聚合: 扫 eval/results 中的 dag_metrics.json，输出对比表 + JSON。

用法:
  .venv/bin/python scripts/aggregate_multi_scheme.py
  .venv/bin/python scripts/aggregate_multi_scheme.py --schemes A0 K --out_dir workspace/schemeK
  .venv/bin/python scripts/aggregate_multi_scheme.py --benchmarks MATH_test GSM8K_test
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVAL_RESULTS = REPO / "eval" / "results"


def scan_dag_metrics(schemes: list[str], benchmarks: list[str] | None = None) -> dict:
    """扫 eval/results 目录，返回嵌套 dict: {scheme: {benchmark: {hf_model: metrics}}}。

    目录结构: eval/results/<benchmark>/<org>/<hf_model>/eval_lora_template_<scheme>/final/dag_metrics.json
    hf_model = org/hf_model (如 google/gemma-7b-it, mistralai/Mistral-7B-Instruct-v0.3)
    metrics 包含 accuracy, dag_acyclic_rate, dag_avg_edges。
    """
    data: dict[str, dict[str, dict[str, dict]]] = {s: {} for s in schemes}

    if benchmarks is None:
        # 自动发现所有 benchmark 目录
        benchmark_dirs = [d for d in EVAL_RESULTS.iterdir() if d.is_dir() and d.name.endswith("_test")]
        benchmarks = sorted(d.name for d in benchmark_dirs)

    for benchmark in benchmarks:
        bdir = EVAL_RESULTS / benchmark
        if not bdir.is_dir():
            continue
        # 目录结构: benchmark/org/hf_model/eval_lora_template_*/final/dag_metrics.json
        for org_dir in sorted(bdir.iterdir()):
            if not org_dir.is_dir():
                continue
            for hf_model_dir in sorted(org_dir.iterdir()):
                if not hf_model_dir.is_dir():
                    continue
                hf_model = f"{org_dir.name}/{hf_model_dir.name}"
                for scheme in schemes:
                    tmpl_dir = f"eval_lora_template_{scheme}"
                    dag_metrics_path = hf_model_dir / tmpl_dir / "final" / "dag_metrics.json"
                    if dag_metrics_path.exists():
                        try:
                            metrics = json.loads(dag_metrics_path.read_text())
                            data[scheme].setdefault(benchmark, {})[hf_model] = metrics
                        except Exception:
                            pass

    return data


def build_comparison(data: dict, schemes: list[str]) -> list[dict]:
    """构建对比行: 每个 (model, benchmark) 一行，列=scheme 的指标。"""
    # 收集所有 (benchmark, hf_model) 组合
    all_pairs: set[tuple[str, str]] = set()
    for scheme_data in data.values():
        for benchmark, models in scheme_data.items():
            for hf_model in models:
                all_pairs.add((benchmark, hf_model))

    rows = []
    for benchmark, hf_model in sorted(all_pairs):
        row = dict()  # type: dict
        row["benchmark"] = benchmark
        row["model"] = hf_model
        for scheme in schemes:
            m = data.get(scheme, {}).get(benchmark, {}).get(hf_model)
            row[f"{scheme}_accuracy"] = m.get("accuracy") if m else None
            row[f"{scheme}_dag_acyclic_rate"] = m.get("dag_acyclic_rate") if m else None
            row[f"{scheme}_dag_avg_edges"] = m.get("dag_avg_edges") if m else None

        # 计算 delta（最后一 scheme vs 第一 scheme 的 accuracy delta）
        if len(schemes) >= 2:
            s0_val = row.get(f"{schemes[0]}_accuracy")
            s1_val = row.get(f"{schemes[-1]}_accuracy")
            if s0_val is not None and s1_val is not None:
                row["delta_accuracy"] = float(s1_val) - float(s0_val)
            else:
                row["delta_accuracy"] = None

        rows.append(row)
    return rows


def fmt_val(v) -> str:
    """格式化值: None→N/A, float→4位, int→原样。"""
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_markdown(rows: list[dict], schemes: list[str], out_path: Path) -> None:
    """写 Markdown 对比表。"""
    lines = [
        "# A0 vs K 对比表",
        "",
        f"生成时间: {datetime.now():%Y-%m-%d %H:%M}",
        "",
    ]

    # 简短模型名
    def short_model(hf: str) -> str:
        if "gemma" in hf.lower():
            return "gemma"
        if "mistral" in hf.lower():
            return "mistral"
        return hf

    # 表头
    if len(schemes) >= 2:
        header = "| Model | Benchmark | " + " | ".join(f"{s} acc" for s in schemes) + " | Δ acc | K acyclic |"
        sep = "|---|---|" + "|".join("---" for _ in schemes) + "|---|---|"
    else:
        header = "| Model | Benchmark | " + " | ".join(f"{s} acc" for s in schemes) + " |"
        sep = "|---|---|" + "|".join("---" for _ in schemes) + "|"
    lines.append(header)
    lines.append(sep)

    for r in rows:
        model = short_model(r["model"])
        bm = r["benchmark"].replace("_test", "")
        vals = [fmt_val(r.get(f"{s}_accuracy")) for s in schemes]
        if len(schemes) >= 2:
            delta = fmt_val(r.get("delta_accuracy"))
            k_acyclic = fmt_val(r.get(f"{schemes[-1]}_dag_acyclic_rate"))
            lines.append(f"| {model} | {bm} | " + " | ".join(vals) + f" | {delta} | {k_acyclic} |")
        else:
            lines.append(f"| {model} | {bm} | " + " | ".join(vals) + " |")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"Markdown written: {out_path}")


def write_json(rows: list[dict], out_path: Path) -> None:
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(f"JSON written: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="多 benchmark 多 scheme 聚合")
    ap.add_argument("--schemes", nargs="+", default=["A0", "K"],
                    help="要对比的 scheme 名 (default: A0 K)")
    ap.add_argument("--benchmarks", nargs="+", default=None,
                    help="benchmark 列表 (default: 自动扫描 eval/results/*_test)")
    ap.add_argument("--out_dir", default="workspace/schemeK",
                    help="输出目录 (default: workspace/schemeK)")
    args = ap.parse_args()

    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"扫描 schemes={args.schemes}, benchmarks={args.benchmarks or '(auto)'}")
    data = scan_dag_metrics(args.schemes, args.benchmarks)

    # 打印摘要
    for scheme in args.schemes:
        n = sum(len(models) for models in data[scheme].values())
        print(f"  {scheme}: {n} results across {len(data[scheme])} benchmarks")

    rows = build_comparison(data, args.schemes)
    print(f"对比行: {len(rows)}")

    md_path = out_dir / "summary_A0_vs_K.md"
    json_path = out_dir / "summary_A0_vs_K.json"
    write_markdown(rows, args.schemes, md_path)
    write_json(rows, json_path)

    # 打印表格到 stdout
    if md_path.exists():
        print("\n" + md_path.read_text())


if __name__ == "__main__":
    main()
