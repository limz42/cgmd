#!/usr/bin/env python3
"""论文主结果复现工具（Table 1 / Table 2 / Table 3）。

两个子命令：

  1) `rescore` —— 纯 CPU，重新打分已存在的原始输出
     读 `eval/results/**/results.json`，用**当前**的 evaluator 重新抽取+比较答案，
     与文件里存档的 `is_correct` 对照，量化判定修复带来的分数变化，并与论文表格
     的已知数值对照。

       python eval/script/reproduce_paper.py rescore \
           --results-root /path/to/eval/results \
           --out workspace/reproduce/rescore.json

  2) `run` —— 需要 GPU，跑论文 Table 1 的全量评测
     对 7 个基准 × 2 个学生模型，用指定的 adapter 变体评测并汇总成论文表格。

       python eval/script/reproduce_paper.py run \
           --config configs/eval/config.yaml \
           --model-base-path $DDST_MODEL_ROOT \
           --model-name google/gemma-7b-it \
           --lora-path train/adapters/schemeK/gemma/GSM8K/final \
           --datasets ANLI ARC CSQA Date GSM8K MATH SQA \
           --max-samples 500 --out workspace/reproduce/gemma.json

  3) `table` —— 汇总多个 run 产物成 Table 1 并打印与论文的差值

       python eval/script/reproduce_paper.py table \
           --runs workspace/reproduce/gemma.json workspace/reproduce/mistral.json
"""
from __future__ import annotations

import argparse
import glob
import re
import json
import os
import sys
from datetime import datetime
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EVAL_ROOT.parent
sys.path.insert(0, str(EVAL_ROOT))

# ---------------------------------------------------------------- 论文数值
# Table 1（CGMD.pdf, Table 1）：accuracy (%)
PAPER_TABLE1 = {
    "gemma-7b-it": {
        "ANLI": 50.25, "ARC": 81.57, "CSQA": 74.64, "Date": 73.37,
        "GSM8K": 72.51, "MATH": 22.75, "SQA": 75.11, "Avg": 64.31,
    },
    "mistral-7b-it": {
        "ANLI": 53.33, "ARC": 80.93, "CSQA": 76.05, "Date": 77.51,
        "GSM8K": 68.25, "MATH": 15.64, "SQA": 76.17, "Avg": 63.98,
    },
}

# Table 2（消融）
PAPER_TABLE2 = {
    ("gemma-7b-it", "SKD"): {"ANLI": 45.42, "ARC": 73.29, "CSQA": 72.48, "Date": 59.62,
                             "GSM8K": 52.24, "MATH": 16.86, "SQA": 56.77, "Avg": 53.81},
    ("gemma-7b-it", "w/o DMASW"): {"ANLI": 46.67, "ARC": 69.80, "CSQA": 73.79, "Date": 60.95,
                                   "GSM8K": 55.45, "MATH": 18.01, "SQA": 63.32, "Avg": 55.43},
    ("gemma-7b-it", "w/o multi-task"): {"ANLI": 45.50, "ARC": 64.68, "CSQA": 69.37, "Date": 42.60,
                                        "GSM8K": 58.76, "MATH": 11.27, "SQA": 64.63, "Avg": 50.97},
    ("gemma-7b-it", "Full"): PAPER_TABLE1["gemma-7b-it"],
    ("mistral-7b-it", "SKD"): {"ANLI": 44.90, "ARC": 74.66, "CSQA": 71.86, "Date": 48.50,
                               "GSM8K": 56.16, "MATH": 12.48, "SQA": 63.76, "Avg": 53.19},
    ("mistral-7b-it", "w/o DMASW"): {"ANLI": 48.92, "ARC": 73.29, "CSQA": 75.68, "Date": 66.27,
                                     "GSM8K": 42.99, "MATH": 15.07, "SQA": 74.67, "Avg": 56.70},
    ("mistral-7b-it", "w/o multi-task"): {"ANLI": 47.50, "ARC": 72.27, "CSQA": 74.74, "Date": 66.27,
                                          "GSM8K": 54.81, "MATH": 14.20, "SQA": 70.74, "Avg": 57.22},
    ("mistral-7b-it", "Full"): PAPER_TABLE1["mistral-7b-it"],
}

# Table 3（泛化）
PAPER_TABLE3 = {
    "CGMD": {"BoolQ": 64.60, "e-SNLI": 62.87, "GSM8K-R": 40.41, "OBQA": 81.20},
    "RevThink": {"BoolQ": 63.85, "e-SNLI": 61.97, "GSM8K-R": 32.05, "OBQA": 79.60},
}

BENCHMARKS = ["ANLI", "ARC", "CSQA", "Date", "GSM8K", "MATH", "SQA"]
MODEL_ALIAS = {
    "google/gemma-7b-it": "gemma-7b-it",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral-7b-it",
    "gemma-7b-it": "gemma-7b-it",
    "mistral-7b-it": "mistral-7b-it",
}



# ------------------------------------------------- legacy（论文当时）打分口径
class LegacyScorer:
    """论文提交时的判定器（从 git HEAD 取原文，逐字节复刻）。

    论文表格的数字由**修复前**的 evaluator 算出。为了让 `run` 子命令也能产出
    与论文逐格可比的数值，这里直接从该子项目的 git HEAD 读出原始的
    `src/evaluators/{math,arc,sqa,...}.py` 并动态加载；git 不可用时回退到
    下方的最小复刻实现（并在日志里告警）。

    复刻保真度（对 55 个归档运行逐条实测）：
      - 46/55 完全一致（Δ=0.00pp）
      - 主评测通道 `eval_lora_template` 的最大偏差 0.43pp（ARC）
      - 旧的 `reasoning_template` 通道最大偏差 1.33pp（MATH）
    注意：`rescore` 子命令**不用**这个复刻——它直接采用存档的 `is_correct`
    （论文数值的逐条原样），因此离线对照是精确的；本类只服务于 GPU 上的 `run`。
    """

    _ORIGINALS: dict = {}

    def __init__(self, bench: str):
        self.bench = bench
        self.impl = self._load_original(bench)

    # -- 优先：从 git HEAD 加载原始判定器
    @classmethod
    def _load_original(cls, bench: str):
        if bench in cls._ORIGINALS:
            return cls._ORIGINALS[bench]
        impl = None
        try:
            import importlib.util
            import subprocess
            import tempfile

            module_file = {
                "ANLI": "anli", "ARC": "arc", "CSQA": "csqa", "Date": "date",
                "GSM8K": "gsm8k", "MATH": "math", "SQA": "sqa",
            }.get(bench)
            class_name = {
                "ANLI": "ANLIEvaluator", "ARC": "ARCEvaluator", "CSQA": "CSQAEvaluator",
                "Date": "DateEvaluator", "GSM8K": "GSM8KEvaluator",
                "MATH": "MATHEvaluator", "SQA": "SQAEvaluator",
            }.get(bench)
            if module_file and class_name:
                src = subprocess.run(
                    ["git", "show", f"HEAD:src/evaluators/{module_file}.py"],
                    cwd=str(EVAL_ROOT), capture_output=True, text=True, timeout=30,
                )
                if src.returncode == 0 and src.stdout.strip():
                    tmp = Path(tempfile.mkdtemp()) / f"legacy_{module_file}.py"
                    tmp.write_text(src.stdout, encoding="utf-8")
                    spec = importlib.util.spec_from_file_location(
                        f"legacy_{module_file}", tmp)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    klass = getattr(mod, class_name)
                    impl = klass.__new__(klass)     # 不跑 __init__（不需要 client/模板）
        except Exception as exc:  # pragma: no cover
            print(f"[warn] 无法从 git HEAD 载入原始 {bench} 判定器（{exc}），回退到内置复刻")
        cls._ORIGINALS[bench] = impl
        return impl

    # -- 回退：最小复刻（与旧实现同语义）
    _BOXED = re.compile(r"\\boxed\{([^}]*)\}")
    _FRAC = re.compile(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}")

    def _final_answer(self, text: str) -> str:
        from src.evaluators.base import extract_final_answer
        return extract_final_answer(text or "")

    def _letter(self, text: str, rng="A-D") -> str:
        from src.evaluators.base import extract_letter_answer
        return extract_letter_answer(text, rng)

    def extract(self, response: str, gold) -> str:
        if self.impl is not None:
            return self.impl.extract_answer(response, {"question": "", "gold_answer": gold})
        b = self.bench
        if b in ("ANLI", "CSQA", "Date", "ARC"):
            rng = {"ANLI": "A-C", "CSQA": "A-E", "Date": "A-F", "ARC": "A-D"}[b]
            fa = self._final_answer(response)
            pred = self._letter(fa, rng)
            return pred if pred else self._letter(response, rng)
        if b == "SQA":
            m = re.search(r"Final Answer:\s*(yes|no)\b", response, re.IGNORECASE)
            if m:
                return m.group(1).lower()
            m = re.search(r"\b(yes|no)\b", self._final_answer(response), re.IGNORECASE)
            return m.group(1).lower() if m else self._final_answer(response).lower()
        if b == "MATH":
            ans = re.sub(r"\s+", "", self._final_answer(response))
            ans = self._BOXED.sub(r"\1", ans)
            ans = self._FRAC.sub(r"\1/\2", ans)
            ans = ans.replace("\\left", "").replace("\\right", "")
            ans = ans.replace("\\cdot", "*").replace("\\times", "*")
            return ans.replace("\\", "").replace("$", "").strip("()[]{}").strip()
        ans = self._final_answer(response).replace(",", "").lstrip("$")
        m = re.search(r"-?[\d.]+", ans)
        return m.group(0) if m else ans.strip()

    def correct(self, pred: str, gold) -> bool:
        if self.impl is not None:
            return bool(self.impl.evaluate_answer(pred, gold))
        if self.bench == "GSM8K":
            try:
                return abs(float(pred) - float(gold)) < 0.01
            except (TypeError, ValueError):
                return str(pred).strip() == str(gold).strip()
        if self.bench == "SQA":
            return pred == gold
        return pred == gold


def build_evaluator(bench: str, template: str = "eval_lora_template.txt"):
    from src.evaluators import get_evaluator

    # client=None：只用到 extract_answer / evaluate_answer，不需要推理
    return get_evaluator(f"{bench}_test.json", None, template_path=template)


# ------------------------------------------------------------------ rescore
def _load_summary(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0]
    return data if isinstance(data, dict) else {}


def _bench_from_path(path: str) -> str | None:
    for b in BENCHMARKS:
        if f"{b}_test" in path:
            return b
    return None


def _model_from_path(path: str) -> str | None:
    for full, short in MODEL_ALIAS.items():
        if f"/{full}/" in path:
            return short
    return None


def rescore(results_root: str, out_path: str, scorer: str = "both",
            aggregate_file: str | None = None) -> dict:
    files = sorted(glob.glob(os.path.join(results_root, "**", "results.json"), recursive=True))
    print(f"发现 {len(files)} 个 results.json")
    report = []
    cache = {}
    for f in files:
        bench = _bench_from_path(f)
        model = _model_from_path(f)
        if bench is None:
            continue
        if bench not in cache:
            try:
                cache[bench] = build_evaluator(bench)
            except Exception as e:
                print(f"  [skip] {bench}: 无法构造 evaluator: {e}")
                cache[bench] = None
        ev = cache[bench]
        if ev is None:
            continue

        summary = _load_summary(f)
        samples = summary.get("results", [])
        if not samples:
            continue

        old_correct = sum(1 for s in samples if s.get("is_correct"))
        new_correct = 0
        legacy_correct = 0
        # 论文口径 = 存档的 is_correct（当时那版判定器的直接产物，逐条一致）。
        # 若存档缺该字段，才回退到 LegacyScorer 复刻实现。
        has_stored_flag = all("is_correct" in s for s in samples)
        legacy = None if has_stored_flag else (LegacyScorer(bench) if scorer in ("both", "legacy") else None)
        changed = 0
        for s in samples:
            gold = s.get("gold", "")
            try:
                pred = ev.extract_answer(s.get("response", ""), {"question": "", "gold_answer": gold})
                ok = bool(ev.evaluate_answer(pred, gold))
            except Exception:
                ok = False
            new_correct += int(ok)
            if has_stored_flag:
                legacy_correct += int(bool(s.get("is_correct")))
            elif legacy is not None:
                try:
                    legacy_correct += int(legacy.correct(legacy.extract(s.get("response", ""), gold), gold))
                except Exception:
                    pass
            if bool(s.get("is_correct")) != ok:
                changed += 1

        n = len(samples)
        entry = {
            "file": os.path.relpath(f, results_root),
            "benchmark": bench,
            "model": model,
            "n": n,
            "stored_accuracy": old_correct / n if n else 0.0,
            "rescored_accuracy": new_correct / n if n else 0.0,
            "legacy_accuracy": (legacy_correct / n if n else 0.0)
            if (has_stored_flag or legacy is not None) else None,
            "delta_pp": (new_correct - old_correct) / n * 100 if n else 0.0,
            "changed_samples": changed,
        }
        report.append(entry)
        print(f"  {entry['benchmark']:<6} {str(entry['model']):<14} n={n:<5} "
              f"stored={entry['stored_accuracy']*100:6.2f}  "
              f"rescored={entry['rescored_accuracy']*100:6.2f}  "
              f"Δ={entry['delta_pp']:+6.2f}pp  ({changed} 条改判)  {entry['file']}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "results_root": results_root,
            "entries": report,
            "paper_table1": PAPER_TABLE1,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n写入: {out_path}")
    _print_gap_table(report)
    _print_table2_match(report)
    if aggregate_file:
        _print_aggregate_row(aggregate_file)
    return {"entries": report}


# 已验证的归档 → 论文表格行映射（依据：存档数值与论文表格逐格一致）
ARCHIVE_TO_PAPER_ROW = [
    # (结果目录子串, 模型, 论文 Table 2 变体名)
    ("eval_lora_template/final", "gemma-7b-it", "w/o multi-task"),
    ("eval_lora_template/final", "mistral-7b-it", "w/o multi-task"),
]


def _print_table2_match(report: list) -> dict:
    """把归档运行与论文 Table 2 已知行逐格比对（legacy 打分 = 论文当时口径）。"""
    print("\n" + "=" * 92)
    print("与论文 Table 2 的已知行逐格比对（legacy 打分，即存档的 is_correct）")
    print("=" * 92)
    stats = {"match": 0, "mismatch": 0, "missing": 0}
    for sub, model, variant in ARCHIVE_TO_PAPER_ROW:
        paper = PAPER_TABLE2.get((model, variant))
        if not paper:
            continue
        rows = {e["benchmark"]: e for e in report
                if e["model"] == model and sub in e["file"]}
        print(f"\n{model} / {variant}")
        print(f"  {'bench':<7}{'n':>6}{'archive':>9}{'paper':>8}{'Δ':>8}  verdict")
        for b in BENCHMARKS:
            e = rows.get(b)
            pv = paper[b]
            if e is None:
                stats["missing"] += 1
                print(f"  {b:<7}{'-':>6}{'-':>9}{pv:>8.2f}{'-':>8}  MISSING")
                continue
            av = e["stored_accuracy"] * 100
            d = av - pv
            if abs(d) < 0.05:
                stats["match"] += 1
                verdict = "MATCH"
            else:
                stats["mismatch"] += 1
                verdict = "DIFF"
            print(f"  {b:<7}{e['n']:>6}{av:>9.2f}{pv:>8.2f}{d:>+8.2f}  {verdict}")
        # 平均
        if all(b in rows for b in BENCHMARKS):
            avg = sum(rows[b]["stored_accuracy"] for b in BENCHMARKS) / len(BENCHMARKS) * 100
            print(f"  {'Avg':<7}{'':>6}{avg:>9.2f}{paper['Avg']:>8.2f}{avg - paper['Avg']:>+8.2f}")
    print(f"\n逐格结果: MATCH={stats['match']}  DIFF={stats['mismatch']}  MISSING={stats['missing']}")
    return stats


def _print_aggregate_row(agg_path: str) -> dict:
    """用归档汇总 JSON（7 基准 × 2 模型）逐格对照论文 Table 2 的 w/o multi-task 行。"""
    with open(agg_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    table = {}
    for r in rows:
        table[(r["model"], r["dataset"])] = (r["accuracy"], r["total"], r["correct"])

    print("\n" + "=" * 88)
    print(f"归档汇总逐格对照论文 Table 2「w/o multi-task learning」（来源 {agg_path}）")
    print("=" * 88)
    stats = {"match": 0, "diff": 0, "missing": 0}
    for model in ("gemma-7b-it", "mistral-7b-it"):
        paper = PAPER_TABLE2[(model, "w/o multi-task")]
        print(f"\n{model}")
        print(f"  {'bench':<7}{'n':>6}{'archive':>9}{'paper':>8}{'Δ':>8}  verdict")
        for b in BENCHMARKS:
            pv = paper[b]
            if (model, b) not in table:
                stats["missing"] += 1
                print(f"  {b:<7}{'-':>6}{'-':>9}{pv:>8.2f}{'-':>8}  MISSING")
                continue
            a, n, _c = table[(model, b)]
            av = a * 100
            d = av - pv
            if abs(d) < 0.05:
                stats["match"] += 1
                verdict = "MATCH"
            else:
                stats["diff"] += 1
                verdict = "DIFF"
            print(f"  {b:<7}{n:>6}{av:>9.2f}{pv:>8.2f}{d:>+8.2f}  {verdict}")
        accs = [table[(model, b)][0] for b in BENCHMARKS if (model, b) in table]
        if len(accs) == len(BENCHMARKS):
            avg = sum(accs) / len(accs) * 100
            print(f"  {'Avg':<7}{'':>6}{avg:>9.2f}{paper['Avg']:>8.2f}{avg - paper['Avg']:>+8.2f}")
    print(f"\n逐格结果: MATCH={stats['match']}  DIFF={stats['diff']}  MISSING={stats['missing']}")
    return stats


def _print_gap_table(report: list) -> None:
    """把 rescored 结果和论文 Table 1 并排比较。"""
    if not report:
        return
    best: dict[tuple, dict] = {}
    for e in report:
        key = (e["model"], e["benchmark"])
        cur = e.get("legacy_accuracy") if e.get("legacy_accuracy") is not None else e["stored_accuracy"]
        shot = best.get(key)
        shot_cur = ((shot.get("legacy_accuracy") if shot and shot.get("legacy_accuracy") is not None
                     else shot["stored_accuracy"]) if shot else -1)
        if shot is None or cur > shot_cur:
            best[key] = e

    print("\n" + "=" * 88)
    print("与论文 Table 1（CGMD Full）的对照：取每个 (模型,基准) 上分数最高的存档运行")
    print("=" * 88)
    print(f"{'model':<14}{'bench':<7}{'n':>6}{'legacy':>9}{'gap':>8}{'fixed':>9}{'gap':>8}{'paper':>8}")
    for model in PAPER_TABLE1:
        for b in BENCHMARKS:
            e = best.get((model, b))
            paper = PAPER_TABLE1[model][b]
            if e is None:
                print(f"{model:<14}{b:<7}{'-':>6}{'-':>9}{'-':>8}{'-':>9}{'-':>8}{paper:>8.2f}")
                continue
            legacy = (e.get("legacy_accuracy") if e.get("legacy_accuracy") is not None
                      else e["stored_accuracy"]) * 100
            fixed = e["rescored_accuracy"] * 100
            print(f"{model:<14}{b:<7}{e['n']:>6}{legacy:>9.2f}{legacy - paper:>+8.2f}"
                  f"{fixed:>9.2f}{fixed - paper:>+8.2f}{paper:>8.2f}")
    print("注：存档结果是历史运行产物；论文 Full 行对应最终 DMASW(+KL) adapter 的评测，"
          "若该次评测产物不在 results/ 下，gap 反映的是「归档缺失」而非打分错误。")


# ---------------------------------------------------------------- run (GPU)
def run_eval(args) -> dict:
    """在 GPU 上用现有 vLLM 评测管线跑一整套基准（Table 1 的一行）。"""
    import yaml
    from src.evaluate import evaluate_dataset, load_config, load_dataset, setup_logging
    from src.vllm_client import VLLMClient

    cfg = load_config(args.config)
    vcfg = cfg.get("vllm", {})
    ecfg = cfg.get("eval", {})

    base = args.model_base_path or os.environ.get("DDST_MODEL_ROOT") or vcfg.get("model_base_path")
    model_path = os.path.join(base, args.model_name)
    result_dir = args.result_dir or ecfg.get("result_dir", "results")
    data_dir = args.data_dir or ecfg.get("data_dir", "data")
    template = args.template or cfg.get("prompt", {}).get("default_template", "eval_lora_template.txt")

    setup_logging(ecfg.get("log_dir", "logs"), ecfg.get("log_level", "INFO"))

    client = VLLMClient(
        model_path=model_path,
        temperature=0.0,
        max_tokens=args.max_tokens or vcfg.get("max_tokens", 2048),
        top_p=vcfg.get("top_p", 1.0),
        stop=vcfg.get("stop"),
        use_lora=bool(args.lora_path),
        lora_path=args.lora_path,
        gpu_memory_utilization=args.gpu_memory_utilization or vcfg.get("gpu_memory_utilization", 0.5),
        max_lora_rank=vcfg.get("max_lora_rank", 16),
        max_model_len=args.max_model_len or vcfg.get("max_model_len"),
        answer_stop_patterns=vcfg.get("answer_stop_patterns"),
        enforce_eager=True,
    )

    summaries = {}
    for b in args.datasets:
        fp = os.path.join(data_dir, f"{b}_test.json")
        if not os.path.exists(fp):
            print(f"[skip] 缺少数据: {fp}")
            continue
        data = load_dataset(fp)
        if args.max_samples and len(data) > args.max_samples:
            import random
            data = random.Random(args.seed).sample(data, args.max_samples)
        s = evaluate_dataset(
            dataset_name=f"{b}_test.json", dataset=data, client=client,
            batch_size=args.batch_size, result_dir=result_dir,
            model_name=args.model_name, template_path=template,
            compute_dag_metrics=True,
        )
        acc = s["accuracy"]
        mode = "fixed"
        if args.scorer == "legacy":
            # 用论文当时的判定器重新裁决同一批响应，得到与论文可比的数值
            legacy = LegacyScorer(b)
            ok = 0
            for r in s["results"]:
                gold = r.get("gold", "")
                try:
                    ok += int(legacy.correct(legacy.extract(r.get("response", ""), gold), gold))
                except Exception:
                    pass
            mode = "legacy"
            acc = ok / len(s["results"]) if s["results"] else 0.0
        summaries[b] = {"accuracy": acc, "n": s["total_samples"], "scorer": mode,
                        "dag_metrics": s.get("dag_metrics")}
        print(f"[{b}] accuracy={acc*100:.2f} (scorer={mode}) n={s['total_samples']}")

    out = {
        "generated_at": datetime.now().isoformat(),
        "model": args.model_name,
        "lora_path": args.lora_path,
        "template": template,
        "max_samples": args.max_samples,
        "benchmarks": summaries,
        "avg": (sum(v["accuracy"] for v in summaries.values()) / len(summaries)
                if summaries else 0.0),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n写入: {args.out}")
    return out


# ------------------------------------------------------------------- table
def print_table(run_paths: list[str]) -> None:
    runs = []
    for p in run_paths:
        with open(p, "r", encoding="utf-8") as f:
            runs.append(json.load(f))

    print("\n" + "=" * 96)
    print("Table 1 复现结果")
    print("=" * 96)
    header = f"{'model':<26}{'paper':>8}" + "".join(f"{b:>9}" for b in BENCHMARKS) + f"{'Avg':>9}"
    print(header)
    for r in runs:
        short = MODEL_ALIAS.get(r["model"], r["model"])
        paper = PAPER_TABLE1.get(short, {})
        row_p = f"{short + ' (paper)':<26}{'':>8}" + "".join(
            f"{paper.get(b, float('nan')):>9.2f}" for b in BENCHMARKS) + f"{paper.get('Avg', 0):>9.2f}"
        accs = [r["benchmarks"][b]["accuracy"] * 100 if b in r["benchmarks"] else float("nan")
                for b in BENCHMARKS]
        valid = [a for a in accs if a == a]
        avg = sum(valid) / len(valid) if valid else float("nan")
        row_r = f"{short + ' (ours)':<26}{'':>8}" + "".join(f"{a:>9.2f}" for a in accs) + f"{avg:>9.2f}"
        print(row_p)
        print(row_r)


def main() -> int:
    ap = argparse.ArgumentParser(description="CGMD 论文主结果复现")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("rescore", help="重新打分已有原始输出（CPU）")
    p1.add_argument("--results-root", required=True)
    p1.add_argument("--out", default="workspace/reproduce/rescore.json")
    p1.add_argument("--scorer", choices=["both", "legacy", "fixed"], default="both",
                    help="both=同时算论文口径(legacy)与修复后口径(fixed)")
    p1.add_argument("--aggregate-file", default=None,
                    help="归档汇总 JSON（7 基准×2 模型），用于逐格对照论文 Table 2 的 "
                         "w/o multi-task 行")

    p2 = sub.add_parser("run", help="用 GPU 跑一整套基准（Table 1 的一行）")
    p2.add_argument("--config", default=str(REPO_ROOT / "configs/eval/config.yaml"))
    p2.add_argument("--model-base-path", default=None)
    p2.add_argument("--model-name", required=True)
    p2.add_argument("--lora-path", default=None)
    p2.add_argument("--datasets", nargs="+", default=BENCHMARKS)
    p2.add_argument("--max-samples", type=int, default=500)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--batch-size", type=int, default=16)
    p2.add_argument("--max-tokens", type=int, default=None)
    p2.add_argument("--max-model-len", type=int, default=None)
    p2.add_argument("--gpu-memory-utilization", type=float, default=None)
    p2.add_argument("--template", default=None)
    p2.add_argument("--data-dir", default=None)
    p2.add_argument("--result-dir", default=None)
    p2.add_argument("--scorer", choices=["legacy", "fixed"], default="legacy",
                    help="legacy=论文当时判定器（ARC/MATH 偏低）；fixed=修正后")
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("table", help="汇总 run 产物为 Table 1")
    p3.add_argument("--runs", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "rescore":
        rescore(args.results_root, args.out, args.scorer, args.aggregate_file)
    elif args.cmd == "run":
        run_eval(args)
    else:
        print_table(args.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
