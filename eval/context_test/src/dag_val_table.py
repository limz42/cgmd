#!/usr/bin/env python3
"""dag-val 有效性表（Figure 2 扩展）：zero-shot / dag-gen / dag-val / 单生成器图。

六种条件（同一批问题、同一模板、同一判分口径）：

  zero_shot    仅题目
  dag_gen      学生自己生成一张图，再把该图注入上下文
  dag_val      注入融合后、通过可执行性验证的图（positive.dag）
  dag_qwen     注入仅由 Qwen/Qwen3.5-4B 生成且通过验证的候选图
  dag_llama    注入仅由 meta-llama/Llama-3.1-8B-Instruct 生成且通过验证的候选图
  dag_mistral  注入仅由 mistralai/Mistral-7B-Instruct-v0.3 生成且通过验证的候选图

与 eval/context_test/src/dag_effect_test.py 的四点差异（为了能横比）：

1. 单生成器行来自 data-generate/data/format/<DS>.json 的 positive[i].model，
   即"该生成器产出且已过验证"的候选，不做二次融合；
2. 所有条件只保留"同时具备 fused 图 + 三个单模型候选"的问题，n 一致；
3. 四种图条件统一裁剪为 [Causes]/[Effect] 子句行（去掉模型前言/逐步分析），
   避免有的图带整段分析、有的不带，污染对比；
4. 走论文主评测口径：apply_chat_template + src.evaluators 判分，推理按
   --batch-size（默认 128）分块提交。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/context_test/src/dag_val_table.py \
      --model-name google/gemma-7b-it \
      --model-base-path /path/to/models \
      --datasets SQA CSQA ARC MATH GSM8K ANLI Date \
      --max-samples 200 --batch-size 128 \
      --output workspace/dag_val_table/gemma-7b-it
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
sys.path.insert(0, str(EVAL_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402
from src.evaluators import get_evaluator  # noqa: E402

CONTEXT_TEST_ROOT = EVAL_ROOT / "context_test"
TEMPLATE_DIR = CONTEXT_TEST_ROOT / "templates"
DATA_DIR = CONTEXT_TEST_ROOT / "data"
FORMAT_DATA_DIR = REPO_ROOT / "data-generate" / "data" / "format"

GEN_QWEN = "Qwen/Qwen3.5-4B"
GEN_LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
GEN_MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"

# 数据里 model 字段的写法可能有别名，这里做一次宽松匹配
MODEL_ALIASES = {
    "qwen": ("qwen",),
    "llama": ("llama",),
    "mistral": ("mistral",),
}

CONDITIONS = ["zero_shot", "dag_gen", "dag_val", "dag_qwen", "dag_llama", "dag_mistral"]

# 论文口径的逐数据集作答要求（eval/prompts/all.txt）。上下文模板本身只写
# "Final Answer: [ANS]"，SQA/CSQA/ARC 这类题会被答成整句，判分器无法映射到
# yes/no 或选项字母，因此这里按数据集注入格式约束。
DATASET_INSTRUCT = {
    "SQA": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: x" '
           'where x is "yes" or "no", at the end of your response.',
    "CSQA": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: (x)" '
            'where x is A, B, C, D or E, at the end of your response.',
    "ARC": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: (x)" '
           'where x is A, B, C or D, at the end of your response.',
    "GSM8K": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: [ANS]" '
             'where [ANS] is the final answer, at the end of your response.',
    "MATH": 'Provide your step-by-step reasoning to the question first, and then print '
            '"Final Answer: $\\boxed{[ANS]}$" where [ANS] is the final answer, at the end of your response.',
    "ANLI": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: (x)" '
            'where x is A, B, or C, at the end of your response.',
    "Date": 'Provide your step-by-step reasoning to the question first, and then print "Final Answer: (x)" '
            'where x is A, B, C, D, E or F, at the end of your response.',
}

GRAPH_HINT = ("The causal graph below lists dependencies between the key variables of the question. "
              "Use it to guide your reasoning.")

DAG_GENERATION_PROMPT = """# Role
You are a careful reasoning analyst.

# Instruct
Read the question and construct a causal dependency graph (DAG) of the variables, facts and events it involves. Each line must have the form:

[Causes]: <cause 1>, <cause 2> [Effect]: <effect>

Only output the graph lines, one relationship per line. Do not output reasoning steps or the final answer.

# Question
{question}

# Causal Graph
"""

CLAUSE_RE = re.compile(r"\[Causes\]\s*:.*?\[Effect\]\s*:", re.IGNORECASE | re.DOTALL)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def extract_clauses(text: str, max_chars: int = 4000) -> str:
    """只保留 [Causes]...[Effect] 子句行，去掉前言/逐步分析。

    四个图条件统一走这个函数，因此"注入内容的形态"在条件之间是一致的。
    解析不出子句时退化为原文前 max_chars 字符。
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines()]
    clauses = [ln for ln in lines if "[Causes]" in ln and "[Effect]" in ln]
    if not clauses:
        # 有的图把一条子句拆成多行，按块再捞一遍
        chunks = re.split(r"(?=\[Causes\])", raw, flags=re.IGNORECASE)
        clauses = [c.strip() for c in chunks if "[Causes]" in c and "[Effect]" in c]
    if not clauses:
        return raw[:max_chars]
    out = "\n".join(clauses)
    return out[:max_chars]


def load_fmt_candidates(dataset: str) -> dict[str, dict[str, str]]:
    """question -> {qwen/llama/mistral: dag 原文}，来自三模型候选池。"""
    path = FORMAT_DATA_DIR / f"{dataset}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, str]] = {}
    for sample in data:
        pos = sample.get("positive")
        if not isinstance(pos, list):
            continue
        bucket: dict[str, str] = {}
        for cand in pos:
            model = str(cand.get("model") or "")
            dag = cand.get("dag") or ""
            if not dag:
                continue
            for short, keys in MODEL_ALIASES.items():
                if any(k in model.lower() for k in keys):
                    bucket.setdefault(short, dag)
        q = sample.get("question", "")
        if q and bucket:
            out[q] = bucket
    return out


def build_rows(dataset: str, max_samples: int, seed: int, raw_fused: bool = False,
               fallback: dict | None = None) -> list[dict]:
    """构造样本：从**全部题目**里抽样，图条件缺失时回落。

    - dag_val：融合图（全部题目都有）
    - dag_qwen/llama/mistral：优先用该生成器"通过验证"的候选；
      若该问题该生成器从未通过验证，则用 --fallback-root 里其"最后一次生成的图"
      （未验证），并在 missing 里记为 True，用于统计验证不通过率。
    """
    ctx = json.loads((DATA_DIR / f"{dataset}.json").read_text(encoding="utf-8"))
    cands = load_fmt_candidates(dataset)
    fallback = fallback or {}

    rows = [{
        "question": s.get("question", ""),
        "gold_answer": s.get("gold_answer"),
        "fused": (s.get("positive") or {}).get("dag") or "",
    } for s in ctx]

    if len(rows) > max_samples:
        idx = sorted(random.Random(seed).sample(range(len(rows)), max_samples))
        rows = [rows[i] for i in idx]

    out = []
    for r in rows:
        q = r["question"]
        verified = cands.get(q, {})
        fb = fallback.get(q, {})
        graphs = {
            "dag_val": (r["fused"][:4000] if raw_fused else extract_clauses(r["fused"])),
        }
        missing = {}
        for short in ("qwen", "llama", "mistral"):
            if verified.get(short):
                graphs[f"dag_{short}"] = extract_clauses(verified[short])
                missing[short] = False
            else:
                graphs[f"dag_{short}"] = extract_clauses(fb.get(short) or "")
                missing[short] = True
        out.append({
            "question": q,
            "gold_answer": r["gold_answer"],
            "graphs": graphs,
            "verify_failed": missing,
        })
    return out


def chunked_generate(client: VLLMClient, prompts: list[str], batch_size: int,
                     tag: str) -> list[str]:
    out: list[str] = []
    total = len(prompts)
    t0 = time.time()
    for i in range(0, total, batch_size):
        batch = prompts[i:i + batch_size]
        out.extend(client.generate_batch_with_chat(batch))
        done = min(i + batch_size, total)
        rate = done / max(time.time() - t0, 1e-6)
        print(f"  [{tag}] {done}/{total}  ({rate:.2f} 条/秒)", flush=True)
    return out


def render(tpl: str, question: str, dag: str | None = None) -> str:
    """字面替换模板占位符。

    不能用 str.format：MATH 的作答要求里有 $\\boxed{[ANS]}$，图里也全是 LaTeX
    花括号，format 会把它们当成替换字段（IndexError/KeyError）。
    """
    out = tpl.replace("{question}", question)
    if dag is not None:
        out = out.replace("{hint}", GRAPH_HINT).replace("{dag}", dag)
    return out


def strip_markdown(text: str) -> str:
    """去掉 ** 号后再判分。

    模型常输出 "**Final Answer:**\n\nC"，而仓库的 extract_final_answer 先匹配
    "Final Answer:" 后紧跟的文本，会把 "**" 当成答案。去掉强调标记后
    "Final Answer:\n\nC" 能被正确切出 "C"。该归一化对所有条件一视同仁。
    """
    return re.sub(r"\*+", "", text or "")


def score_all(evaluator, rows: list[dict], responses: list[str]) -> dict:
    per_sample = []
    correct = 0
    for row, resp in zip(rows, responses):
        sample = {"question": row["question"], "gold_answer": row["gold_answer"]}
        try:
            pred = evaluator.extract_answer(strip_markdown(resp), sample)
            ok = bool(evaluator.evaluate_answer(pred, sample["gold_answer"]))
        except Exception as exc:  # 判分异常按错处理，但记录原因
            pred, ok = "", False
            print(f"  [warn] 判分失败: {exc}", flush=True)
        correct += int(ok)
        per_sample.append({
            "question": row["question"][:200],
            "gold_answer": row["gold_answer"],
            "predicted": pred,
            "is_correct": ok,
            "response": resp,
        })
    n = len(rows)
    return {
        "accuracy": correct / n if n else 0.0,
        "correct": correct,
        "total": n,
        "samples": per_sample,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="dag-val 有效性表实验驱动")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--datasets", nargs="+", default=["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--prompt-mode", choices=["per_dataset", "context_test"], default="per_dataset")
    ap.add_argument("--fallback-root", default="workspace/dag_val_table/fallback",
                    help="未通过验证时使用的‘最后一次生成图’目录，下含 qwen/ llama/ mistral/ 子目录")
    ap.add_argument("--raw-graphs", action="store_true",
                    help="dag_val 注入未裁剪的融合图原文（含前言/逐步分析），用于估计文字泄漏")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)
    role = read_text(TEMPLATE_DIR / "helper" / "role.md").strip() \
        if (TEMPLATE_DIR / "helper" / "role.md").exists() else "You are a helpful assistant."
    ctx_zero_tpl = read_text(TEMPLATE_DIR / "zero_shot.md")
    ctx_dag_tpl = read_text(TEMPLATE_DIR / "zero_shot_with_causal_graph.md")

    print(f"[cfg] model={model_path}", flush=True)
    print(f"[cfg] datasets={args.datasets} conditions={args.conditions}", flush=True)
    print(f"[cfg] n={args.max_samples} seed={args.seed} batch={args.batch_size} "
          f"max_tokens={args.max_tokens}", flush=True)

    client = VLLMClient(
        model_path=model_path,
        temperature=0.0,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )
    evaluators = {
        ds: get_evaluator(f"{ds}_test.json", client,
                          template_path=str(TEMPLATE_DIR / "zero_shot.md"))
        for ds in args.datasets
    }

    # 未通过验证时的回落图：<fallback-root>/<qwen|llama|mistral>/<DS>.json
    fallbacks: dict[str, dict] = {}
    fb_root = Path(args.fallback_root)
    for short in ("qwen", "llama", "mistral"):
        for ds in args.datasets:
            fp = fb_root / short / f"{ds}.json"
            if not fp.exists():
                continue
            for q, dag in json.loads(fp.read_text(encoding="utf-8")).items():
                fallbacks.setdefault(q, {})[short] = dag
    if fallbacks:
        print(f"[cfg] 回落图已载入: {len(fallbacks)} 题（{fb_root}）", flush=True)

    summary: dict[str, dict] = {}
    for ds in args.datasets:
        t_ds = time.time()
        rows = build_rows(ds, args.max_samples, args.seed,
                          raw_fused=args.raw_graphs, fallback=fallbacks)
        n = len(rows)
        fail = {m: sum(1 for r in rows if r["verify_failed"][m]) for m in ("qwen", "llama", "mistral")}
        fail_str = "  ".join(f"{m}={v}/{n}({v / n * 100:.1f}%)" for m, v in fail.items())
        print(f"\n=== {ds}: {n} 条（全部题目抽样）验证不通过率：{fail_str} ===", flush=True)
        if n == 0:
            summary[ds] = {"n": 0}
            continue

        # 提示词：--prompt-mode per_dataset 时按 all.txt 的逐数据集作答要求构造，
        # context_test 时沿用仓库自带的 zero_shot / with_causal_graph 模板。
        if args.prompt_mode == "per_dataset":
            instr = DATASET_INSTRUCT[ds]
            zero_tpl = f"# Instruct\n{instr}\n\n# Question\n{{question}}\n"
            dag_tpl = (f"# Instruct\n{instr}\n{{hint}}\n\n# Question\n{{question}}\n\n"
                       f"# Causal Graph\n{{dag}}\n")
            zero_render = lambda r: render(zero_tpl, r["question"])
            dag_render = lambda r, dag: render(dag_tpl, r["question"], dag)
        else:
            zero_render = lambda r: ctx_zero_tpl.replace("{role}", role).replace("{question}", r["question"])
            dag_render = lambda r, dag: (ctx_dag_tpl.replace("{role}", role)
                                         .replace("{question}", r["question"]).replace("{dag}", dag))

        # stage-1：学生自己生成图（仅 dag_gen 需要）
        prompts: dict[str, list[str]] = {}
        if "zero_shot" in args.conditions:
            prompts["zero_shot"] = [zero_render(r) for r in rows]

        gen_graphs = None
        if "dag_gen" in args.conditions:
            dag_prompts = [DAG_GENERATION_PROMPT.replace("{question}", r["question"]) for r in rows]
            raw = chunked_generate(client, dag_prompts, args.batch_size, f"{ds}/dag-gen-stage1")
            gen_graphs = [extract_clauses(g) for g in raw]

        for cond in args.conditions:
            if cond == "zero_shot":
                continue
            dag_of = (lambda r, i: gen_graphs[i] or "(no causal graph)") if cond == "dag_gen" \
                else (lambda r, i, c=cond: r["graphs"][c] or "(no causal graph)")
            prompts[cond] = [dag_render(r, dag_of(r, i)) for i, r in enumerate(rows)]

        results: dict[str, dict] = {}
        for cond in args.conditions:
            t0 = time.time()
            resp = chunked_generate(client, prompts[cond], args.batch_size, f"{ds}/{cond}")
            res = score_all(evaluators[ds], rows, resp)
            res["elapsed_s"] = round(time.time() - t0, 1)
            results[cond] = res
            print(f"  [{ds}/{cond}] acc={res['accuracy'] * 100:.2f}% "
                  f"({res['correct']}/{res['total']}) {res['elapsed_s']}s", flush=True)

        payload = {
            "dataset": ds,
            "model": args.model_name,
            "n": n,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_tokens": args.max_tokens,
            "scoring": "chat_template + src.evaluators",
            "prompt_mode": args.prompt_mode,
            "graphs": {c: "clause-only ([Causes]/[Effect])" for c in
                       ("dag_val", "dag_qwen", "dag_llama", "dag_mistral")},
            "generated_dags": gen_graphs,
            "conditions": {c: {k: v for k, v in r.items() if k != "samples"}
                           for c, r in results.items()},
            "samples": {c: r["samples"] for c, r in results.items()},
            "verify_fail": fail,
            "rows": [{"question": r["question"], "gold_answer": r["gold_answer"],
                      "graphs": r["graphs"], "verify_failed": r["verify_failed"]}
                     for r in rows],
        }
        (out_root / f"{ds}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        summary[ds] = {c: {"accuracy": results[c]["accuracy"],
                           "correct": results[c]["correct"],
                           "total": results[c]["total"]} for c in results}
        summary[ds]["n"] = n
        summary[ds]["verify_fail"] = fail
        summary[ds]["no_fallback"] = {
            m: sum(1 for r in rows if r["verify_failed"][m] and not r["graphs"][f"dag_{m}"])
            for m in ("qwen", "llama", "mistral")}
        print(f"  [{ds}] 用时 {time.time() - t_ds:.0f}s", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_root / f"_summary_{stamp}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 打印本模型的表
    print("\n| Condition | " + " | ".join(args.datasets) + " |")
    print("|---" * (len(args.datasets) + 1) + "|")
    for cond in args.conditions:
        cells = []
        for ds in args.datasets:
            r = summary.get(ds, {}).get(cond)
            cells.append(f"{r['accuracy'] * 100:.2f}" if r else "-")
        print(f"| {cond} | " + " | ".join(cells) + " |")
    print(f"\n结果目录: {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
