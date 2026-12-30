#!/usr/bin/env python3
"""论文 Figure 2 的可执行实现：DAG-augmented inference 四条件对比。

四个条件：
  zero-shot   仅题目
  few-shot    题目 + 少量示例（模板 reasoning_few_shot.md）
  dag-gen     先让模型**自己生成** DAG，再把该 DAG 注入上下文推理
  dag-val     注入**通过可执行性验证**的 DAG（数据里的 positive.dag / fused_dag）

论文结论依赖的关键对照是 dag-gen vs dag-val：只有通过可执行性验证的图才稳定
带来提升（Figure 2 "Only dag-val consistently improves solving"）。

本脚本对每个样本做两阶段生成：
  stage 1 (仅 dag-gen)  : q  -> Ĝ      (DAG generation)
  stage 2 (所有条件)     : context + q -> reasoning + Final Answer
dag-val 直接使用数据中已验证的图，因此不需要额外模型；如需真正复验 Ĝ，可用
`--verify-generated` 打开第二个 vLLM 实例做可执行性验证（成本较高）。

用法：
  python eval/context_test/src/dag_effect_test.py \
      --model-base-path $DDST_MODEL_ROOT --model-name google/gemma-7b-it \
      --dataset GSM8K --max-samples 200 --output results/dag_effect
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402

CONTEXT_TEST_ROOT = EVAL_ROOT / "context_test"
TEMPLATE_DIR = CONTEXT_TEST_ROOT / "templates"
DATA_DIR = CONTEXT_TEST_ROOT / "data"

CONDITIONS = ["zero_shot", "few_shot", "dag_gen", "dag_val"]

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


def load_template(name: str) -> str:
    path = TEMPLATE_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_answer(text: str) -> str:
    m = re.search(r"Final Answer:\s*(.+?)(?:\n|$)", text or "", re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"[Tt]he answer is\s+(.+?)(?:\n|\.|$)", text or "")
    return m.group(1).strip() if m else (text or "").strip().splitlines()[-1:] and (text or "").strip().splitlines()[-1] or ""


def normalize(text: str) -> str:
    s = str(text or "").strip().lower()
    s = s.replace("$", "").replace(",", "").replace("%", "")
    s = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = s.strip(" \t\r\n\"'`.,;:!?()[]{}")
    return re.sub(r"\s+", " ", s)


def is_correct(pred: str, gold) -> bool:
    try:
        return abs(float(normalize(pred)) - float(normalize(gold))) < 0.01
    except (TypeError, ValueError):
        return normalize(pred) == normalize(gold)


def extract_generated_dag(text: str) -> str:
    """从模型输出中抽取 [Causes]/[Effect] 行（去掉解释与最终答案）。"""
    lines = [ln.strip() for ln in (text or "").splitlines()]
    clauses = [ln for ln in lines if "[Causes]" in ln and "[Effect]" in ln]
    if clauses:
        return "\n".join(clauses)
    m = re.search(r"(#\s*DAG\b)(.*?)(?:#\s*Reasoning\b|Final Answer|$)", text or "", re.DOTALL)
    return m.group(2).strip() if m else ""


def gold_dag_of(sample: dict) -> str:
    """已通过可执行性验证的图（dag-val 条件）。"""
    for key in ("dag", "fused_dag"):
        if sample.get(key):
            return sample[key]
    pos = sample.get("positive")
    if isinstance(pos, dict) and pos.get("dag"):
        return pos["dag"]
    if isinstance(pos, list):
        for p in pos:
            if isinstance(p, dict) and p.get("dag"):
                return p["dag"]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Figure 2: zero-shot / few-shot / dag-gen / dag-val 对比")
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"), required=False)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--dataset", default="GSM8K")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--fewshot-num", type=int, default=3)
    ap.add_argument("--output", default=str(EVAL_ROOT / "results" / "dag_effect"))
    args = ap.parse_args()

    data_path = DATA_DIR / f"{args.dataset}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    import random
    if args.max_samples and len(data) > args.max_samples:
        data = random.Random(args.seed).sample(data, args.max_samples)

    zero_tpl = load_template("zero_shot.md")
    few_tpl = load_template("reasoning_few_shot.md")
    dag_tpl = load_template("zero_shot_with_causal_graph.md")

    role_path = TEMPLATE_DIR / "helper" / "role.md"
    role = role_path.read_text(encoding="utf-8").strip() if role_path.exists() else "You are a helpful assistant."

    fewshot_examples = []
    fewshot_path = TEMPLATE_DIR / "helper" / "reasoning_fewshot.md"
    if fewshot_path.exists() and args.fewshot_num > 0:
        tpl = fewshot_path.read_text(encoding="utf-8")
        for sample in data[: args.fewshot_num]:
            try:
                fewshot_examples.append(tpl.format(**{
                    "question": sample.get("question", ""),
                    "forward_reasoning": sample.get("forward_reasoning", ""),
                    "gold_answer": sample.get("gold_answer", ""),
                }))
            except KeyError:
                break
    examples_block = "\n".join(fewshot_examples)

    client = VLLMClient(
        model_path=os.path.join(args.model_base_path, args.model_name) if args.model_base_path else args.model_name,
        temperature=0.0,
        max_tokens=args.max_tokens,
        use_lora=bool(args.lora_path),
        lora_path=args.lora_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )

    # ---- stage 1: dag-gen（模型自己生成 DAG）
    dag_prompts = [DAG_GENERATION_PROMPT.format(question=s.get("question", "")) for s in data]
    generated_dags = client.generate_batch(dag_prompts)
    generated_dags = [extract_generated_dag(g) for g in generated_dags]

    # ---- stage 2: 四种条件的推理提示
    condition_prompts: dict[str, list[str]] = {c: [] for c in CONDITIONS}
    for sample, gen_dag in zip(data, generated_dags):
        q = sample.get("question", "")
        condition_prompts["zero_shot"].append(zero_tpl.format(role=role, question=q))
        condition_prompts["few_shot"].append(
            few_tpl.format(role=role, examples=examples_block, question=q))
        condition_prompts["dag_gen"].append(
            dag_tpl.format(role=role, question=q, dag=gen_dag or "(no causal graph)"))
        condition_prompts["dag_val"].append(
            dag_tpl.format(role=role, question=q, dag=gold_dag_of(sample) or "(no causal graph)"))

    results: dict[str, dict] = {}
    for cond in CONDITIONS:
        outputs = client.generate_batch(condition_prompts[cond])
        per_sample = []
        correct = 0
        for sample, out in zip(data, outputs):
            pred = extract_answer(out)
            ok = is_correct(pred, sample.get("gold_answer", ""))
            correct += int(ok)
            per_sample.append({
                "question": sample.get("question", "")[:200],
                "gold_answer": sample.get("gold_answer"),
                "predicted": pred,
                "is_correct": ok,
                "response": out,
            })
        acc = correct / len(data) if data else 0.0
        results[cond] = {"accuracy": acc, "correct": correct, "total": len(data), "samples": per_sample}
        print(f"[{cond}] accuracy={acc:.4f} ({correct}/{len(data)})")

    os.makedirs(args.output, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = os.path.join(args.output, f"dag_effect_{args.dataset}_{stamp}.json")
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": args.dataset,
            "model": args.model_name,
            "lora_path": args.lora_path,
            "max_samples": len(data),
            "conditions": {c: {k: v for k, v in r.items() if k != "samples"}
                           for c, r in results.items()},
            "generated_dags": generated_dags,
            "samples": {c: r["samples"] for c, r in results.items()},
        }, f, indent=2, ensure_ascii=False)

    # ---- Figure 2 表格 + CSV
    lines = [
        "| Condition | Accuracy (%) | Correct | Total |",
        "|---|---|---|---|",
    ]
    for cond in CONDITIONS:
        r = results[cond]
        lines.append(f"| {cond} | {r['accuracy'] * 100:.2f} | {r['correct']} | {r['total']} |")
    table = "\n".join(lines)
    table_path = os.path.join(args.output, f"dag_effect_{args.dataset}_{stamp}.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(f"# Figure 2: DAG-augmented inference on {args.dataset}\n\n")
        f.write(f"- model: `{args.model_name}`\n- lora: `{args.lora_path}`\n")
        f.write(f"- samples: {len(data)}\n\n{table}\n")

    print("\n" + table)
    print(f"\n明细: {detail_path}\n表格: {table_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
