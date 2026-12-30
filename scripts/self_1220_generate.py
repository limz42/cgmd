#!/usr/bin/env python3
"""1220 自生成 DAG 实验：学生模型自己生成并验证 DAG。

条件（严格按旧 1202 协议，仅把生成器换成本学生）：
  dag_q   : 只给问题，单次采样，不验证。
  dag_qc  : 问题 + 教师前向推理，单次采样，不验证（表中验证列视为笔误）。
  dag_qca : 问题 + 教师前向推理；最多 3 轮候选生成，每轮用学生模型验证
            （可解析、无环才送验证；答案与 gold 匹配即通过）；
            取第一个通过验证的候选，全部不通过回退最后一次生成的图。

候选第 1 轮复用 dag_qc 的图（同一分布，节省一次生成）。

输出（--out-root 下）：
  q/<DS>.json          {question: graph}
  qc/<DS>.json         {question: graph}
  qca/<DS>.json        {question: graph}
  qca_detail/<DS>.json 逐题候选、验证答案与通过情况
  _summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data-generate"))

from src.prompt_loader import load_prompt, load_fewshot, format_prompt_with_fewshot  # noqa: E402
from src.utils import extract_answer_from_reasoning, check_answer_match  # noqa: E402
from src.dag_utils import is_valid_dag  # noqa: E402


def _load_vllm_client():
    path = REPO / "eval" / "src" / "vllm_client.py"
    spec = importlib.util.spec_from_file_location("eval_vllm_client_self1220", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VLLMClient


VLLMClient = _load_vllm_client()

PROMPTS_DIR = REPO / "data-generate" / "prompts"
CTX_DIR = REPO / "eval" / "context_test" / "data"
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
FEWSHOT_NUM = 3

# 与 eval/context_test/src/dag_val_table.py 完全相同的逐数据集作答要求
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


def parse_graph(text: str) -> str:
    """与 gen_dag_variants.parse_graph 相同。"""
    raw = (text or "").replace("**", "").strip()
    if not raw:
        return ""

    def clean(seg: str) -> str:
        seg = re.split(r"\[[A-Za-z][A-Za-z ]*\]", seg)[0]
        seg = re.sub(r"^\s*[-*•]\s*", "", seg, flags=re.M)
        seg = re.sub(r"\s*\n\s*", " ", seg)
        return seg.strip(" .;:\t\n-")

    chunks = re.split(r"\[Causes\]\s*:?", raw, flags=re.I)[1:]
    out = []
    for ch in chunks:
        m = re.search(r"\[Effect\]\s*:?", ch, flags=re.I)
        if not m:
            continue
        cause, effect = clean(ch[:m.start()]), clean(ch[m.end():])
        if cause and effect:
            out.append(f"[Causes]: {cause}  [Effect]: {effect}")
    return "\n".join(out)[:4000]


def build_prompts(mode: str, dataset: str, samples: list[dict]) -> list[str]:
    names = (("dag_generation_q.md", "generation_fewshot_q.md") if mode == "q"
             else ("dag_generation.md", "generation_fewshot.md"))
    gen_tpl = (PROMPTS_DIR / "pos_generate" / names[0]).read_text(encoding="utf-8")
    fs_tpl = (PROMPTS_DIR / "pos_generate" / names[1]).read_text(encoding="utf-8")
    fewshot = []
    for name in (f"{dataset}.json", "default.json"):
        p = PROMPTS_DIR / "pos_generate" / "fewshot" / name
        if p.exists():
            fewshot = json.loads(p.read_text(encoding="utf-8"))[:FEWSHOT_NUM]
            break
    block = "\n".join(fs_tpl.format(index=i + 1, **ex) for i, ex in enumerate(fewshot))
    prompts = []
    for s in samples:
        p = gen_tpl.replace("{examples}", block).replace("{question}", s.get("question", ""))
        if mode == "qc":
            p = p.replace("{forward_reasoning}", s.get("forward_reasoning", ""))
        prompts.append(p)
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="模型名（相对 model-base-path）")
    ap.add_argument("--student-short", required=True, help="结果目录名，如 gemma-7b-it")
    ap.add_argument("--model-base-path", default="/workspace/models")
    ap.add_argument("--rows-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=3)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.38)
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0)
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--prefix-caching", action="store_true")
    ap.add_argument("--fewshot-num", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    for sub in ("q", "qc", "qca", "qca_detail"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    rows_root = Path(args.rows_root)
    model_path = str(Path(args.model_base_path) / args.student)

    client = VLLMClient(
        model_path=model_path, temperature=0.3, top_p=0.9,
        max_tokens=args.max_tokens, gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len, enforce_eager=True,
        cpu_offload_gb=args.cpu_offload_gb,
        enable_prefix_caching=(True if args.prefix_caching else None),
        max_num_seqs=(args.max_num_seqs or None),
        chat_template_kwargs=({"enable_thinking": False} if args.no_thinking else None),
    )
    client._lazy_init()
    tokenizer = client._llm.get_tokenizer()

    def chat(prompts: list[str]) -> list[str]:
        formatted = [tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
            **client.chat_template_kwargs) for p in prompts]
        return client.generate_batch(formatted)

    val_template = load_prompt(str(PROMPTS_DIR), "pos_generate", "dag_validation.md")
    val_fewshot_template = load_prompt(str(PROMPTS_DIR), "pos_generate", "validation_fewshot.md")

    summary_path = out_root / "_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for ds in args.datasets:
        t0 = time.time()
        q_path = out_root / "q" / f"{ds}.json"
        qc_path = out_root / "qc" / f"{ds}.json"
        qca_path = out_root / "qca" / f"{ds}.json"
        detail_path = out_root / "qca_detail" / f"{ds}.json"
        if args.skip_existing and q_path.exists() and qc_path.exists() and qca_path.exists() and detail_path.exists():
            print(f"[skip] {ds} 已完成", flush=True)
            continue

        rows = json.loads((rows_root / f"{ds}.json").read_text(encoding="utf-8"))["rows"]
        if args.limit:
            rows = rows[:args.limit]
        ctx = {s["question"]: s.get("forward_reasoning", "")
               for s in json.loads((CTX_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        samples = [{"question": r["question"], "forward_reasoning": ctx.get(r["question"], "")}
                   for r in rows]
        golds = [r["gold_answer"] for r in rows]
        n = len(rows)

        # 1) dag_q：只给问题，单次采样
        if q_path.exists():
            q_graphs = json.loads(q_path.read_text(encoding="utf-8"))
            print(f"[{ds}] 复用已有 q 图", flush=True)
        else:
            prompts = build_prompts("q", ds, samples)
            raws = []
            for i in range(0, n, args.batch_size):
                raws.extend(chat(prompts[i:i + args.batch_size]))
                print(f"  [{ds}/q] {min(i + args.batch_size, n)}/{n}", flush=True)
            q_graphs = {r["question"]: parse_graph(g) for r, g in zip(rows, raws)}
            q_path.write_text(json.dumps(q_graphs, ensure_ascii=False, indent=2), encoding="utf-8")

        # 2) dag_qc：问题 + 前向推理，单次采样（候选 1 轮复用）
        if qc_path.exists():
            qc_graphs = json.loads(qc_path.read_text(encoding="utf-8"))
            print(f"[{ds}] 复用已有 qc 图", flush=True)
        else:
            prompts = build_prompts("qc", ds, samples)
            raws = []
            for i in range(0, n, args.batch_size):
                raws.extend(chat(prompts[i:i + args.batch_size]))
                print(f"  [{ds}/qc] {min(i + args.batch_size, n)}/{n}", flush=True)
            qc_graphs = {r["question"]: parse_graph(g) for r, g in zip(rows, raws)}
            qc_path.write_text(json.dumps(qc_graphs, ensure_ascii=False, indent=2), encoding="utf-8")

        # 3) qca：候选 1 = qc 图；未通过则最多追加生成到 max_iterations 轮
        fewshot = load_fewshot(str(PROMPTS_DIR), "pos_generate", f"{ds}.json")[:args.fewshot_num]
        val_prompts_template = build_prompts("qc", ds, samples)  # 用于取 raw 不方便；单独保存
        val_prompts_text = val_prompts_template if args.limit else None
        candidates = [[{"dag": qc_graphs.get(r["question"], ""), "valid": False,
                        "pass": False, "answer": None, "tail": ""}]
                      for r in rows]
        for i, r in enumerate(rows):
            candidates[i][0]["valid"] = is_valid_dag(candidates[i][0]["dag"])

        def validate_items(items: list[tuple[int, int]]) -> None:
            """items: (row_idx, attempt_idx) for candidates to validate."""
            if not items:
                return
            client.temperature = 0.1
            jobs, discarded = [], 0
            tokenizer_local = tokenizer

            def build_val_prompt(q: str, dag: str, n_fs: int) -> str:
                instr = f"# Instruct\n{DATASET_INSTRUCT[ds]}\n\n"
                return instr + format_prompt_with_fewshot(
                    val_template, val_fewshot_template, fewshot[:n_fs],
                    num_examples=n_fs, question=q, dag=dag)

            budget = args.max_model_len - args.max_tokens - 64
            for ri, ai in items:
                dag = candidates[ri][ai]["dag"]
                q = rows[ri]["question"]
                n_fs = len(fewshot)
                prompt = build_val_prompt(q, dag, n_fs)
                n_tok = len(tokenizer_local.encode(prompt))
                while n_tok > budget and n_fs > 0:
                    n_fs -= 1
                    prompt = build_val_prompt(q, dag, n_fs)
                    n_tok = len(tokenizer_local.encode(prompt))
                if n_tok > budget:
                    discarded += 1
                    continue
                jobs.append((ri, ai, prompt))
            print(f"  [{ds}/val] 验证候选 {len(jobs)}（超出预算 {discarded}）", flush=True)
            for start in range(0, len(jobs), args.batch_size):
                batch = jobs[start:start + args.batch_size]
                outs = chat([p for _, _, p in batch])
                for (ri, ai, _), resp in zip(batch, outs):
                    clean = re.sub(r"\*+", "", resp or "")
                    ans = extract_answer_from_reasoning(clean)
                    ok = bool(check_answer_match(ans, golds[ri]))
                    c = candidates[ri][ai]
                    c["pass"] = ok
                    c["answer"] = ans
                    c["tail"] = (resp or "")[-200:]
                print(f"  [{ds}/val] {min(start + args.batch_size, len(jobs))}/{len(jobs)}", flush=True)
            client.temperature = 0.3

        # 验证候选 1
        validate_items([(i, 0) for i in range(n) if candidates[i][0]["valid"]])

        for attempt in range(1, args.max_iterations):
            active = [i for i in range(n)
                      if not any(c["pass"] for c in candidates[i])]
            if not active:
                break
            print(f"  [{ds}] 第 {attempt + 1} 轮生成 {len(active)} 题", flush=True)
            prompts = build_prompts("qc", ds, [samples[i] for i in active])
            raws = []
            for j in range(0, len(prompts), args.batch_size):
                raws.extend(chat(prompts[j:j + args.batch_size]))
                print(f"  [{ds}/qc-r{attempt + 1}] {min(j + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)
            for ri, raw in zip(active, raws):
                g = parse_graph(raw)
                candidates[ri].append({"dag": g, "valid": is_valid_dag(g),
                                       "pass": False, "answer": None, "tail": ""})
            validate_items([(ri, len(candidates[ri]) - 1) for ri in active
                            if candidates[ri][-1]["valid"]])
            # 断点保存候选明细
            save_tmp = {
                "dataset": ds, "n": n,
                "rows": [{"question": r["question"], "gold_answer": g,
                          "attempts": candidates[i]} for i, (r, g) in enumerate(zip(rows, golds))],
            }
            detail_path.write_text(json.dumps(save_tmp, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

        qca_graphs = {}
        n_pass = n_fallback = n_invalid_all = 0
        detail_rows = []
        for i, r in enumerate(rows):
            c = candidates[i]
            picked = next((x for x in c if x["pass"]), None)
            if picked is None:
                chosen = c[-1]
                n_fallback += 1
            else:
                chosen = picked
                n_pass += 1
            if not chosen["valid"]:
                n_invalid_all += 1
            qca_graphs[r["question"]] = chosen["dag"]
            detail_rows.append({
                "question": r["question"], "gold_answer": golds[i],
                "attempts": c,
                "first_pass_attempt": next((j for j, x in enumerate(c) if x["pass"]), None),
                "chosen": chosen["dag"], "fallback": picked is None,
            })
        qca_path.write_text(json.dumps(qca_graphs, ensure_ascii=False, indent=2), encoding="utf-8")
        detail_payload = {
            "dataset": ds, "student": args.student, "student_short": args.student_short,
            "n": n, "rows": detail_rows,
            "stats": {
                "n": n,
                "attempts_total": sum(len(c) for c in candidates),
                "attempts_per_q": round(sum(len(c) for c in candidates) / n, 3),
                "pass": n_pass, "fallback": n_fallback,
                "fallback_rate": round(100 * n_fallback / n, 2),
                "no_valid_chosen": n_invalid_all,
                "pass_attempt_rate": round(100 * sum(1 for c in candidates if any(x["pass"] for x in c)) / n, 2),
            },
        }
        detail_path.write_text(json.dumps(detail_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[ds] = {**detail_payload["stats"], "sec": round(time.time() - t0, 1),
                       "student": args.student, "student_short": args.student_short}
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{ds}] 完成 {summary[ds]['sec']}s，通过率 {summary[ds]['pass_attempt_rate']}% "
              f"回落 {summary[ds]['fallback_rate']}%", flush=True)

        # 释放大对象（逐数据集循环）
        del rows, samples, q_graphs, qc_graphs, qca_graphs, candidates

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
