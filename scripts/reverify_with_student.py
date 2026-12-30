#!/usr/bin/env python3
"""把可执行性验证的验证器换成学生模型本身，重放验证阶段（阶段 1/3）。

对每个 (问题, 生成器) 的候选图**按原始尝试顺序**重放一遍验证：

  - 候选池 = data-generate/data/format/<DS>.json 里该生成器的 negative（按轮次顺序）
    + positive（旧验证器 Qwen3.5-4B 判定通过的最后一个），即完整尝试历史；
  - 第 1 个被**学生自己**判定可执行的候选 = "通过验证"的图；
  - 全部不通过 → 注入"最后一次生成的图"（未验证），并计入验证不通过率。

提示词、fewshot、解码参数与 data-generate/src/dag_generator.py::_validate_dags 一致：
dag_validation.md + validation_fewshot.md（fewshot_num=3）、temperature=0.1、
max_tokens=1024、chat template。候选若不满足"可解析 + 无环"（is_valid_dag）则不送验证，
直接算失败（与论文式 (1) 一致）。

与 pipeline 的唯一差别是**作答格式约束**：pipeline 的验证提示词不指定答案格式，
Qwen3.5-4B 会自然输出 "Final Answer: no"，但 Gemma/Mistral 会写成整句
（"It is not customary ... during a funeral."），`check_answer_match` 无法映射到 gold，
会把失败率推到 100% —— 那是格式问题不是能力问题。因此这里在提示词前加上与评测
侧完全相同的逐数据集作答要求（dag_val_table.DATASET_INSTRUCT），并用同样的
strip_markdown 后再抽答案。`--answer-format none` 可复现 pipeline 原样（用于对照）。

用法：
  python scripts/reverify_with_student.py \
      --student google/gemma-7b-it \
      --datasets SQA ARC GSM8K \
      --rows-root workspace/dag_val_table/v3-n1000/gemma-7b-it \
      --out workspace/dag_val_table/verify_v4/gemma-7b-it
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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
    """eval/src 与 data-generate/src 都叫 src，按路径单独加载，避免包名冲突。"""
    path = REPO / "eval" / "src" / "vllm_client.py"
    spec = importlib.util.spec_from_file_location("eval_vllm_client", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VLLMClient


VLLMClient = _load_vllm_client()

PROMPTS_DIR = REPO / "data-generate" / "prompts"
FMT_DIR = REPO / "data-generate" / "data" / "format"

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

GEN_MODELS = {
    "qwen": "Qwen/Qwen3.5-4B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
}
SHORT = list(GEN_MODELS)


def candidates_of(entry: dict, model: str) -> list[dict]:
    """该生成器对这道题的候选，按原始尝试顺序：negative（历次失败）在前，positive 收尾。"""
    negs = [c for c in (entry.get("negative") or []) if c.get("model") == model]
    poss = [c for c in (entry.get("positive") or []) if c.get("model") == model]
    return negs + poss


def main() -> int:
    ap = argparse.ArgumentParser(description="用学生模型重放可执行性验证")
    ap.add_argument("--student", required=True, help="学生模型（HF 名或绝对路径）")
    ap.add_argument("--model-base-path", default=None)
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--rows-root", required=True,
                    help="提供样本顺序与 gold 的 v3 结果目录（保证题目与表中一致）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--fewshot-num", type=int, default=3)
    ap.add_argument("--answer-format", choices=["instruct", "none"], default="instruct",
                    help="instruct：提示词加上评测侧的逐数据集作答要求（默认）；"
                         "none：与 pipeline 原样一致")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 道题（冒烟测试）")
    ap.add_argument("--prompt-format-model", default=None,
                    help="用这个模型（tokenizer）的 chat template 渲染验证提示词，再原样喂给"
                         "被验证的模型。用于'只换提示词格式、不换模型'的对照，例如 "
                         "Qwen/Qwen3-1.7B。不填则用学生自己的 chat template。")
    ap.add_argument("--generators", nargs="+", default=SHORT, choices=SHORT,
                    help="只验证这些生成器的候选（默认全部）。用于'自己验证自己生成的图'变体。")
    ap.add_argument("--skip-existing", action="store_true",
                    help="out/<DS>.json 已存在且题目数、验证器一致时跳过该数据集")
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0,
                    help="把多少 GiB 权重放到 CPU（显存不够时用，速度会变慢）")
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="vLLM 张量并行度（多卡分摊权重，双卡各 11-12GB 时可跑 9B）")
    ap.add_argument("--no-thinking", action="store_true",
                    help="apply_chat_template 时传 enable_thinking=False（Qwen3 系列小模型必须，"
                         "否则回复被  thinking 占满、抽不出答案）")
    args = ap.parse_args()
    GEN = [g for g in SHORT if g in args.generators]
    if not GEN:
        sys.exit("--generators 不能为空")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rows_root = Path(args.rows_root)

    model_path = (str(Path(args.model_base_path) / args.student)
                  if args.model_base_path else args.student)
    val_template = load_prompt(str(PROMPTS_DIR), "pos_generate", "dag_validation.md")
    val_fewshot_template = load_prompt(str(PROMPTS_DIR), "pos_generate", "validation_fewshot.md")

    print(f"[cfg] student={model_path}", flush=True)
    print(f"[cfg] no_thinking={args.no_thinking} prompt_format={args.prompt_format_model}",
          flush=True)
    print(f"[cfg] datasets={args.datasets} T={args.temperature} max_tokens={args.max_tokens} "
          f"batch={args.batch_size} fewshot={args.fewshot_num}", flush=True)

    client = VLLMClient(
        model_path=model_path,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        chat_template_kwargs=({"enable_thinking": False} if args.no_thinking else None),
        tensor_parallel_size=args.tensor_parallel_size,
        cpu_offload_gb=args.cpu_offload_gb,
    )
    client._lazy_init()  # 需要 tokenizer 做长度预算

    for ds in args.datasets:
        t0 = time.time()
        src_rows = json.loads((rows_root / f"{ds}.json").read_text(encoding="utf-8"))["rows"]
        prev = out_root / f"{ds}.json"
        if args.skip_existing and prev.exists():
            try:
                old = json.loads(prev.read_text(encoding="utf-8"))
            except Exception:
                old = {}
            if (old.get("n") == len(src_rows)
                    and str(old.get("verifier")) == model_path
                    and set(old.get("stats", {}).get("fallback") or {}) == set(GEN)):
                print(f"[{ds}] 已存在同名产物，跳过", flush=True)
                continue
        if args.limit:
            src_rows = src_rows[:args.limit]
        fmt = {e["question"]: e for e in
               json.loads((FMT_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        fewshot = load_fewshot(str(PROMPTS_DIR), "pos_generate", f"{ds}.json")[:args.fewshot_num]

        # 1) 摊平所有候选，送验证
        jobs = []  # (row_idx, short, cand_idx, dag, valid)
        rows_meta = []
        for i, r in enumerate(src_rows):
            entry = fmt.get(r["question"], {})
            per = {}
            for short in GEN:
                cands = candidates_of(entry, GEN_MODELS[short])
                per[short] = []
                for ci, c in enumerate(cands):
                    dag = c.get("dag") or ""
                    ok = is_valid_dag(dag)
                    per[short].append({"dag": dag, "valid": ok, "pass": False})
                    if ok:
                        jobs.append((i, short, ci, dag))
            rows_meta.append(per)

        print(f"\n=== {ds}: {len(src_rows)} 题，待验证候选 {len(jobs)} 个 ===", flush=True)

        # 2) 批量验证（先按 token 预算裁 fewshot；仍超长则丢弃，与 _adjust_prompt_length 同策略）
        t1 = time.time()
        instr = (f"# Instruct\n{DATASET_INSTRUCT[ds]}\n\n"
                 if args.answer_format == "instruct" else "")
        tokenizer = client._llm.get_tokenizer()

        def build_prompt(i: int, dag: str, n_fs: int) -> str:
            return instr + format_prompt_with_fewshot(
                val_template, val_fewshot_template, fewshot[:n_fs],
                num_examples=n_fs,
                question=src_rows[i]["question"], dag=dag)

        budget = args.max_model_len - args.max_tokens - 64
        kept, discarded = [], 0
        for (i, short, ci, dag) in jobs:
            n_fs = len(fewshot)
            prompt = build_prompt(i, dag, n_fs)
            n_tok = len(tokenizer.encode(prompt))
            while n_tok > budget and n_fs > 0:
                n_fs -= 1
                prompt = build_prompt(i, dag, n_fs)
                n_tok = len(tokenizer.encode(prompt))
            if n_tok > budget:
                discarded += 1
                continue
            kept.append(((i, short, ci, dag), prompt))
        if discarded:
            print(f"  [{ds}] 超长被丢弃的候选：{discarded} 个", flush=True)

        # 提示词格式：默认用学生自己的 chat template；指定 --prompt-format-model 时
        # 改用那个模型的模板渲染，再把渲染好的字符串原样喂给学生（不再套学生模板）。
        fmt_tok = None
        if args.prompt_format_model:
            from transformers import AutoTokenizer
            fmt_path = (str(Path(args.model_base_path) / args.prompt_format_model)
                        if args.model_base_path else args.prompt_format_model)
            fmt_tok = AutoTokenizer.from_pretrained(fmt_path, trust_remote_code=True)

            def render(p: str) -> str:
                return fmt_tok.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)

        for start in range(0, len(kept), args.batch_size):
            batch = kept[start:start + args.batch_size]
            prompts = [p for _, p in batch]
            if fmt_tok is not None:
                outs = client.generate_batch([render(p) for p in prompts])
            else:
                outs = client.generate_batch_with_chat(prompts)
            for ((i, short, ci, dag), _p), resp in zip(batch, outs):
                clean = re.sub(r"\*+", "", resp or "")  # 去 ** 强调，与评测侧一致
                ans = extract_answer_from_reasoning(clean)
                ok = check_answer_match(ans, src_rows[i]["gold_answer"])
                rows_meta[i][short][ci]["pass"] = bool(ok)
                rows_meta[i][short][ci]["answer"] = ans
                rows_meta[i][short][ci]["tail"] = (resp or "")[-200:]
            done = min(start + args.batch_size, len(kept))
            rate = done / max(time.time() - t1, 1e-6)
            print(f"  [{ds}] 验证 {done}/{len(kept)}  ({rate:.2f} 条/秒)", flush=True)

        # 3) 每题每生成器取"第一个通过"的候选，否则回落最后一个
        out_rows, stats = [], {"n": len(src_rows), "candidates": len(jobs),
                               "discarded": discarded,
                               "invalid": 0, "passed": 0, "fallback": {s: 0 for s in GEN},
                               "no_candidate": {s: 0 for s in GEN},
                               "parse_fail": 0, "cands_per_q": {s: 0.0 for s in GEN}}
        for i, r in enumerate(src_rows):
            graphs, failed, detail = {}, {}, {}
            for short in GEN:
                cands = rows_meta[i][short]
                stats["cands_per_q"][short] += len(cands) / max(len(src_rows), 1)
                stats["invalid"] += sum(1 for c in cands if not c["valid"])
                stats["parse_fail"] += sum(1 for c in cands
                                          if c["valid"] and c.get("answer") in (None, ""))
                picked = next((c for c in cands if c["pass"]), None)
                if picked is None:
                    failed[short] = True
                    graphs[f"dag_{short}"] = (cands[-1]["dag"] if cands else "")
                    if not cands:
                        stats["no_candidate"][short] += 1
                    else:
                        stats["fallback"][short] += 1
                else:
                    failed[short] = False
                    graphs[f"dag_{short}"] = picked["dag"]
                    stats["passed"] += 1
                detail[short] = {
                    "passed": picked is not None,
                    "n_cands": len(cands),
                    "n_passed": sum(1 for c in cands if c["pass"]),
                    "n_invalid": sum(1 for c in cands if not c["valid"]),
                }
            passing = {s: [c["dag"] for c in rows_meta[i][s] if c["pass"]] for s in GEN}
            out_rows.append({
                "question": r["question"],
                "gold_answer": r["gold_answer"],
                "graphs": graphs,
                "verify_failed": {s: failed[s] for s in GEN},
                "passing": passing,
                "detail": detail,
            })

        n = len(src_rows)
        stats["fallback_rate"] = {s: round((stats["fallback"][s] + stats["no_candidate"][s]) / n * 100, 2)
                                  for s in GEN}
        stats["cands_per_q"] = {s: round(v, 2) for s, v in stats["cands_per_q"].items()}
        payload = {"dataset": ds, "student": args.student, "n": n,
                   "verifier": model_path, "temperature": args.temperature,
                   "max_tokens": args.max_tokens, "fewshot_num": len(fewshot),
                   "rows": out_rows, "stats": stats}
        (out_root / f"{ds}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
        print(f"  [{ds}] 失败率 " + "  ".join(f"{s}={stats['fallback_rate'][s]:.1f}%" for s in GEN)
              + f"  用时 {time.time() - t0:.0f}s", flush=True)

    print(f"\n结果目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
