#!/usr/bin/env python3
"""重跑 dag_gen 条件：改用与教师候选（DAG-llama 等）完全相同的生成设置，但**不做验证**。

与旧版 dag_gen 的差别：
  旧：一句通用短提示、无 few-shot、只给题目、greedy、抽不到子句就把原文塞进去；
  新：data-generate/prompts/pos_generate/dag_generation.md + 该数据集 3-shot
      （generation_fewshot.md + fewshot/<DS>.json），输入 题目 + 教师前向推理，
      temperature=0.3 / top_p=0.9（论文 Implementation Details），抽不到子句就注入
      "(no causal graph)"（不再塞原文）。

只重算 dag_gen 这一列：生成图 → 注入 → 答题 → 判分，然后就地更新
workspace/dag_val_table/<run>/<model>/<DS>.json（原文件备份到 _prev/）。

用法：
  CUDA_VISIBLE_DEVICES=0 python scripts/regen_dag_gen.py \
      --model-name google/gemma-7b-it --out-dir workspace/dag_val_table/v3-n1000/gemma-7b-it
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402
from src.evaluators import get_evaluator  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dagval", EVAL_ROOT / "context_test" / "src" / "dag_val_table.py")
dagval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dagval)

PROMPT_DIR = REPO_ROOT / "data-generate" / "prompts" / "pos_generate"
CTX_DIR = EVAL_ROOT / "context_test" / "data"
FEWSHOT_NUM = 3
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def strict_clauses(text: str) -> str:
    """解析成"[Causes]: ...  [Effect]: ..."单行子句。

    模型常把因果对写成多行项目符号（[Causes]: 换行 - xxx 换行 [Effect]: 换行 - yyy），
    所以按块解析、再把块内换行压平；解析不出一条就返回空串（不退化注入原文）。
    """
    import re
    raw = (text or "").replace("**", "").strip()
    if not raw:
        return ""

    def clean(seg: str) -> str:
        seg = re.split(r"\[[A-Za-z][A-Za-z ]*\]", seg)[0]      # 截掉 [Relationship] 之类的尾注
        seg = re.sub(r"^\s*[-*•]\s*", "", seg, flags=re.M)      # 去项目符号
        seg = re.sub(r"\s*\n\s*", " ", seg)                    # 压平换行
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
    if out:
        return "\n".join(out)[:4000]

    # 兜底：整行里同时出现两个标记
    lines = [ln.strip() for ln in raw.splitlines() if "[Causes]" in ln and "[Effect]" in ln]
    return "\n".join(lines)[:4000]


def build_prompts(dataset: str, samples: list[dict]) -> list[str]:
    gen_tpl = (PROMPT_DIR / "dag_generation.md").read_text(encoding="utf-8")
    fs_tpl = (PROMPT_DIR / "generation_fewshot.md").read_text(encoding="utf-8")
    fewshot = []
    for name in (f"{dataset}.json", "default.json"):
        p = PROMPT_DIR / "fewshot" / name
        if p.exists():
            fewshot = json.loads(p.read_text(encoding="utf-8"))[:FEWSHOT_NUM]
            break
    block = "\n".join(fs_tpl.format(index=i + 1, **ex) for i, ex in enumerate(fewshot))
    return [
        gen_tpl.replace("{examples}", block)
                .replace("{question}", s.get("question", ""))
                .replace("{forward_reasoning}", s.get("forward_reasoning", ""))
        for s in samples
    ]


def batch(client, prompts, bs, tag, max_tokens_note="") -> list[str]:
    out = []
    t0 = time.time()
    for i in range(0, len(prompts), bs):
        out.extend(client.generate_batch_with_chat(prompts[i:i + bs]))
        done = min(i + bs, len(prompts))
        print(f"  [{tag}] {done}/{len(prompts)} ({(done / max(time.time() - t0, 1e-6)):.2f}/s) "
              f"{max_tokens_note}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--out-dir", required=True, help="已有 <DS>.json 的目录（就地更新 dag_gen）")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=2048, help="答题阶段")
    ap.add_argument("--graph-max-tokens", type=int, default=768, help="生成图阶段")
    ap.add_argument("--graphs-dir", default=None,
                    help="若给定，则直接读 <dir>/<DS>.json 的 {question: 图}，跳过生成阶段")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    prev_dir = out_dir / "_prev"
    prev_dir.mkdir(exist_ok=True)
    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)

    # 只加载一次引擎，靠切换采样参数区分两个阶段（生成图 / 答题）
    client = VLLMClient(model_path=model_path, temperature=0.3, top_p=0.9,
                        max_tokens=args.graph_max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True)

    def set_graph_sampling():
        client.temperature, client.top_p = 0.3, 0.9
        client.max_tokens = args.graph_max_tokens

    def set_answer_sampling():
        client.temperature, client.top_p = 0.0, 1.0
        client.max_tokens = args.max_tokens

    print(f"[cfg] 生成图: {model_path} T=0.3 top_p=0.9 max_tokens={args.graph_max_tokens}", flush=True)

    stats = {}
    for ds in args.datasets:
        t0 = time.time()
        path = out_dir / f"{ds}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["rows"]

        ctx = {s["question"]: s.get("forward_reasoning", "")
               for s in json.loads((CTX_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        samples = [{"question": r["question"],
                    "forward_reasoning": ctx.get(r["question"], "")} for r in rows]

        if args.graphs_dir:
            shared = json.loads((Path(args.graphs_dir) / f"{ds}.json").read_text(encoding="utf-8"))
            graphs = [shared.get(r["question"], "") for r in rows]
        else:
            gen_prompts = build_prompts(ds, samples)
            set_graph_sampling()
            raw_graphs = batch(client, gen_prompts, args.batch_size, f"{ds}/dag-graph",
                               f"max_tokens={args.graph_max_tokens}")
            graphs = [strict_clauses(g) for g in raw_graphs]
        no_clause = sum(1 for g in graphs if not g)

        # 注入 + 答题（greedy，与其它条件一致）
        instr = dagval.DATASET_INSTRUCT[ds]
        dag_tpl = (f"# Instruct\n{instr}\n{{hint}}\n\n# Question\n{{question}}\n\n"
                   f"# Causal Graph\n{{dag}}\n")
        ans_prompts = [dagval.render(dag_tpl, r["question"], g or "(no causal graph)")
                       for r, g in zip(rows, graphs)]

        set_answer_sampling()
        responses = batch(client, ans_prompts, args.batch_size, f"{ds}/dag-answer")

        ev = get_evaluator(f"{ds}_test.json", client,
                           template_path=str(dagval.TEMPLATE_DIR / "zero_shot.md"))
        res = dagval.score_all(ev, rows, responses)
        res["elapsed_s"] = round(time.time() - t0, 1)

        if not (prev_dir / f"{ds}.json").exists():
            shutil.copy2(path, prev_dir / f"{ds}.json")
        data["generated_dags"] = graphs
        data["samples"]["dag_gen"] = res["samples"]
        data["conditions"]["dag_gen"] = {k: v for k, v in res.items() if k != "samples"}
        data["dag_gen_recipe"] = {
            "generator": ("meta-llama/Llama-3.1-8B-Instruct" if args.graphs_dir
                          else "the student model itself"),
            "prompt": "data-generate/prompts/pos_generate/dag_generation.md + 3-shot",
            "input": "question + teacher forward_reasoning",
            "temperature": 0.3, "top_p": 0.9,
            "verified": False, "attempts": 1,
            "empty_graph_fallback": "(no causal graph)",
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        stats[ds] = {"n": len(rows), "no_clause": no_clause,
                     "acc": res["accuracy"], "correct": res["correct"]}
        print(f"[{ds}] acc={res['accuracy'] * 100:.2f}% ({res['correct']}/{len(rows)}) "
              f"无子句={no_clause}/{len(rows)} 用时={res['elapsed_s']}s", flush=True)

    (out_dir / "_dag_gen_regen.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
