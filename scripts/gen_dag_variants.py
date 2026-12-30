#!/usr/bin/env python3
"""生成「未验证」的 DAG：三个生成器 × 两种输入（q / qc），单次采样、不做可执行性验证。

  q  : 只给问题（dag_generation_q.md + generation_fewshot_q.md）
  qc : 问题 + 教师前向推理（dag_generation.md + generation_fewshot.md，与论文式 (1) 一致）

采样协议与 gen_dag_gen_llama.py / chain_v6 完全一致：T=0.3、top-p=0.9、max_tokens=1024，
每题只采一次。输出 <out>/<DS>.json = {question: 图（已裁成 [Causes]/[Effect] 子句行）}，
以及 <out>/_summary.json。

用法：
  CUDA_VISIBLE_DEVICES=0 python -u scripts/gen_dag_variants.py \
      --mode q --model-name Qwen/Qwen3.5-4B --no-thinking \
      --datasets SQA CSQA ARC MATH GSM8K ANLI Date --out workspace/dag_val_table/gen_q/qwen
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402

PROMPT_DIR = REPO_ROOT / "data-generate" / "prompts" / "pos_generate"
CTX_DIR = EVAL_ROOT / "context_test" / "data"
DEFAULT_ROWS = REPO_ROOT / "workspace" / "dag_val_table" / "v3-n1000" / "gemma-7b-it"
FEWSHOT_NUM = 3
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]

PROMOTS = {
    "q": ("dag_generation_q.md", "generation_fewshot_q.md"),
    "qc": ("dag_generation.md", "generation_fewshot.md"),
}


def parse_graph(text: str) -> str:
    """按块解析成 "[Causes]: ...  [Effect]: ..." 单行子句（容忍多行/加粗）。"""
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
    gen_tpl = (PROMPT_DIR / PROMOTS[mode][0]).read_text(encoding="utf-8")
    fs_tpl = (PROMPT_DIR / PROMOTS[mode][1]).read_text(encoding="utf-8")
    fewshot = []
    for name in (f"{dataset}.json", "default.json"):
        p = PROMPT_DIR / "fewshot" / name
        if p.exists():
            fewshot = json.loads(p.read_text(encoding="utf-8"))[:FEWSHOT_NUM]
            break
    block = "\n".join(fs_tpl.format(index=i + 1, **ex) for i, ex in enumerate(fewshot))
    prompts = []
    for s in samples:
        p = (gen_tpl.replace("{examples}", block)
                    .replace("{question}", s.get("question", "")))
        if mode == "qc":
            p = p.replace("{forward_reasoning}", s.get("forward_reasoning", ""))
        prompts.append(p)
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["q", "qc"], required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--rows-root", default=str(DEFAULT_ROWS))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-thinking", action="store_true",
                    help="apply_chat_template 时传 enable_thinking=False（Qwen3.5 系列必须）")
    ap.add_argument("--skip-existing", action="store_true",
                    help="<out>/<DS>.json 已存在则跳过（断点续跑）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)
    todo = [ds for ds in args.datasets if not (args.skip_existing and (out_dir / f"{ds}.json").exists())]
    if not todo:
        print("[skip] 所有数据集已存在", flush=True)
        return 0

    client = VLLMClient(model_path=model_path, temperature=0.3, top_p=0.9,
                        max_tokens=args.max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True,
                        chat_template_kwargs=({"enable_thinking": False}
                                              if args.no_thinking else None))
    print(f"[cfg] mode={args.mode} {model_path} T=0.3 top_p=0.9 max_tokens={args.max_tokens} "
          f"thinking={'off' if args.no_thinking else 'default'}（单次生成、不验证）", flush=True)

    summary = {}
    sp = out_dir / "_summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
    for ds in todo:
        t0 = time.time()
        rows = json.loads((Path(args.rows_root) / f"{ds}.json")
                          .read_text(encoding="utf-8"))["rows"]
        ctx = {s["question"]: s.get("forward_reasoning", "")
               for s in json.loads((CTX_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        samples = [{"question": r["question"],
                    "forward_reasoning": ctx.get(r["question"], "")} for r in rows]

        prompts = build_prompts(args.mode, ds, samples)
        raws = []
        for i in range(0, len(prompts), args.batch_size):
            raws.extend(client.generate_batch_with_chat(prompts[i:i + args.batch_size]))
            print(f"  [{ds}] {min(i + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)

        graphs = {r["question"]: parse_graph(g) for r, g in zip(rows, raws)}
        empty = sum(1 for g in graphs.values() if not g)
        (out_dir / f"{ds}.json").write_text(
            json.dumps(graphs, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[ds] = {"n": len(graphs), "empty": empty,
                       "sec": round(time.time() - t0, 1), "model": args.model_name,
                       "mode": args.mode}
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{ds}] 解析出图 {len(graphs) - empty}/{len(graphs)}，空 {empty}，"
              f"{summary[ds]['sec']}s", flush=True)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
