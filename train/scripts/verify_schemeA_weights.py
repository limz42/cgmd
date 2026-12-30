"""方案A dry-run：校验结构 token 加权 mask 的 token 对齐正确性。

不加载模型，只加载 tokenizer。对若干 MATH 样本构造 dag/combined 任务，
打印 target 区每个 token 的权重，肉眼核对：
  - [Causes]... [Effect]... 子句 token → high (2.0)
  - # DAG / # Reasoning / Step N: / Final Answer: → mid (1.5)
  - 其余目标 token → 1.0；prompt 区 → 0.0

用法（在 repo 根）:
  .venv-train/bin/python train/scripts/verify_schemeA_weights.py \
      --model_name /workspace/models/google/gemma-7b-it \
      --n_samples 50 --print_samples 3
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train"))
os.chdir(REPO / "train")  # 配置内 prompt 路径相对 train/ 解析

from transformers import AutoTokenizer  # noqa: E402

from src.data_utils import (  # noqa: E402
    _build_label_weights,
    _find_structure_spans,
    resolve_tasks,
    format_task_sample,
    load_prompt_template,
)
from src.config import load_yaml_config  # noqa: E402


def build_one(sample, task, tokenizer, sw_config, max_length=2048):
    fmt = format_task_sample(sample, task)
    conversations = fmt["conversations"]
    full_text = tokenizer.apply_chat_template(conversations, tokenize=False, add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template([conversations[0]], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(full_text, truncation=True, max_length=max_length)
    input_ids = enc["input_ids"]
    prompt_length = tokenizer(prompt_text, truncation=True, max_length=max_length)["input_ids"]
    prompt_length = len(prompt_length)
    labels = list(input_ids)
    for i in range(prompt_length - 1):
        labels[i] = -100
    lw = _build_label_weights(
        labels, full_text, conversations[1]["content"], prompt_length,
        tokenizer, sw_config, fmt.get("structure_weight", False),
    )
    return full_text, labels, lw, prompt_length, fmt


def render(labels, lw, tokenizer, prompt_length, max_chars=2000):
    """逐 token 渲染：[权重]token"""
    out = []
    # 只渲染 target 区
    toks = []
    for i, lab in enumerate(labels):
        if lab == -100:
            continue
        w = lw[i]
        toks.append((i, tokenizer.decode([lab]), w))
    # 按权重分组连续片段打印
    lines = []
    cur_w = None
    buf = []
    for i, s, w in toks:
        if w != cur_w:
            if buf:
                lines.append((cur_w, "".join(buf)))
            cur_w = w
            buf = [s]
        else:
            buf.append(s)
    if buf:
        lines.append((cur_w, "".join(buf)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--config", default=str(REPO / "configs/train/base.yaml"))
    ap.add_argument("--data", default=str(REPO / "train/data/input/MATH.json"))
    ap.add_argument("--n_samples", type=int, default=50)
    ap.add_argument("--print_samples", type=int, default=3)
    ap.add_argument("--task", default="combined", choices=["dag", "combined"])
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    config = load_yaml_config(args.config)
    # 强制启用加权以验证对齐
    sw_config = {"enabled": True, "high_weight": 2.0, "mid_weight": 1.5}
    tasks = resolve_tasks(config)
    task = next(t for t in tasks if t["name"] == args.task)

    raw = json.load(open(args.data))
    raw = raw if isinstance(raw, list) else raw.get("data", raw)
    samples = raw[: args.n_samples]

    # 统计：在所有样本上累加各权重档的 token 数
    agg = {2.0: 0, 1.5: 0, 1.0: 0, 0.0: 0}
    high_clause_hits = 0
    mid_hits = 0
    for idx, s in enumerate(samples):
        try:
            full_text, labels, lw, pl, fmt = build_one(s, task, tokenizer, sw_config)
        except Exception as e:
            print(f"[skip {idx}] {e}")
            continue
        for w in lw:
            agg[round(w, 3)] = agg.get(round(w, 3), 0) + 1
        ac = fmt["conversations"][1]["content"]
        high, mid = _find_structure_spans(ac)
        high_clause_hits += len(high)
        mid_hits += len(mid)
        if idx < args.print_samples:
            print("=" * 80)
            print(f"[sample {idx}] task={task['name']}  prompt_len={pl}  total_len={len(labels)}")
            print("--- assistant_content (target) ---")
            print(ac[:600] + ("..." if len(ac) > 600 else ""))
            print("--- weight segments (weight | text) ---")
            for w, txt in render(labels, lw, tokenizer, pl):
                shown = txt.replace("\n", "\\n")
                if len(shown) > 120:
                    shown = shown[:120] + "..."
                print(f"  {w:>4} | {shown}")

    print("=" * 80)
    print(f"扫描 {len(samples)} 样本, task={task['name']}")
    print(f"  识别到 DAG 子句(high) 数: {high_clause_hits}")
    print(f"  识别到 mid 标记 数:     {mid_hits}")
    total = sum(agg.values())
    print(f"  token 权重分布: " + ", ".join(f"{k}→{v} ({100*v/total:.1f}%)" for k, v in sorted(agg.items(), reverse=True)))


if __name__ == "__main__":
    main()
