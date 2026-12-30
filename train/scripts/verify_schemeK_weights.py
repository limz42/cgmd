"""方案K dry-run：校验 missing 因果对加权 mask 的正确性。

不加载模型，只加载 tokenizer。对若干 MATH 样本构造 dag 任务，
1) 校验 _find_structure_spans 切分数 == [Causes] 匹配数
2) mock missing_idx，验证 select_missing 最早优先 + 25% 截断
3) 跑 _build_label_weights(boost_spans=...) 打印 token 权重直方图

用法（在 repo 根）:
  .venv/bin/python train/scripts/verify_schemeK_weights.py \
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
    select_missing,
    resolve_tasks,
    format_task_sample,
)
from src.config import load_yaml_config  # noqa: E402


def build_one(sample, task, tokenizer, sw_config, boost_spans=None, max_length=2048):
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
        boost_spans=boost_spans,
    )
    return full_text, labels, lw, prompt_length, fmt


def render(labels, lw, tokenizer, prompt_length, max_chars=2000):
    """逐 token 渲染：[权重]token"""
    toks = []
    for i, lab in enumerate(labels):
        if lab == -100:
            continue
        w = lw[i]
        toks.append((i, tokenizer.decode([lab]), w))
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
    ap.add_argument("--task", default="dag", choices=["dag", "combined"])
    ap.add_argument("--cap", type=float, default=0.25)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    config = load_yaml_config(args.config)
    sw_config = {"enabled": True, "high_weight": 2.5, "mid_weight": 1.5, "cap": args.cap}
    tasks = resolve_tasks(config)
    task = next(t for t in tasks if t["name"] == args.task)

    raw = json.load(open(args.data))
    raw = raw if isinstance(raw, list) else raw.get("data", raw)
    samples = raw[: args.n_samples]

    # === Part 1: 因果对 span 切分校验 ===
    print("=" * 80)
    print("Part 1: _find_structure_spans 切分校验")
    all_ok = True
    for idx, s in enumerate(samples):
        try:
            fmt = format_task_sample(s, task)
            ac = fmt["conversations"][1]["content"]
            high, mid = _find_structure_spans(ac)
            causes_count = ac.count("[Causes]")
            assert len(high) == causes_count, (
                f"sample {idx}: n_high_spans={len(high)} != [Causes] count={causes_count}"
            )
            if idx < args.print_samples:
                print(f"  sample {idx}: n_high={len(high)}, n_mid={len(mid)}, [Causes]={causes_count} OK")
        except Exception as e:
            print(f"  sample {idx}: FAIL - {e}")
            all_ok = False
    print(f"Part 1 结果: {'ALL PASS' if all_ok else 'SOME FAIL'} ({len(samples)} samples)\n")

    # === Part 2: select_missing 贪心截断校验 ===
    print("=" * 80)
    print("Part 2: select_missing 贪心截断 + 最早优先校验")
    select_ok = True
    for idx in range(min(5, len(samples))):
        s = samples[idx]
        fmt = format_task_sample(s, task)
        ac = fmt["conversations"][1]["content"]
        high, _ = _find_structure_spans(ac)
        if not high:
            print(f"  sample {idx}: skip (no high spans)")
            continue
        # mock missing: 取偶数下标 (0, 2, 4, ...)
        n_pairs = len(high)
        missing_idx = list(range(0, n_pairs, 2))
        kept = select_missing(high, missing_idx, len(ac), cap=args.cap)

        # 计算加权字符占比
        kept_chars = sum(e - s for s, e in kept)
        ratio = kept_chars / len(ac) if len(ac) > 0 else 0

        # 验证最早优先：kept 应该是 sorted(missing_idx) 的前缀
        kept_indices = []
        for mi in sorted(missing_idx):
            if high[mi] in kept:
                kept_indices.append(mi)
            else:
                break  # 一旦缺失就是前缀结束
        prefix_ok = kept_indices == [mi for mi in sorted(missing_idx) if mi in [i for i, _ in enumerate(high) for sp in [high[i]] if sp in kept]]

        # 验证 ≤ cap（允许只有1条 span 且单条 > budget 的边界情况）
        cap_ok = ratio <= args.cap + 1e-6 or len(kept) <= 1

        print(f"  sample {idx}: n_pairs={n_pairs}, missing={missing_idx}, kept={len(kept)}, "
              f"chars={kept_chars}/{len(ac)} ratio={ratio:.3f} cap={args.cap} {'OK' if cap_ok else 'FAIL'}")

        if not cap_ok:
            print(f"    FAIL: ratio {ratio:.3f} > cap {args.cap}")
            select_ok = False
        if not prefix_ok:
            print(f"    FAIL: kept order not earliest-first prefix")
            select_ok = False
    print(f"Part 2 结果: {'ALL PASS' if select_ok else 'SOME FAIL'}\n")

    # === Part 3: _build_label_weights + boost_spans → token 权重直方图 ===
    print("=" * 80)
    print("Part 3: _build_label_weights(boost_spans) token 权重直方图")
    agg = {"high": 0, "normal": 0, "masked": 0}
    print_samples_done = 0
    for idx in range(min(args.n_samples, len(samples))):
        s = samples[idx]
        fmt = format_task_sample(s, task)
        ac = fmt["conversations"][1]["content"]
        high, _ = _find_structure_spans(ac)
        if not high:
            continue
        # mock missing: 取偶数下标
        n_pairs = len(high)
        missing_idx = list(range(0, n_pairs, 2))
        boost_spans = select_missing(high, missing_idx, len(ac), cap=args.cap)

        try:
            full_text, labels, lw, pl, fmt2 = build_one(
                s, task, tokenizer, sw_config, boost_spans=boost_spans,
            )
        except Exception as e:
            print(f"  [skip {idx}] {e}")
            continue

        for w in lw:
            if w == 0.0:
                agg["masked"] += 1
            elif w > 1.5:
                agg["high"] += 1
            else:
                agg["normal"] += 1

        if print_samples_done < args.print_samples:
            print(f"\n  --- sample {idx} (n_pairs={n_pairs}, missing_idx={missing_idx}, "
                  f"boosted_spans={len(boost_spans)}) ---")
            print(f"      prompt_len={pl}, total_len={len(labels)}")
            for w, txt in render(labels, lw, tokenizer, pl):
                shown = txt.replace("\n", "\\n")
                if len(shown) > 120:
                    shown = shown[:120] + "..."
                print(f"      {w:>4} | {shown}")
            print_samples_done += 1

    total = agg["high"] + agg["normal"] + agg["masked"]
    if total > 0:
        print(f"\n  Token 权重汇总 ({args.n_samples} samples):")
        print(f"    high (>1.5): {agg['high']} ({100*agg['high']/total:.1f}%)")
        print(f"    normal (1.0): {agg['normal']} ({100*agg['normal']/total:.1f}%)")
        print(f"    masked (0.0): {agg['masked']} ({100*agg['masked']/total:.1f}%)")
    print("Part 3 完成\n")

    # === 汇总 ===
    print("=" * 80)
    print("方案K 冒烟校验完成")


if __name__ == "__main__":
    main()
