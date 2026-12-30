#!/usr/bin/env python3
"""K4 ablation：把 judge 选的 missing 因果对换成【等数量随机对】。

价值试金石：K1(真 missing) vs K4(随机 missing)。
- K1 > K4 → judge 信号有独立价值（加权"模型实际漏的"比"随机"更有效）
- K1 ≈ K4 → 收益只是稀疏加权本身（K 归并方案 P2，judge 无附加值）

输入 missing_pairs_<model>.json = {question: [missing_idx...]}，
对每题读 gold DAG 数总对数 N，从 range(N) 随机抽 k=len(missing_idx) 个（固定 seed 可复现）。
若 k>=N（全 missing）则保持原样（无随机空间）。
"""
import argparse, json, random, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_DAG_CLAUSE_RE = re.compile(r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)')

def gold_pairs(dag_text):
    return list(_DAG_CLAUSE_RE.finditer(dag_text or ""))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing_pairs", required=True, help="judge 产出的 missing_pairs_<model>.json")
    ap.add_argument("--gold", default="train/data/input/MATH.json")
    ap.add_argument("--output", required=True, help="missing_pairs_<model>_random.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    data = json.load(open(args.gold))
    data = data if isinstance(data, list) else data.get("data", data)
    # question -> gold 总对数 N
    q2n = {}
    for s in data:
        dag = s.get("fused_dag") or s.get("positive", {}).get("dag") or ""
        q2n[s["question"]] = len(gold_pairs(dag))

    mp = json.load(open(args.missing_pairs))
    out = {}
    kept_full = 0; sampled = 0; skipped = 0
    for q, missing in mp.items():
        n = q2n.get(q)
        if n is None:
            skipped += 1; continue
        k = len(missing)
        if k >= n or n <= 1:
            # 全 missing 或无随机空间，保持原样
            out[q] = list(missing); kept_full += 1; continue
        rnd = sorted(random.sample(range(n), k))
        out[q] = rnd; sampled += 1
    json.dump(out, open(args.output, "w"), ensure_ascii=False, indent=2)
    print(f"K4 随机对生成: {args.output}", flush=True)
    print(f"  总题数={len(mp)} 随机替换={sampled} 保持(全missing/单对)={kept_full} 跳过(gold缺失)={skipped}", flush=True)
    print(f"  seed={args.seed}（K4 复现用同 seed）", flush=True)

if __name__ == "__main__":
    main()
