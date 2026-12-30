#!/usr/bin/env python3
"""诊断 DAG-gen (x) 高于 DAG-val (x) 的"倒挂"现象。

对每个 (学生, 数据集, 生成器) 拆三块：

  A. 验证在哪些题上真的换了图（pass 子集），换图之后准确率怎么变（配对 McNemar）；
  B. 验证通过的题 vs 未通过的题，学生零样本准确率差多少 —— 检验"验证是不是在挑
     学生本来就会做的题"（难度筛选假设）；
  C. 换掉的那对图的结构差：子句数、节点数、题干数字在图里的覆盖率 —— 检验
     "验证把有内容的图换成了空壳图/更啰嗦的图"（图质量假设）。

用法：
  python scripts/analyze_inversion.py --root workspace/dag_val_table/v4-studentverify \
      --verify-root workspace/dag_val_table/verify_v4 \
      --verify-root-gsm8k workspace/dag_val_table/verify_v5 \
      --datasets SQA ARC GSM8K --json-out /tmp/inv.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GENS = [("llama", "dag_gen", "dag_llama"),
        ("qwen", "dag_gen_qwen", "dag_qwen"),
        ("mistral", "dag_gen_mistral", "dag_mistral")]
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
CLAUSE_RE = re.compile(r"\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)")


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        from math import comb
        k = min(b, c)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def clauses(g: str) -> list[str]:
    return [ln for ln in (g or "").splitlines() if ln.strip()]


def nodes(g: str) -> int:
    s = set()
    for ln in clauses(g):
        m = CLAUSE_RE.match(ln.strip())
        if not m:
            continue
        for x in re.split(r"[,，]", m.group(1)):
            if x.strip():
                s.add(x.strip().lower())
        s.add(m.group(2).strip().lower())
    return len(s)


def nums(s: str) -> set[str]:
    return set(NUM_RE.findall(s or ""))


def numcov(q: str, g: str) -> float:
    qn = nums(q)
    if not qn:
        return float("nan")
    return len(nums(g) & qn) / len(qn)


def pct(k: int, n: int) -> float:
    return 100.0 * k / n if n else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--verify-root", required=True)
    ap.add_argument("--verify-root-gsm8k", default=None)
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    root, vroot = Path(args.root), Path(args.verify_root)
    vroot_gsm = Path(args.verify_root_gsm8k) if args.verify_root_gsm8k else vroot
    out = []
    for model in args.models:
        for ds in args.datasets:
            payload = json.loads((root / model / f"{ds}.json").read_text(encoding="utf-8"))
            rows, samples = payload["rows"], payload["samples"]
            vpath = (vroot_gsm if ds == "GSM8K" else vroot) / model / f"{ds}.json"
            vrows = json.loads(vpath.read_text(encoding="utf-8"))["rows"]
            for i, (a, b) in enumerate(zip(vrows, rows)):
                assert a["question"].startswith(b["question"][:200]), (model, ds, i)

            for gen, cgen, cval in GENS:
                passed = [i for i, r in enumerate(vrows) if (r.get("detail") or {}).get(gen, {}).get("passed")]
                pset = set(passed)
                fallback = [i for i in range(len(rows)) if i not in pset]
                # 验证换图的题（pass 且注入图确实不同）
                changed = [i for i in passed
                           if (rows[i]["graphs"].get(cgen) or "").strip()
                           != (rows[i]["graphs"].get(cval) or "").strip()]

                def acc(cond: str, idx: list[int]) -> float:
                    return pct(sum(bool(samples[cond][i]["is_correct"]) for i in idx), len(idx))

                # 三段拆解：验证通过且换图 / 验证失败且换图 / 图逐字相同
                def seg(idx: list[int]) -> dict:
                    return {"n": len(idx),
                            "gen": acc(cgen, idx), "val": acc(cval, idx),
                            "delta": acc(cval, idx) - acc(cgen, idx)}

                pass_changed = changed
                fail_changed = [i for i in fallback
                                if (rows[i]["graphs"].get(cgen) or "").strip()
                                != (rows[i]["graphs"].get(cval) or "").strip()]
                identical = [i for i in range(len(rows))
                             if (rows[i]["graphs"].get(cgen) or "").strip()
                             == (rows[i]["graphs"].get(cval) or "").strip()]

                # 配对：换图题上 gen 对/val 错 与 反向
                b = sum(1 for i in changed if samples[cgen][i]["is_correct"] and not samples[cval][i]["is_correct"])
                c = sum(1 for i in changed if not samples[cgen][i]["is_correct"] and samples[cval][i]["is_correct"])
                # 零样本条件下"验证是否通过"
                zs = [i for i in range(len(rows)) if samples["zero_shot"][i]["is_correct"]]
                zs_bad = [i for i in range(len(rows)) if not samples["zero_shot"][i]["is_correct"]]
                pass_in_zs = sum(1 for i in zs if i in pset)
                pass_in_bad = sum(1 for i in zs_bad if i in pset)

                def gstat(cond: str, idx: list[int]) -> tuple[float, float, float]:
                    if not idx:
                        return (float("nan"),) * 3
                    cl = sum(len(clauses(rows[i]["graphs"].get(cond))) for i in idx) / len(idx)
                    nd = sum(nodes(rows[i]["graphs"].get(cond)) for i in idx) / len(idx)
                    nc = [numcov(rows[i]["question"], rows[i]["graphs"].get(cond)) for i in idx]
                    nc = [x for x in nc if x == x]
                    return cl, nd, (sum(nc) / len(nc) if nc else float("nan"))

                out.append({
                    "model": model, "dataset": ds, "gen": gen,
                    "n": len(rows),
                    "pass_n": len(passed), "changed_n": len(changed),
                    "acc_gen_all": acc(cgen, list(range(len(rows)))),
                    "acc_val_all": acc(cval, list(range(len(rows)))),
                    "acc_gen_fb": acc(cgen, fallback), "acc_val_fb": acc(cval, fallback),
                    "acc_gen_ch": acc(cgen, changed), "acc_val_ch": acc(cval, changed),
                    "seg_pass_changed": seg(pass_changed),
                    "seg_fail_changed": seg(fail_changed),
                    "seg_identical": seg(identical),
                    "b_gen_only": b, "c_val_only": c, "mcnemar_p": mcnemar(b, c),
                    "zs_all": acc("zero_shot", list(range(len(rows)))),
                    "zs_pass_sub": acc("zero_shot", passed),
                    "zs_fb_sub": acc("zero_shot", fallback),
                    "pass_rate_zs_ok": pct(pass_in_zs, len(zs)),
                    "pass_rate_zs_bad": pct(pass_in_bad, len(zs_bad)),
                    "gen_clauses": gstat(cgen, changed)[0], "val_clauses": gstat(cval, changed)[0],
                    "gen_nodes": gstat(cgen, changed)[1], "val_nodes": gstat(cval, changed)[1],
                    "gen_numcov": gstat(cgen, changed)[2], "val_numcov": gstat(cval, changed)[2],
                })

    hdr = ("model", "ds", "gen", "pass", "chg", "gen_all", "val_all", "Δ_all",
           "gen_ch", "val_ch", "Δ_ch", "b", "c", "p", "zs_pass", "zs_fb", "p|zs✓", "p|zs✗",
           "cl(g→v)", "nd(g→v)", "cov(g→v)",
           "pass&chg(n/Δ)", "fail&chg(n/Δ)", "same(n/Δ)")
    print("\t".join(hdr))
    for r in out:
        print("\t".join(str(x) for x in (
            r["model"], r["dataset"], r["gen"],
            f'{r["pass_n"]}', f'{r["changed_n"]}',
            f'{r["acc_gen_all"]:.1f}', f'{r["acc_val_all"]:.1f}', f'{r["acc_val_all"]-r["acc_gen_all"]:+.1f}',
            f'{r["acc_gen_ch"]:.1f}', f'{r["acc_val_ch"]:.1f}', f'{r["acc_val_ch"]-r["acc_gen_ch"]:+.1f}',
            r["b_gen_only"], r["c_val_only"], f'{r["mcnemar_p"]:.3f}',
            f'{r["zs_pass_sub"]:.1f}', f'{r["zs_fb_sub"]:.1f}',
            f'{r["pass_rate_zs_ok"]:.1f}', f'{r["pass_rate_zs_bad"]:.1f}',
            f'{r["gen_clauses"]:.2f}→{r["val_clauses"]:.2f}',
            f'{r["gen_nodes"]:.2f}→{r["val_nodes"]:.2f}',
            f'{r["gen_numcov"]:.2f}→{r["val_numcov"]:.2f}',
            *(("—" if not r[k]["n"] else f'{r[k]["n"]} / {r[k]["delta"]:+.1f}') for k in
              ("seg_pass_changed", "seg_fail_changed", "seg_identical")),
        )))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[json] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
