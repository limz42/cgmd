"""J-light 合并：teacher 数据（与 A0 同 500 题）+ 拒绝采样正确链 → MATH_jlight.json。

teacher 部分与 A0 baseline 完全相同（同 500 题），rejection 部分是模型对该 500 题自采样的
正确链（每题 <= max_per_q 条）。合并后喂入现有 SFT 流水线（base.yaml model_sources=fused_*）。
"""
import json, argparse, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="train/data/input/MATH.json")
    ap.add_argument("--rejection", required=True)
    ap.add_argument("--output", default="train/data/input/MATH_jlight.json")
    ap.add_argument("--n_teacher", type=int, default=500, help="teacher 部分取前 N 题（与 A0 一致）")
    args = ap.parse_args()

    teacher = json.load(open(args.teacher))
    teacher = teacher if isinstance(teacher, list) else teacher.get("data", teacher)
    teacher = teacher[: args.n_teacher]
    # 标记来源
    for s in teacher: s["_source"] = "teacher"

    rej = json.load(open(args.rejection))
    for s in rej: s["_source"] = "rejection"

    merged = teacher + rej
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(merged, open(args.output, "w"), ensure_ascii=False)

    print("="*60)
    print(f"J-light 合并完成 -> {args.output}")
    print(f"  teacher ({args.n_teacher} 题): {len(teacher)}")
    print(f"  rejection 正确链: {len(rej)}")
    print(f"  合计训练样本: {len(merged)}")
    # rejection 覆盖的不同题数
    rej_qs = set(s["question"] for s in rej)
    print(f"  rejection 覆盖题数: {len(rej_qs)} / {args.n_teacher}")
    print("="*60)

if __name__ == "__main__":
    main()
