#!/usr/bin/env bash
# 仅训练 self_teacher 任务，验证模型是否能产出预期格式
set -ex

cd .

WORKSPACE="workspace/self_distill/MATH_selfdistill_small_only_st"
ADAPTER_DIR="train/adapters/gemma-7b-it/MATH_selfdistill_small/multi_task"
MODEL_PATH="/workspace/models/google/gemma-7b-it"
A_DATA="$WORKSPACE/A.json"
B_DATA="$WORKSPACE/B.json"

mkdir -p "$WORKSPACE"

# --- 1. 备份配置 ---
cp configs/train/base.yaml "$WORKSPACE/base.yaml.bak"
cp train/config/models/gemma-7b-it.yaml "$WORKSPACE/gemma-7b-it.yaml.bak"

# --- 2. 准备数据（复用已有 split）---
cp workspace/self_distill/MATH_selfdistill_small/A.json "$A_DATA"
# 只取16条B样本做生成测试
.venv/bin/python -c "import json; B=json.loads(open('workspace/self_distill/MATH_selfdistill_small/B.json').read()); json.dump(B[:16], open('$B_DATA','w'), ensure_ascii=False, indent=2)"

# 归档旧 adapter
if [ -d "$ADAPTER_DIR" ]; then
    mv "$ADAPTER_DIR" "${ADAPTER_DIR}_archived_$(date +%H%M%S)"
fi

# --- 3. 修改配置：只启用 self_teacher ---
python - <<'PY'
import yaml
# base.yaml: 禁用 dag/reasoning/combined, self_teacher weight=1.0
with open('configs/train/base.yaml') as f:
    cfg = yaml.safe_load(f)
for t in cfg['tasks']:
    if t['name'] == 'self_teacher':
        t['enabled'] = True
        t['weight'] = 1.0
    else:
        t['enabled'] = False
cfg['task_weights'] = [1.0]
with open('configs/train/base.yaml', 'w') as f:
    yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

# gemma-7b-it.yaml
with open('train/config/models/gemma-7b-it.yaml') as f:
    mcfg = yaml.safe_load(f)
mcfg['task_weights'] = [1.0]
with open('train/config/models/gemma-7b-it.yaml', 'w') as f:
    yaml.dump(mcfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
print("config modified: only self_teacher enabled, weight=1.0")
PY

# --- 4. 训练 ---
echo "========================================="
echo "Training: self_teacher only (500 samples)"
echo "========================================="
.venv/bin/python run.py --dataset MATH_selfdistill_small --stages train --train-input "$A_DATA" --no_gpu_fallback 2>&1 | tee "$WORKSPACE/train.log"

# --- 5. 生成 16 条 B 样本 ---
echo "========================================="
echo "Generating: 16 B samples"
echo "========================================="
VLLM_USE_FLASHINFER_SAMPLER=0 .venv-infer/bin/python scripts/self_distill.py \
    --input "$B_DATA" \
    --output "$WORKSPACE/generated_B16.json" \
    --model-path "$MODEL_PATH" \
    --lora-path "$ADAPTER_DIR/final" \
    --temperature 0.0 \
    --max-tokens 1024 \
    --max-model-len 4096 \
    --batch-size 16 \
    --gpu-memory-utilization 0.5 2>&1 | tee "$WORKSPACE/gen.log"

# --- 6. 分析结果 ---
echo "========================================="
echo "Analysis"
echo "========================================="
.venv/bin/python - <<'PY'
import json, re
from pathlib import Path

ws = Path("workspace/self_distill/MATH_selfdistill_small_only_st")
gen = json.loads((ws/"generated_B16.json").read_text(encoding="utf-8"))
rej_path = ws/"generated_B16.rejected.json"
rej = json.loads(rej_path.read_text(encoding="utf-8")) if rej_path.exists() else []

n_accepted = len(gen)
n_rejected = len(rej)
total = n_accepted + n_rejected

print(f"total: {total}")
print(f"accepted: {n_accepted}/{total}")
print(f"rejected: {n_rejected}/{total}")

# 检查所有样本（包括 rejected 的 raw output）的格式
all_raws = []
for s in gen:
    meta = s.get("self_distill_meta", {})
    all_raws.append((s.get("gold_answer"), meta.get("generated_raw",""), "accepted"))
for r in rej:
    all_raws.append((r.get("gold_answer"), r.get("generated_raw",""), r.get("fail_reason","")))

n_has_dag = 0
n_has_reasoning = 0
n_has_final_answer = 0
n_has_causes = 0

for gold, raw, status in all_raws:
    if "# DAG" in raw: n_has_dag += 1
    if "# Reasoning" in raw: n_has_reasoning += 1
    if re.search(r"[Ff]inal [Aa]nswer\s*:", raw): n_has_final_answer += 1
    if "[Causes]" in raw: n_has_causes += 1

total = len(all_raws)
print(f"\n格式统计 (全部 {total} 条):")
print(f"  有 '# DAG':       {n_has_dag}/{total} ({n_has_dag/total*100:.0f}%)")
print(f"  有 '[Causes]':    {n_has_causes}/{total} ({n_has_causes/total*100:.0f}%)")
print(f"  有 '# Reasoning': {n_has_reasoning}/{total} ({n_has_reasoning/total*100:.0f}%)")
print(f"  有 'Final Answer':{n_has_final_answer}/{total} ({n_has_final_answer/total*100:.0f}%)")

# 输出前3条样本
print(f"\n{'='*60}")
for i, (gold, raw, status) in enumerate(all_raws[:3]):
    print(f"\n--- 样本 {i} (gold={gold}, status={status}) ---")
    print(raw[:500])
    print()
PY

# --- 7. 恢复配置 ---
cp "$WORKSPACE/base.yaml.bak" configs/train/base.yaml
cp "$WORKSPACE/gemma-7b-it.yaml.bak" train/config/models/gemma-7b-it.yaml
echo "config restored"
