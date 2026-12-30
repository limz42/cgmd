#!/bin/bash
# 方案K Stage-2+eval：从 A0 续训（missing 对加权）→ eval → A0/K 对比表
# 用法: bash scripts/wait_and_run_K_stage2.sh <variant>
#   variant=K  → 用 judge 真 missing 对（missing_pairs_<tag>.json）
#   variant=K4 → 用随机对 ablation（missing_pairs_<tag>_random.json）
# 前置：Step A+B 已产出 missing_pairs_*.json（K4 还需先跑 make_random_missing.py）
set -u
cd .
VARIANT=${1:-K}
cd .
REPO=$(pwd)
VT=$REPO/.venv-train/bin/python
VI=$REPO/.venv-infer/bin/python
VB=$REPO/.venv/bin/python
MB=/workspace/models
REPO=$(pwd)
BC=configs/train/base.yaml; RG=configs/train/registry.yaml; ECABS=$REPO/configs/eval/config.yaml
OUT=workspace/schemeK; mkdir -p $OUT
LOG=$OUT/stage2_${VARIANT}.log
echo "===== [$(date)] 方案K Stage-2+eval (variant=$VARIANT) =====" | tee -a $LOG

# 等 GPU：eval vLLM 7B (enforce_eager+0.40) 需 ≥19GB；训练 QLoRA 需 ≥26GB（内部 retry 等大窗口）
pick_gpu() {
  for g in 1 0; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null || echo 0)
    if [ "$free" -ge 19000 ]; then echo $g; return 0; fi
  done
  return 1
}
echo "[$(date)] 轮询 GPU (≥19GB free)..." | tee -a $LOG
GPU=""
while true; do
  if GPU=$(pick_gpu); then break; fi
  sleep 120
done
echo "[$(date)] 选定 GPU$GPU (free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU) MiB)" | tee -a $LOG

GEMMA_HF=google/gemma-7b-it
MISTRAL_HF=mistralai/Mistral-7B-Instruct-v0.3
GEMMA_A0=train/adapters/schemeA/gemma-7b-it/A0/final
MISTRAL_A0=train/adapters/schemeA/mistral-7b-it/A0/final

results_row() {  # results_row <model_tag> <hf_name> <variant_label> <dag_metrics_path>
  local tag=$1 hf=$2 vlab=$3 mp=$4
  local acc="" acyc="" ae=""
  if [ -f "$mp" ]; then
    read acc acyc ae <<EOF
$($VB -c "import json;d=json.load(open('$mp'));print(d.get('accuracy'),d.get('dag_acyclic_rate'),d.get('dag_avg_edges'))")
EOF
  fi
  printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "$vlab" "${acc:-N/A}" "${acyc:-N/A}" "${ae:-N/A}"
}

for spec in "mistral $MISTRAL_HF $MISTRAL_A0" "gemma $GEMMA_HF $GEMMA_A0"; do
  set -- $spec
  TAG=$1; HF=$2; A0=$3; MODEL=${TAG}-7b-it
  if [ "$VARIANT" = "K" ]; then
    MIS=$OUT/missing_pairs_$TAG.json; ADP=train/adapters/schemeK/$TAG; TMPL=eval_lora_template_K.txt; VLAB=K
  else
    MIS=$OUT/missing_pairs_${TAG}_random.json; ADP=train/adapters/schemeK4/$TAG; TMPL=eval_lora_template_K4.txt; VLAB=K4
  fi
  if [ ! -f "$MIS" ]; then echo "[skip $TAG] missing_pairs 不存在: $MIS" | tee -a $LOG; continue; fi

  KFINAL=$ADP/final
  # Stage-2 训练（resume：final 已存在则跳过）
  if [ -d "$KFINAL" ]; then
    echo "----- [$TAG/$VLAB] Stage-2 训练已存在，跳过：$KFINAL -----" | tee -a $LOG
  else
    echo "----- [$TAG/$VLAB] Stage-2 训练（从 A0 续训，expandable_segments+retry）-----" | tee -a $LOG
    train_once() {
      ( cd train && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          $VT train.py --base_config ../$BC --registry ../$RG --model $MODEL --dataset MATH \
            --missing_pairs ../$MIS --high_weight 2.5 --cap 0.25 --init_adapter ../$A0 \
            --num_epochs 1 --learning_rate 2.5e-05 --no_gpu_fallback --gpu $GPU --output_dir ../$ADP ) >> $LOG 2>&1
    }
    echo "[$(date)] [run] train.py (cwd=train)" | tee -a $LOG
    train_once; trc=$?
    if [ $trc -ne 0 ]; then
      echo "[$(date)] [train rc=$trc 首败，等 180s 大窗口重试]" | tee -a $LOG
      sleep 180; train_once; trc=$?
    fi
    echo "[$(date)] [train rc=$trc]" | tee -a $LOG
    if [ ! -d "$KFINAL" ]; then echo "[FAIL $TAG] 无 adapter: $KFINAL" | tee -a $LOG; continue; fi
  fi

  echo "----- [$TAG/$VLAB] eval (enforce_eager, template=$TMPL) -----" | tee -a $LOG
  echo "[$(date)] [run] evaluate.py (cwd=eval)" | tee -a $LOG
  ( cd eval && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
      $VI src/evaluate.py --config $ECABS --model-base-path $MB --model-name $HF \
        --use-lora --lora-path ../$KFINAL --datasets MATH_test.json --template $TMPL \
        --max-samples 500 --temperature 0.0 --max-tokens 2048 --gpu-memory-utilization 0.40 --max-model-len 4096 --enforce-eager ) >> $LOG 2>&1
  echo "[$(date)] [eval rc=$?]" | tee -a $LOG

  KRES=eval/results/MATH_test/$HF/${TMPL%.txt}/final/dag_metrics.json
  echo "----- [$TAG/$VLAB] 指标 -----" | tee -a $LOG
  ( $VB eval/script/analyze_schemeA_dag.py --results eval/results/MATH_test/$HF/${TMPL%.txt}/final/results.json --tag ${TAG}-${VLAB} ) >> $LOG 2>&1
done

# 对比表 A0 vs $VLAB
echo "" | tee -a $LOG
echo "===== [$(date)] A0 vs $VARIANT 对比表 =====" | tee -a $LOG
printf "model\tvariant\taccuracy\tacyclic\tavg_edges\n" | tee -a $LOG
for spec in "gemma $GEMMA_HF" "mistral $MISTRAL_HF"; do
  set -- $spec; TAG=$1; HF=$2
  TMPL_K=eval_lora_template_K; [ "$VARIANT" = "K4" ] && TMPL_K=eval_lora_template_K4
  results_row $TAG $HF A0 eval/results/MATH_test/$HF/eval_lora_template_A0/final/dag_metrics.json | tee -a $LOG
  results_row $TAG $HF $VARIANT eval/results/MATH_test/$HF/$TMPL_K/final/dag_metrics.json | tee -a $LOG
done
echo "===== [$(date)] Stage-2+eval ($VARIANT) 完成 =====" | tee -a $LOG
