#!/bin/bash
# 方案K Step A+B：等 GPU 释放 → 两模型 greedy 采样 + Qwen3.5-9B 逐对比对（spot_check）
# 跑完后停下，等人工审 spot_check 校准门（≥18/30）再启动 Stage-2+eval。
set -u
cd .
VI=.venv-infer/bin/python
MB=/workspace/models
JUDGE=$MB/Qwen/Qwen3.5-4B
GOLD=train/data/input/MATH.json
OUT=workspace/schemeK; mkdir -p $OUT
LOG=$OUT/wait_run_stepAB.log

echo "===== [$(date)] 方案K Step A+B 启动器 =====" | tee -a $LOG

# 等 GPU：需 ≥23GB free（judge Qwen3.5-9B 18GB 权重 + KV，gpu_mem 0.45≈21.3GB）
pick_gpu() {
  for g in 1 0; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null || echo 0)
    if [ "$free" -ge 23000 ]; then echo $g; return 0; fi
  done
  return 1
}

echo "[$(date)] 轮询 GPU (需 ≥25GB free)..." | tee -a $LOG
GPU=""
while true; do
  if GPU=$(pick_gpu); then break; fi
  sleep 120
done
echo "[$(date)] 选定 GPU$GPU (free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU) MiB)" | tee -a $LOG
export CUDA_VISIBLE_DEVICES=$GPU
export VLLM_USE_FLASHINFER_SAMPLER=0

run_retry() {  # run_retry <cmd...>：失败等 90s 重试一次（应对显存瞬态争抢）
  echo "[$(date)] [run] $*" | tee -a $LOG
  "$@" >> $LOG 2>&1; local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date)] [rc=$rc 首败，90s 后重试一次] $1" | tee -a $LOG
    sleep 90
    "$@" >> $LOG 2>&1; rc=$?
  fi
  echo "[$(date)] [rc=$rc] $1" | tee -a $LOG
  # 清可能的 vLLM 孤儿
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null
  return $rc
}

GEMMA_BASE=$MB/google/gemma-7b-it
MISTRAL_BASE=$MB/mistralai/Mistral-7B-Instruct-v0.3
GEMMA_ADP=train/adapters/schemeA/gemma-7b-it/A0/final
MISTRAL_ADP=train/adapters/schemeA/mistral-7b-it/A0/final

for spec in "gemma $GEMMA_BASE $GEMMA_ADP" "mistral $MISTRAL_BASE $MISTRAL_ADP"; do
  set -- $spec
  TAG=$1; BASE=$2; ADP=$3
  GEN=$OUT/gen_dag_$TAG.json
  MIS=$OUT/missing_pairs_$TAG.json
  # Step A：跳过已存在（resume）
  if [ -s "$GEN" ]; then
    echo "----- [$TAG] Step A 已存在，跳过：$GEN -----" | tee -a $LOG
  else
    echo "----- [$TAG] Step A: greedy 采样 -----" | tee -a $LOG
    run_retry $VI scripts/jlight_sample.py --base $BASE --adapter $ADP --data $GOLD \
        --n 1 --temp 0 --keep_all --nqs 500 --gpu_mem 0.45 --output $GEN || { echo "[FAIL] $TAG StepA"; continue; }
  fi
  # Step B：跳过已存在
  if [ -s "$MIS" ]; then
    echo "----- [$TAG] Step B 已存在，跳过：$MIS -----" | tee -a $LOG
  else
    echo "----- [$TAG] Step B: Qwen3.5-9B 逐对比对 (spot_check=20, gpu_mem 0.45) -----" | tee -a $LOG
    run_retry $VI scripts/schemeK_judge.py --judge $JUDGE --generated $GEN --gold $GOLD \
        --output $MIS --gpu_mem 0.45 --spot_check 30 || { echo "[FAIL] $TAG StepB"; continue; }
  fi
  echo "----- [$TAG] missing_pairs 统计 -----" | tee -a $LOG
  $VI -c "import json;d=json.load(open('$MIS'));qs=len(d);tot=sum(len(v) for v in d.values());print(f'  questions={qs} avg_missing={tot/qs:.2f} tot_missing={tot}')" | tee -a $LOG
done

echo "===== [$(date)] Step A+B 完成，待人工审 spot_check（$LOG）后启动 Stage-2+eval =====" | tee -a $LOG
