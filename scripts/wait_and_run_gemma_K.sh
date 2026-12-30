#!/bin/bash
# 方案K gemma 专用：耐心轮询 ≥26GB 大窗口，多次重试训练（捕捉 off-peak），成功后 eval。
# mistral K 已完成（负面），本脚本只补 gemma K。
set -u
cd .
REPO=$(pwd)
VT=$REPO/.venv-train/bin/python
VI=$REPO/.venv-infer/bin/python
VB=$REPO/.venv/bin/python
MB=/workspace/models
BC=configs/train/base.yaml; RG=configs/train/registry.yaml; ECABS=$REPO/configs/eval/config.yaml
OUT=workspace/schemeK; mkdir -p $OUT
LOG=$OUT/gemma_K_patient.log
HF=google/gemma-7b-it; MODEL=gemma-7b-it
A0=train/adapters/schemeA/gemma-7b-it/A0/final
MIS=$OUT/missing_pairs_gemma.json
ADP=train/adapters/schemeK/gemma
KFINAL=$ADP/final
echo "===== [$(date)] gemma K 耐心重试（poll ≥26GB）=====" | tee -a $LOG

if [ -d "$KFINAL" ]; then echo "gemma K adapter 已存在，跳过训练" | tee -a $LOG; else
MAX_TRIES=8
for try in $(seq 1 $MAX_TRIES); do
  echo "[$(date)] 第 $try/$MAX_TRIES 次尝试：轮询 ≥26GB..." | tee -a $LOG
  GPU=""
  while true; do
    for g in 1 0; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null || echo 0)
      if [ "$free" -ge 26000 ]; then GPU=$g; break; fi
    done
    [ -n "$GPU" ] && break
    sleep 150
  done
  echo "[$(date)] 选定 GPU$GPU (free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU) MiB)，开始训练" | tee -a $LOG
  ( cd train && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $VT train.py --base_config ../$BC --registry ../$RG --model $MODEL --dataset MATH \
        --missing_pairs ../$MIS --high_weight 2.5 --cap 0.25 --init_adapter ../$A0 \
        --num_epochs 1 --learning_rate 2.5e-05 --no_gpu_fallback --gpu $GPU --output_dir ../$ADP ) >> $LOG 2>&1
  rc=$?
  echo "[$(date)] [train rc=$rc]" | tee -a $LOG
  # 清可能的孤儿（按 PID，避免 pkill 自匹配）
  for p in $(ps -eo pid,args | grep -E "EngineCore|train.py" | grep -v grep | grep -v lijinyu | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
  [ -d "$KFINAL" ] && { echo "[$(date)] gemma 训练成功！" | tee -a $LOG; break; }
  [ $try -lt $MAX_TRIES ] && echo "[$(date)] 失败，等 300s 后下次尝试" | tee -a $LOG && sleep 300
done
fi

if [ ! -d "$KFINAL" ]; then echo "[$(date)] gemma 训练 $MAX_TRIES 次均失败，放弃" | tee -a $LOG; exit 1; fi

# eval（等 ≥19GB）
echo "===== [$tag] gemma K eval（enforce_eager）=====" | tee -a $LOG
GPU=""
while true; do
  for g in 1 0; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null || echo 0)
    if [ "$free" -ge 19000 ]; then GPU=$g; break; fi
  done
  [ -n "$GPU" ] && break
  sleep 150
done
echo "[$(date)] eval 选定 GPU$GPU" | tee -a $LOG
rm -rf eval/results/MATH_test/$HF/eval_lora_template_K/final 2>/dev/null
( cd eval && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
    $VI src/evaluate.py --config $ECABS --model-base-path $MB --model-name $HF \
      --use-lora --lora-path ../$KFINAL --datasets MATH_test.json --template eval_lora_template_K.txt \
      --max-samples 500 --temperature 0.0 --max-tokens 2048 --gpu-memory-utilization 0.40 --max-model-len 4096 --enforce-eager ) >> $LOG 2>&1
echo "[$(date)] [eval rc=$?]" | tee -a $LOG
$VB eval/script/analyze_schemeA_dag.py --results eval/results/MATH_test/$HF/eval_lora_template_K/final/results.json --tag gemma-K >> $LOG 2>&1
echo "===== [$(date)] gemma K 完成 =====" | tee -a $LOG
$VB -c "import json;d=json.load(open('eval/results/MATH_test/$HF/eval_lora_template_K/final/dag_metrics.json'));print(f'gemma K: acc={d.get(\"accuracy\")} acyclic={d.get(\"dag_acyclic_rate\")} edges={d.get(\"dag_avg_edges\")}')" | tee -a $LOG
echo "gemma A0: acc=0.16 acyclic=0.976 edges=7.978 (对比基线)" | tee -a $LOG
