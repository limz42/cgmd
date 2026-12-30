#!/bin/bash
set -u
cd .
REPO=$(pwd); VT=$REPO/.venv-train/bin/python; VI=$REPO/.venv-infer/bin/python; VB=$REPO/.venv/bin/python
MB=/workspace/models; BC=configs/train/base.yaml; RG=configs/train/registry.yaml; ECABS=$REPO/configs/eval/config.yaml
OUT=workspace/schemeK; LOG=$OUT/gemma_K4.log
HF=google/gemma-7b-it; MODEL=gemma-7b-it; A0=train/adapters/schemeA/gemma-7b-it/A0/final
MIS=$OUT/missing_pairs_gemma_random.json; ADP=train/adapters/schemeK4/gemma; KFINAL=$ADP/final
echo "===== [$(date)] gemma K4 (随机对 ablation) =====" | tee -a $LOG
# 训练（等 ≥26GB）
GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge 26000 ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
echo "[$(date)] 训练 GPU$GPU" | tee -a $LOG
( cd train && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $VT train.py --base_config ../$BC --registry ../$RG --model $MODEL --dataset MATH \
      --missing_pairs ../$MIS --high_weight 2.5 --cap 0.25 --init_adapter ../$A0 \
      --num_epochs 1 --learning_rate 2.5e-05 --no_gpu_fallback --gpu $GPU --output_dir ../$ADP ) >> $LOG 2>&1
echo "[$(date)] [train rc=$?]" | tee -a $LOG
[ ! -d "$KFINAL" ] && { echo "训练失败" | tee -a $LOG; exit 1; }
# eval（等 ≥19GB, max_model_len 2048）
GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge 19000 ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
echo "[$(date)] eval GPU$GPU" | tee -a $LOG
rm -rf eval/results/MATH_test/$HF/eval_lora_template_K4/final 2>/dev/null
( cd eval && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
    $VI src/evaluate.py --config $ECABS --model-base-path $MB --model-name $HF \
      --use-lora --lora-path ../$KFINAL --datasets MATH_test.json --template eval_lora_template_K4.txt \
      --max-samples 500 --temperature 0.0 --max-tokens 2048 --gpu-memory-utilization 0.45 --max-model-len 2048 --enforce-eager ) >> $LOG 2>&1
$VB eval/script/analyze_schemeA_dag.py --results eval/results/MATH_test/$HF/eval_lora_template_K4/final/results.json --tag gemma-K4 >> $LOG 2>&1
echo "===== [$(date)] gemma K4 完成 =====" | tee -a $LOG
$VB -c "import json;d=json.load(open('eval/results/MATH_test/$HF/eval_lora_template_K4/final/dag_metrics.json'));print(f'gemma K4: acc={d.get(\"accuracy\")} acyclic={d.get(\"dag_acyclic_rate\")} edges={d.get(\"dag_avg_edges\")}')" 2>&1 | tee -a $LOG
echo "对照: gemma A0=0.160 / gemma K1=0.180" | tee -a $LOG
