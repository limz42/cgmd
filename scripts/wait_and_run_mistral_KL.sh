#!/bin/bash
set -u
cd .
REPO=$(pwd); VT=$REPO/.venv-train/bin/python; VI=$REPO/.venv-infer/bin/python; VB=$REPO/.venv/bin/python
MB=/workspace/models; BC=configs/train/base.yaml; RG=configs/train/registry.yaml; ECABS=$REPO/configs/eval/config.yaml
OUT=workspace/schemeK; LOG=$OUT/mistral_KL.log
HF=mistralai/Mistral-7B-Instruct-v0.3; MODEL=mistral-7b-it
A0=train/adapters/schemeA/mistral-7b-it/A0/final; MIS=$OUT/missing_pairs_mistral.json
ADP=train/adapters/schemeK_KL/mistral; KFINAL=$ADP/final
echo "===== [$(date)] mistral M-KL（KL锚定，路径已修）=====" | tee -a $LOG
GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge 30000 ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
echo "[$(date)] 训练 GPU$GPU (free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU))" | tee -a $LOG
( cd train && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $VT train.py --base_config ../$BC --registry ../$RG --model $MODEL --dataset MATH \
      --missing_pairs ../$MIS --high_weight 2.5 --cap 0.25 --init_adapter ../$A0 \
      --kl_anchor ../$A0 --kl_weight 0.03 \
      --num_epochs 1 --learning_rate 2.5e-05 --no_gpu_fallback --gpu $GPU --output_dir ../$ADP ) >> $LOG 2>&1
echo "[$(date)] [train rc=$?]" | tee -a $LOG
[ ! -d "$KFINAL" ] && { echo "KL 训练失败"; tail -20 $LOG; exit 1; }
GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge 19000 ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
echo "[$(date)] eval GPU$GPU" | tee -a $LOG
rm -rf eval/results/MATH_test/$HF/eval_lora_template_KKL/final 2>/dev/null
( cd eval && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
    $VI src/evaluate.py --config $ECABS --model-base-path $MB --model-name $HF \
      --use-lora --lora-path ../$KFINAL --datasets MATH_test.json --template eval_lora_template_KKL.txt \
      --max-samples 500 --temperature 0.0 --max-tokens 2048 --gpu-memory-utilization 0.45 --max-model-len 2048 --enforce-eager ) >> $LOG 2>&1
$VB eval/script/analyze_schemeA_dag.py --results eval/results/MATH_test/$HF/eval_lora_template_KKL/final/results.json --tag mistral-KL >> $LOG 2>&1
$VB -c "import json;d=json.load(open('eval/results/MATH_test/$HF/eval_lora_template_KKL/final/dag_metrics.json'));print(f'mistral KL: acc={d.get(\"accuracy\")} acyclic={d.get(\"dag_acyclic_rate\")} edges={d.get(\"dag_avg_edges\")} parse={d.get(\"dag_parse_rate\")}')" 2>&1 | tee -a $LOG
echo "对照: A0=0.142 / K原=0.066 / M-1b=0.158" | tee -a $LOG
