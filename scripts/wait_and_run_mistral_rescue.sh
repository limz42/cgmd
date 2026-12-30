#!/bin/bash
# mistral 救援双变体：M-1b（降冲击 hw1.5/lr1e-5）+ M-KL（KL锚定）。各 train+eval，耐心 poll。
set -u
cd .
REPO=$(pwd); VT=$REPO/.venv-train/bin/python; VI=$REPO/.venv-infer/bin/python; VB=$REPO/.venv/bin/python
MB=/workspace/models; BC=configs/train/base.yaml; RG=configs/train/registry.yaml; ECABS=$REPO/configs/eval/config.yaml
OUT=workspace/schemeK; LOG=$OUT/mistral_rescue.log
HF=mistralai/Mistral-7B-Instruct-v0.3; MODEL=mistral-7b-it
A0=train/adapters/schemeA/mistral-7b-it/A0/final; MIS=$OUT/missing_pairs_mistral.json
echo "===== [$(date)] mistral 救援（1b + KL）=====" | tee -a $LOG

run_variant() {  # run_variant <name> <high_weight> <lr> <kl_args> <train_min_mb> <out_adp> <tmpl>
  local NAME=$1 HW=$2 LR=$3 KLARGS=$4 TMIN=$5 ADP=$6 TMPL=$7
  local KFINAL=$ADP/final
  echo "----- [$(date)] [$NAME] hw=$HW lr=$LR kl=[$KLARGS] train_min=${TMIN}MB -----" | tee -a $LOG
  if [ -d "$KFINAL" ]; then echo "[$NAME] adapter 已存在，跳过训练" | tee -a $LOG
  else
    # poll GPU
    local GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge "$TMIN" ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
    echo "[$(date)] [$NAME] 训练 GPU$GPU (free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU))" | tee -a $LOG
    ( cd train && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $VT train.py --base_config ../$BC --registry ../$RG --model $MODEL --dataset MATH \
          --missing_pairs ../$MIS --high_weight $HW --cap 0.25 --init_adapter ../$A0 \
          --num_epochs 1 --learning_rate $LR $KLARGS \
          --no_gpu_fallback --gpu $GPU --output_dir ../$ADP ) >> $LOG 2>&1
    echo "[$(date)] [$NAME] [train rc=$?]" | tee -a $LOG
    for p in $(ps -eo pid,args | grep -E "train\.py" | grep -v grep | grep -v lijinyu | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
    [ ! -d "$KFINAL" ] && { echo "[$NAME] 训练失败，跳过 eval" | tee -a $LOG; return; }
  fi
  # eval（poll ≥19GB, max_model_len 2048, enforce_eager）
  local GPU=""; while true; do for g in 1 0; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null||echo 0); [ "$f" -ge 19000 ] && { GPU=$g; break; }; done; [ -n "$GPU" ] && break; sleep 150; done
  echo "[$(date)] [$NAME] eval GPU$GPU" | tee -a $LOG
  rm -rf eval/results/MATH_test/$HF/eval_lora_template_${TMPL}/final 2>/dev/null
  ( cd eval && CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 \
      $VI src/evaluate.py --config $ECABS --model-base-path $MB --model-name $HF \
        --use-lora --lora-path ../$KFINAL --datasets MATH_test.json --template eval_lora_template_${TMPL}.txt \
        --max-samples 500 --temperature 0.0 --max-tokens 2048 --gpu-memory-utilization 0.45 --max-model-len 2048 --enforce-eager ) >> $LOG 2>&1
  $VB eval/script/analyze_schemeA_dag.py --results eval/results/MATH_test/$HF/eval_lora_template_${TMPL}/final/results.json --tag mistral-${NAME} >> $LOG 2>&1
  $VB -c "import json;d=json.load(open('eval/results/MATH_test/$HF/eval_lora_template_${TMPL}/final/dag_metrics.json'));print(f'  [$NAME] acc={d.get(\"accuracy\")} acyclic={d.get(\"dag_acyclic_rate\")} edges={d.get(\"dag_avg_edges\")} parse={d.get(\"dag_parse_rate\")}')" 2>&1 | tee -a $LOG
}

run_variant "1b" "1.5" "1e-5" "" "26000" "train/adapters/schemeK_1b/mistral" "K1b"
run_variant "KL" "2.5" "2.5e-05" "--kl_anchor $A0 --kl_weight 0.03" "30000" "train/adapters/schemeK_KL/mistral" "KKL"

echo "" | tee -a $LOG
echo "===== [$(date)] mistral 救援对比表 =====" | tee -a $LOG
echo "基线: A0=0.142(acyclic0.948) / K(原 hw2.5)=0.066(acyclic0.53,空45%)" | tee -a $LOG
echo "见上方 [1b] [KL] 各自指标行" | tee -a $LOG
echo "===== 完成 =====" | tee -a $LOG
