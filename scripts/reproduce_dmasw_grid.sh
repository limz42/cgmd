#!/usr/bin/env bash
# =====================================================================
# 论文 Table 1「CGMD (ours)」逐格复现驱动
# =====================================================================
# 对每个 (学生模型 × 基准) 串行执行 DMASW 两阶段（论文式 9-14）：
#   sample  θ0 贪心生成学生图 Ĝ        (vllm, .venv-infer)
#   judge   Qwen3.5-4B 逐因果对判 missing (vllm, .venv-infer)
#   train   从 θ0 续训 + 缺失对稀疏加权   (llamafactory, .venv-train)
#   eval    在 {dataset}_test.json 上评测 (vllm, .venv-infer)
#
# 用法：
#   bash scripts/reproduce_dmasw_grid.sh                 # 全网格，2 卡并行（一卡一模型）
#   MODELS="gemma-7b-it" DATASETS="GSM8K ANLI" bash scripts/reproduce_dmasw_grid.sh
#   GPU_GEMMA=0 GPU_MISTRAL=1 NQS=500 TRAIN_SAMPLES=1200 bash scripts/reproduce_dmasw_grid.sh
#
# 产物：
#   train/adapters/repro/<dataset>_<model>/dmasw/final       stage-2 adapter
#   eval/results/<dataset>_test/<org>/<model>/eval_lora_template/final/results.json
#   workspace/reproduce/grid/<model>_<dataset>.log           单项日志
#   workspace/reproduce/grid/summary.tsv                     进度汇总
# =====================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

MODEL_ROOT="${DDST_MODEL_ROOT:-/workspace/models}"
# 预编译推理/训练环境（原工程遗留，版本与论文一致：vllm 0.23 / torch 2.11 / trl 0.24）
INFER_PY="${INFER_PY:-./.venv-infer/bin/python}"
TRAIN_PY="${TRAIN_PY:-./.venv-train/bin/python}"

MODELS="${MODELS:-gemma-7b-it mistral-7b-it}"
DATASETS="${DATASETS:-GSM8K ANLI ARC CSQA Date MATH SQA}"
NQS="${NQS:-500}"                    # 每题抽多少条训练问题
EVAL_SAMPLES="${EVAL_SAMPLES:-500}"  # 评测样本数（0=全集）
# 评测并发度。batch 16→256 实测 3.5–6× 提速，但**同一 adapter 的全集准确率会变**
# （gemma/GSM8K/A0：b16 50.04% → b256 53.68%），所以一张表里必须全用同一个值。
# 想和已有 b16 结果对齐就设 EVAL_BATCH=16；重跑基线可用 256。
EVAL_BATCH="${EVAL_BATCH:-256}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-1200}"
GPU_GEMMA="${GPU_GEMMA:-0}"
GPU_MISTRAL="${GPU_MISTRAL:-1}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.5-4B}"
VLLM_ENV="${VLLM_ENV:-VLLM_USE_FLASHINFER_SAMPLER=0}"

OUT="workspace/reproduce/grid"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "model\tdataset\tsample\tjudge\ttrain\teval\taccuracy\n" > "$SUMMARY"

hf_model() {  # 训练 registry 名 -> HF 路径
  case "$1" in
    gemma-7b-it)   echo "google/gemma-7b-it" ;;
    mistral-7b-it) echo "mistralai/Mistral-7B-Instruct-v0.3" ;;
    *) echo "$1" ;;
  esac
}
gpu_of() { [ "$1" = "gemma-7b-it" ] && echo "$GPU_GEMMA" || echo "$GPU_MISTRAL"; }

run_cell() {
  local model="$1" dataset="$2" gpu; gpu="$(gpu_of "$model")"
  local tag="${model}_${dataset}"
  local log="$OUT/${tag}.log"
  local base="workspace/reproduce/grid/${tag}"
  local stage1="train/adapters/${model}/${dataset}/multi_task/final"
  local stage2="train/adapters/repro/${dataset}_${model}/dmasw/final"
  local sampled="${base}/sampled.json"
  local missing="${base}/missing_pairs.json"
  mkdir -p "$base"

  echo "=========== $tag (gpu $gpu) $(date +%H:%M:%S) ===========" | tee -a "$log"

  if [ ! -d "$stage1" ]; then
    echo "[SKIP] 缺少 stage-1 adapter: $stage1" | tee -a "$log"
    printf "%s\t%s\t-\t-\t-\t-\tMISSING_STAGE1\n" "$model" "$dataset" >> "$SUMMARY"
    return
  fi

  # ---- 1) sample
  local st="-"
  if [ -f "$sampled" ]; then st="cached"; else
    CUDA_VISIBLE_DEVICES="$gpu" env $VLLM_ENV "$INFER_PY" scripts/jlight_sample.py \
      --base "$MODEL_ROOT/$(hf_model "$model")" \
      --adapter "$stage1" \
      --data "train/data/input/${dataset}.json" \
      --template eval/prompts/eval_lora_template.txt \
      --output "$sampled" --keep_all --nqs "$NQS" --gpu_mem 0.85 >> "$log" 2>&1 \
      && st="ok" || st="FAIL"
  fi
  [ "$st" = "FAIL" ] && { printf "%s\t%s\tFAIL\t-\t-\t-\t-\n" "$model" "$dataset" >> "$SUMMARY"; return; }

  # ---- 2) judge
  local jd="-"
  if [ -f "$missing" ]; then jd="cached"; else
    CUDA_VISIBLE_DEVICES="$gpu" env $VLLM_ENV "$INFER_PY" scripts/schemeK_judge.py \
      --judge "$MODEL_ROOT/$JUDGE_MODEL" \
      --generated "$sampled" \
      --gold "train/data/input/${dataset}.json" \
      --output "$missing" --gpu_mem 0.80 --max_model_len 8192 >> "$log" 2>&1 \
      && jd="ok" || jd="FAIL"
  fi
  [ "$jd" = "FAIL" ] && { printf "%s\t%s\t%s\tFAIL\t-\t-\t-\n" "$model" "$dataset" "$st" >> "$SUMMARY"; return; }

  # ---- 3) train（per-model 权重/lr 由 train/config/models/<model>.yaml 的 scheme_k 提供）
  local tr="-"
  if [ -d "$stage2" ]; then tr="cached"; else
    ( cd train && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TRAIN_PY" train.py \
        --base_config ../configs/train/base.yaml \
        --registry ../configs/train/registry.yaml \
        --model "$model" --dataset "$dataset" \
        --train_mode multi_task \
        --missing_pairs "../${missing}" \
        --init_adapter "../${stage1}" \
        --kl_weight 0.0 --cap 0.25 \
        --num_epochs 1 --train_samples "$TRAIN_SAMPLES" \
        --eval_steps 0 \
        --output_dir "../train/adapters/repro/${dataset}_${model}/dmasw" \
        --no_gpu_fallback --gpu "$gpu" >> "../${log}" 2>&1 ) \
      && tr="ok" || tr="FAIL"
  fi
  [ "$tr" = "FAIL" ] && { printf "%s\t%s\t%s\t%s\tFAIL\t-\t-\n" "$model" "$dataset" "$st" "$jd" >> "$SUMMARY"; return; }

  # ---- 4) eval
  local ev="-" acc="-"
  local maxs=""
  [ "$EVAL_SAMPLES" != "0" ] && maxs="--max-samples $EVAL_SAMPLES"
  ( cd eval && CUDA_VISIBLE_DEVICES="$gpu" env $VLLM_ENV "$INFER_PY" src/evaluate.py \
      --config ../configs/eval/config.yaml \
      --model-base-path "$MODEL_ROOT" \
      --model-name "$(hf_model "$model")" \
      --use-lora --lora-path "../${stage2}" \
      --datasets "${dataset}_test.json" $maxs --enforce-eager \
      --batch-size "$EVAL_BATCH" \
      --gpu-memory-utilization 0.85 --max-model-len 4096 --max-tokens 2048 \
      --template eval_lora_template.txt >> "../${log}" 2>&1 ) \
    && ev="ok" || ev="FAIL"
  if [ "$ev" = "ok" ]; then
    acc=$(grep -o "准确率=0\.[0-9]*" "$log" | tail -1 | cut -d= -f2)
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$model" "$dataset" "$st" "$jd" "$tr" "$ev" "${acc:--}" >> "$SUMMARY"
  echo "[DONE] $tag acc=${acc:--}" | tee -a "$log"
}

# 两个模型各占一卡并行；模型内数据集串行（避免同卡争显存）
for model in $MODELS; do
  ( for dataset in $DATASETS; do run_cell "$model" "$dataset"; done ) &
done
wait

echo "===== 汇总 ====="; cat "$SUMMARY"
