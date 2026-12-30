#!/bin/bash
# 因果图推理数据微调项目启动脚本
# 功能：运行训练并上报指标和模型产物到已运行的MLflow服务

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

CONFIG_FILE="${CONFIG_FILE:-$PROJECT_DIR/config/config.yaml}"
MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"

echo "========================================"
echo "因果图推理数据微调项目"
echo "========================================"
echo "项目目录: $PROJECT_DIR"
echo "配置文件: $CONFIG_FILE"
echo "MLflow服务: $MLFLOW_TRACKING_URI"
echo "========================================"

mkdir -p "$PROJECT_DIR/logs"

echo "[1/2] 开始训练..."
cd "$PROJECT_DIR"

TRAIN_ARGS="--config $CONFIG_FILE --mlflow_tracking_uri $MLFLOW_TRACKING_URI"

if [ -n "$TRAIN_MODE" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --train_mode $TRAIN_MODE"
fi
if [ -n "$MODEL_NAME" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --model_name $MODEL_NAME"
fi
if [ -n "$LEARNING_RATE" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --learning_rate $LEARNING_RATE"
fi
if [ -n "$NUM_EPOCHS" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --num_epochs $NUM_EPOCHS"
fi
if [ -n "$BATCH_SIZE" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --train_batch_size $BATCH_SIZE"
fi
if [ -n "$GRADIENT_ACCUMULATION_STEPS" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS"
fi
if [ -n "$MAX_SEQ_LENGTH" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --max_seq_length $MAX_SEQ_LENGTH"
fi
if [ -n "$LORA_R" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --lora_r $LORA_R"
fi
if [ -n "$LORA_ALPHA" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --lora_alpha $LORA_ALPHA"
fi
if [ -n "$MLFLOW_RUN_NAME" ]; then
    TRAIN_ARGS="$TRAIN_ARGS --mlflow_run_name $MLFLOW_RUN_NAME"
fi

echo "训练参数: $TRAIN_ARGS"

python main.py $TRAIN_ARGS
TRAIN_EXIT_CODE=$?

echo "[2/2] 完成..."

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "训练完成！"
    echo "MLflow UI: $MLFLOW_TRACKING_URI"
    echo "========================================"
else
    echo "========================================"
    echo "训练失败，退出码: $TRAIN_EXIT_CODE"
    echo "========================================"
    exit $TRAIN_EXIT_CODE
fi
