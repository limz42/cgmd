#!/bin/bash
# vLLM离线推理评估脚本
# Usage: ./run.sh [options]
#
# Examples:
#   ./run.sh --model-base-path /path/to/models --model-name gemma-7b-it  # 指定模型
#   ./run.sh --no-lora                                # 禁用LoRA
#   ./run.sh --lora-path /path/to/lora                # 指定LoRA路径
#   ./run.sh --datasets GSM8K_test.json               # 仅评估GSM8K
#   ./run.sh --tensor-parallel-size 2                 # 使用2卡并行

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "${SCRIPT_DIR}/src/evaluate.py" \
    --config "${SCRIPT_DIR}/configs/config.yaml" \
    "$@"
