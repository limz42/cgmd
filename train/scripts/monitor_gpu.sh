#!/bin/bash
# 监视显卡显存并在满足条件时运行训练脚本
# 当指定显卡的空余显存大于阈值时，自动执行训练命令

# ==================== 配置参数 ====================
GPU_ID=0                                          # 监视的显卡ID
MEMORY_THRESHOLD=30                               # 显存阈值(GB)
CHECK_INTERVAL=60                                 # 检查间隔(秒)
TRAIN_SCRIPT="./scripts/run_train.sh"             # 训练脚本路径
LOG_FILE="./gpu_monitor.log"                      # 日志文件路径

# ==================== 函数定义 ====================

# 获取指定GPU的空余显存(单位:GB)
get_free_memory() {
    local gpu_id=$1
    local free_mem_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu_id" 2>/dev/null)
    
    if [ $? -ne 0 ] || [ -z "$free_mem_mb" ]; then
        echo "错误: 无法获取GPU $gpu_id 的显存信息" >&2
        return 1
    fi
    
    local free_mem_gb=$(echo "scale=2; $free_mem_mb / 1024" | bc)
    echo "$free_mem_gb"
}

# 记录日志
log_message() {
    local message=$1
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] $message" | tee -a "$LOG_FILE"
}

# 运行训练脚本
run_training() {
    log_message "空余显存满足条件，开始运行训练脚本..."
    log_message "执行命令: CUDA_VISIBLE_DEVICES=$GPU_ID $TRAIN_SCRIPT"
    
    export CUDA_VISIBLE_DEVICES=$GPU_ID
    
    if [ -f "$TRAIN_SCRIPT" ]; then
        bash "$TRAIN_SCRIPT" 2>&1 | tee -a "$LOG_FILE"
        log_message "训练脚本执行完成"
    else
        log_message "错误: 训练脚本不存在: $TRAIN_SCRIPT"
        return 1
    fi
}

# ==================== 主程序 ====================

log_message "========== GPU显存监视器启动 =========="
log_message "监视显卡: GPU $GPU_ID"
log_message "显存阈值: ${MEMORY_THRESHOLD}GB"
log_message "检查间隔: ${CHECK_INTERVAL}秒"
log_message "训练脚本: $TRAIN_SCRIPT"
log_message "========================================"

# 检查nvidia-smi是否可用
if ! command -v nvidia-smi &> /dev/null; then
    log_message "错误: nvidia-smi 命令不可用，请确保已安装NVIDIA驱动"
    exit 1
fi

# 检查训练脚本是否存在
if [ ! -f "$TRAIN_SCRIPT" ]; then
    log_message "警告: 训练脚本不存在: $TRAIN_SCRIPT"
fi

# 主循环
while true; do
    free_memory=$(get_free_memory "$GPU_ID")
    
    if [ $? -eq 0 ]; then
        log_message "GPU $GPU_ID 空余显存: ${free_memory}GB / 阈值: ${MEMORY_THRESHOLD}GB"
        
        # 比较显存大小(使用bc进行浮点数比较)
        if [ $(echo "$free_memory >= $MEMORY_THRESHOLD" | bc) -eq 1 ]; then
            log_message "✓ 空余显存充足，满足运行条件"
            run_training
            exit $?
        else
            log_message "✗ 空余显存不足，继续监视..."
        fi
    fi
    
    sleep "$CHECK_INTERVAL"
done
