#!/usr/bin/env bash
# GPU 等待器：轮询直到两块卡都 ≥18GB 空闲，自动启动 J-light v2 双模型训练。
# fire-once（启动后即退出），最长等 6 小时。日志：workspace/jlight/watcher.log
set -u
cd .
LOG=workspace/jlight/watcher.log
echo "[watcher] 开始等待 GPU 空闲 ($(date))" >> "$LOG"
THRESH=18000  # MiB
MAX_WAIT=360  # 6 小时（×1min 轮询）
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
  read F0 F1 < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ' | awk '{print $1, $2}')
  if [ "${F0:-0}" -ge "$THRESH" ] && [ "${F1:-0}" -ge "$THRESH" ]; then
    echo "[watcher] GPU 空闲满足 (GPU0=${F0}MiB GPU1=${F1}MiB)，启动 v2 ($(date))" >> "$LOG"
    nohup .venv/bin/python scripts/run_jlight_v2.py --model gemma-7b-it --gpu 1 --epochs 2 > workspace/jlight/run_v2_gemma.log 2>&1 &
    sleep 5
    nohup .venv/bin/python scripts/run_jlight_v2.py --model mistral-7b-it --gpu 0 --epochs 2 > workspace/jlight/run_v2_mistral.log 2>&1 &
    echo "[watcher] 已启动 gemma(GPU1)+mistral(GPU0) v2，退出" >> "$LOG"
    exit 0
  fi
  echo "[watcher] 等待中... GPU0=${F0}MiB GPU1=${F1}MiB (需≥${THRESH}), 已等 ${WAITED}min ($(date))" >> "$LOG"
  sleep 60
  WAITED=$((WAITED+1))
done
echo "[watcher] 超时 6h 未等到 GPU，放弃 ($(date))" >> "$LOG"
