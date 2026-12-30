#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU管理模块：实现GPU自动切换和显存不足(OOM)重试机制
默认使用GPU0，遇到OOM时切换GPU，若仍OOM则等待后重试
"""

import gc
import logging
import multiprocessing as mp
import os
import pickle
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar

import torch

logger = logging.getLogger(__name__)

T = TypeVar("T")

OOM_ERROR_PATTERNS = [
    "CUDA out of memory",
    "OutOfMemoryError",
    "out of memory",
]


def is_oom_error(error: Exception) -> bool:
    """
    判断异常是否为显存不足错误

    Args:
        error: 异常对象

    Returns:
        是否为OOM错误
    """
    error_str = str(error)
    error_type = type(error).__name__
    for pattern in OOM_ERROR_PATTERNS:
        if pattern.lower() in error_str.lower() or pattern.lower() in error_type.lower():
            return True
    if isinstance(error, RuntimeError) and "CUDA" in error_str and "memory" in error_str:
        return True
    return False


def set_gpu_device(gpu_id: int) -> bool:
    """
    设置当前使用的GPU设备
    通过CUDA_VISIBLE_DEVICES限制可见GPU，防止DataParallel使用其他GPU

    Args:
        gpu_id: GPU设备ID（物理GPU ID）

    Returns:
        是否成功设置GPU设备
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if not torch.cuda.is_available():
        logger.warning("CUDA不可用，无法设置GPU设备")
        return False

    logger.info(f"已切换到物理GPU {gpu_id}: {torch.cuda.get_device_name(0)}")
    return True


def clear_gpu_memory() -> None:
    """
    清理GPU显存：执行垃圾回收并清空CUDA缓存
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    logger.info("已清理GPU显存")


def get_gpu_memory_info(gpu_id: int = 0) -> Optional[dict]:
    """
    获取指定GPU的显存信息

    注意：在设置CUDA_VISIBLE_DEVICES后，可见GPU在PyTorch中的编号始终为0

    Args:
        gpu_id: GPU设备ID（在CUDA_VISIBLE_DEVICES设置后通常为0）

    Returns:
        包含显存信息的字典，如果GPU不存在则返回None
    """
    if not torch.cuda.is_available():
        return {"total": 0, "used": 0, "free": 0}

    if gpu_id >= torch.cuda.device_count():
        logger.warning(f"GPU {gpu_id} 不存在，当前可见GPU数量: {torch.cuda.device_count()}")
        return None

    total = torch.cuda.get_device_properties(gpu_id).total_memory
    used = torch.cuda.memory_allocated(gpu_id)
    free = total - used

    return {
        "total": total // (1024 ** 3),
        "used": used // (1024 ** 3),
        "free": free // (1024 ** 3),
    }


def _run_in_subprocess(
    gpu_id: int,
    train_fn_serialized: bytes,
    train_kwargs_serialized: bytes,
    result_queue: mp.Queue,
) -> None:
    """
    在子进程中运行训练函数

    Args:
        gpu_id: 物理GPU ID
        train_fn_serialized: 序列化的训练函数
        train_kwargs_serialized: 序列化的训练参数
        result_queue: 用于返回结果的队列
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        train_fn = pickle.loads(train_fn_serialized)
        train_kwargs = pickle.loads(train_kwargs_serialized)

        result = train_fn(**train_kwargs)

        result_queue.put(("success", result))
    except Exception as e:
        result_queue.put(("error", e))


def train_with_gpu_fallback(
    train_fn: Callable[..., T],
    available_gpus: Optional[List[int]] = None,
    default_gpu: int = 0,
    oom_retry_wait_minutes: int = 20,
    max_retries: int = -1,
    **train_kwargs,
) -> T:
    """
    带GPU自动切换和OOM重试的训练执行函数

    使用子进程运行训练，确保CUDA_VISIBLE_DEVICES在CUDA初始化前设置

    Args:
        train_fn: 训练函数，接受任意参数
        available_gpus: 可用GPU列表，默认[0, 1]
        default_gpu: 默认使用的GPU，默认0
        oom_retry_wait_minutes: OOM重试等待时间（分钟），默认20
        max_retries: 最大重试轮数，-1表示无限重试
        **train_kwargs: 传递给训练函数的参数

    Returns:
        训练函数的返回值

    Raises:
        RuntimeError: 非OOM错误时抛出
    """
    if available_gpus is None:
        available_gpus = [0, 1]

    gpu_order = [default_gpu] + [g for g in available_gpus if g != default_gpu]

    train_fn_serialized = pickle.dumps(train_fn)
    train_kwargs_serialized = pickle.dumps(train_kwargs)

    retry_round = 0

    while max_retries == -1 or retry_round < max_retries:
        for gpu_id in gpu_order:
            try:
                logger.info(f"尝试在GPU {gpu_id} 上执行训练 (第{retry_round + 1}轮)")

                ctx = mp.get_context("spawn")
                result_queue = ctx.Queue()

                process = ctx.Process(
                    target=_run_in_subprocess,
                    args=(gpu_id, train_fn_serialized, train_kwargs_serialized, result_queue),
                )
                process.start()
                process.join()

                if not result_queue.empty():
                    status, data = result_queue.get()

                    if status == "success":
                        logger.info(f"训练在GPU {gpu_id} 上成功完成")
                        return data
                    else:
                        raise data
                else:
                    logger.warning(f"GPU {gpu_id} 训练进程异常退出")
                    continue

            except Exception as e:
                if is_oom_error(e):
                    logger.warning(f"GPU {gpu_id} 显存不足: {e}")
                    clear_gpu_memory()
                    continue
                else:
                    logger.error(f"训练遇到非OOM错误: {e}")
                    raise

        retry_round += 1
        wait_seconds = oom_retry_wait_minutes * 60
        logger.warning(
            f"所有GPU均显存不足，等待 {oom_retry_wait_minutes} 分钟后重试 "
            f"(第{retry_round}轮重试，已等待{retry_round}次)"
        )

        for i in range(wait_seconds):
            if i % 60 == 0 and i > 0:
                remaining = (wait_seconds - i) // 60
                logger.info(f"等待中... 剩余 {remaining} 分钟")
            time.sleep(1)

        clear_gpu_memory()

    raise RuntimeError(
        f"训练在 {retry_round} 轮重试后仍然显存不足，请检查模型或数据配置"
    )
