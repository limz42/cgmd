#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MLflow工具模块：管理MLflow实验追踪、超参数和模型产物上报
"""

import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def generate_run_name(
    model_name: str,
    dataset_name: str,
    train_samples: int,
    timestamp: Optional[str] = None,
) -> str:
    """
    生成MLflow运行名，格式：模型+数据集+训练样本数+时间戳

    Args:
        model_name: 模型名称
        dataset_name: 数据集名称
        train_samples: 训练样本数
        timestamp: 时间戳字符串，默认使用当前时间

    Returns:
        格式化的运行名字符串
    """
    if model_name and "/" in model_name:
        model_short = model_name.split("/")[-1]
    else:
        model_short = model_name or "unknown_model"

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_name = f"{model_short}_{dataset_name}_{train_samples}_{timestamp}"
    return run_name


def setup_mlflow(config: Dict[str, Any]) -> Optional[str]:
    """
    初始化MLflow追踪环境

    Args:
        config: 配置字典

    Returns:
        MLflow run_id，如果MLflow未启用则返回None
    """
    mlflow_config = config.get("mlflow", {})
    if not mlflow_config.get("enabled", True):
        logger.info("MLflow已禁用")
        return None

    try:
        import mlflow

        tracking_uri = mlflow_config.get("tracking_uri", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(f"MLflow追踪URI: {tracking_uri}")

        experiment_name = mlflow_config.get("experiment_name", "causal_graph_reasoning")
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow实验: {experiment_name}")

        run_name = mlflow_config.get("run_name")
        run = mlflow.start_run(run_name=run_name)
        run_id = run.info.run_id
        logger.info(f"MLflow运行ID: {run_id}")

        return run_id

    except ImportError:
        logger.warning("mlflow未安装，跳过MLflow追踪")
        return None
    except Exception as e:
        logger.warning(f"MLflow初始化失败: {e}，将不使用MLflow")
        return None


def log_hyperparameters(config: Dict[str, Any], run_id: Optional[str] = None) -> None:
    """
    上报训练超参数到MLflow

    Args:
        config: 配置字典
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        training_config = config.get("training", {})
        model_config = config.get("model", {})
        lora_config = config.get("lora", {})

        params = {
            "model_name": model_config.get("model_name", ""),
            "max_seq_length": model_config.get("max_seq_length", 2048),
            "load_in_4bit": model_config.get("load_in_4bit", True),
            "lora_r": lora_config.get("r", 16),
            "lora_alpha": lora_config.get("lora_alpha", 16),
            "lora_dropout": lora_config.get("lora_dropout", 0),
            "learning_rate": training_config.get("learning_rate", 5e-5),
            "train_batch_size": training_config.get("train_batch_size", 1),
            "eval_batch_size": training_config.get("eval_batch_size", 1),
            "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps", 8),
            "optimizer": training_config.get("optimizer", "adamw_torch_fused"),
            "lr_scheduler_type": training_config.get("lr_scheduler_type", "cosine"),
            "warmup_ratio": training_config.get("lr_scheduler_warmup_ratio", 0.1),
            "num_epochs": training_config.get("num_epochs", 3.0),
            "weight_decay": training_config.get("weight_decay", 0.01),
            "seed": training_config.get("seed", 42),
            "train_mode": config.get("train_mode", "multi_loss"),
            "task_weights": str(config.get("task_weights", [0.4, 0.2, 0.4])),
            "bf16": training_config.get("bf16", True),
            "fp16": training_config.get("fp16", False),
        }

        mlflow.log_params(params)
        logger.info(f"已上报 {len(params)} 个超参数到MLflow")

    except Exception as e:
        logger.warning(f"上报超参数到MLflow失败: {e}")


def log_training_stats(stats: Dict[str, Any], run_id: Optional[str] = None) -> None:
    """
    上报训练统计数据到MLflow

    Args:
        stats: 训练统计信息
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        params = {
            "total_raw_samples": stats.get("total_raw_samples", 0),
            "valid_samples": stats.get("valid_samples", 0),
            "total_training_samples": stats.get("total_training_samples", 0),
            "train_samples": stats.get("train_samples", 0),
            "eval_samples": stats.get("eval_samples", 0),
        }

        mlflow.log_params(params)
        logger.info(f"已上报训练统计数据到MLflow")

    except Exception as e:
        logger.warning(f"上报训练统计数据到MLflow失败: {e}")


def log_model_artifacts(output_dir: str, run_id: Optional[str] = None) -> None:
    """
    上报模型产物（LoRA适配器）到MLflow

    Args:
        output_dir: 模型输出目录
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        if os.path.isdir(output_dir):
            upload_start = time.time()
            logger.info(f"[MLflow] 开始上报模型产物: {output_dir}")
            mlflow.log_artifacts(output_dir, artifact_path="lora_adapters")
            logger.info(f"[MLflow耗时] 上报模型产物耗时: {time.time() - upload_start:.2f}秒")
            logger.info(f"已上报模型产物到MLflow: {output_dir}")
        else:
            logger.warning(f"模型输出目录不存在: {output_dir}")

    except Exception as e:
        logger.warning(f"上报模型产物到MLflow失败: {e}")


def log_config_file(config_path: str, run_id: Optional[str] = None) -> None:
    """
    上报配置文件到MLflow

    Args:
        config_path: 配置文件路径
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        if os.path.isfile(config_path):
            mlflow.log_artifact(config_path, artifact_path="config")
            logger.info(f"已上报配置文件到MLflow: {config_path}")

    except Exception as e:
        logger.warning(f"上报配置文件到MLflow失败: {e}")


def log_prompts(prompts_dir: str, run_id: Optional[str] = None) -> None:
    """
    上报提示词文件到MLflow

    Args:
        prompts_dir: 提示词目录
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        if os.path.isdir(prompts_dir):
            mlflow.log_artifacts(prompts_dir, artifact_path="prompts")
            logger.info(f"已上报提示词文件到MLflow: {prompts_dir}")

    except Exception as e:
        logger.warning(f"上报提示词文件到MLflow失败: {e}")


def end_mlflow_run(run_id: Optional[str] = None) -> None:
    """
    结束MLflow运行

    Args:
        run_id: MLflow运行ID
    """
    if run_id is None:
        return

    try:
        import mlflow

        end_start = time.time()
        logger.info("[MLflow] 开始结束MLflow运行...")
        mlflow.end_run()
        logger.info(f"[MLflow耗时] 结束MLflow运行耗时: {time.time() - end_start:.2f}秒")
        logger.info("MLflow运行已结束")

    except Exception as e:
        logger.warning(f"结束MLflow运行失败: {e}")
