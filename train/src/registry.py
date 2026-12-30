#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注册表加载模块：从registry.yaml加载模型和数据集注册信息，
合并模型配置、数据集配置和基础配置生成完整训练配置
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.config import deep_update, load_yaml_config, resolve_path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_registry(registry_path: str = "config/registry.yaml") -> Dict[str, Any]:
    """
    加载注册表配置文件

    Args:
        registry_path: 注册表配置文件路径

    Returns:
        注册表字典
    """
    registry = load_yaml_config(registry_path)
    logger.info(f"已加载注册表: {registry_path}")
    logger.info(f"注册模型: {list(registry.get('models', {}).keys())}")
    logger.info(f"注册数据集: {list(registry.get('datasets', {}).keys())}")
    return registry


def get_model_config_path(registry: Dict[str, Any], model_name: str) -> str:
    """
    获取指定模型的配置文件路径

    Args:
        registry: 注册表字典
        model_name: 模型名称

    Returns:
        模型配置文件路径

    Raises:
        ValueError: 模型未注册时抛出
    """
    models = registry.get("models", {})
    if model_name not in models:
        available = list(models.keys())
        raise ValueError(f"模型 '{model_name}' 未注册，可用模型: {available}")

    config_file = models[model_name]["config_file"]
    config_path = resolve_path(config_file)
    if config_path is None:
        config_path = str(PROJECT_ROOT / config_file)

    logger.info(f"模型 '{model_name}' 配置文件: {config_path}")
    return config_path


def get_dataset_config_path(registry: Dict[str, Any], dataset_name: str) -> str:
    """
    获取指定数据集的配置文件路径

    Args:
        registry: 注册表字典
        dataset_name: 数据集名称

    Returns:
        数据集配置文件路径

    Raises:
        ValueError: 数据集未注册时抛出
    """
    datasets = registry.get("datasets", {})
    if dataset_name not in datasets:
        available = list(datasets.keys())
        raise ValueError(f"数据集 '{dataset_name}' 未注册，可用数据集: {available}")

    config_file = datasets[dataset_name]["config_file"]
    config_path = resolve_path(config_file)
    if config_path is None:
        config_path = str(PROJECT_ROOT / config_file)

    logger.info(f"数据集 '{dataset_name}' 配置文件: {config_path}")
    return config_path


def build_merged_config(
    model_name: str,
    dataset_name: str,
    registry_path: str = "config/registry.yaml",
    base_config_path: str = "config/config.yaml",
) -> Dict[str, Any]:
    """
    合并基础配置、模型配置和数据集配置，生成完整训练配置

    合并优先级：数据集配置 > 模型配置 > 基础配置
    模型配置包含模型参数、LoRA参数、训练超参数等
    数据集配置包含数据路径、预处理参数等

    Args:
        model_name: 模型名称（需在registry中注册）
        dataset_name: 数据集名称（需在registry中注册）
        registry_path: 注册表配置文件路径
        base_config_path: 基础配置文件路径

    Returns:
        合并后的完整配置字典
    """
    registry = load_registry(registry_path)

    base_config = load_yaml_config(base_config_path)
    logger.info(f"已加载基础配置: {base_config_path}")

    model_config_path = get_model_config_path(registry, model_name)
    model_config = load_yaml_config(model_config_path)
    logger.info(f"已加载模型配置: {model_config_path}")

    dataset_config_path = get_dataset_config_path(registry, dataset_name)
    dataset_config = load_yaml_config(dataset_config_path)
    logger.info(f"已加载数据集配置: {dataset_config_path}")

    config = deep_update(base_config, model_config)
    config = deep_update(config, dataset_config)

    config["_model_name"] = model_name
    config["_dataset_name"] = dataset_name

    train_mode = config.get("train_mode", "multi_task")

    adapter_base_dir = config.get("output", {}).get("output_dir", "adapters")
    config["output"]["output_dir"] = str(
        Path(adapter_base_dir) / model_name / dataset_name / train_mode
    )

    logging_base_dir = config.get("output", {}).get("logging_dir", "logs")
    config["output"]["logging_dir"] = str(
        Path(logging_base_dir) / model_name / dataset_name / train_mode
    )

    debug_base_dir = config.get("output", {}).get("debug_log_dir", "logs/debug")
    config["output"]["debug_log_dir"] = str(
        Path(debug_base_dir) / model_name / dataset_name / train_mode
    )

    logger.info(f"适配器输出目录: {config['output']['output_dir']}")
    logger.info(f"日志目录: {config['output']['logging_dir']}")
    logger.info(f"调试日志目录: {config['output']['debug_log_dir']}")

    return config


def list_available_models(registry_path: str = "config/registry.yaml") -> List[str]:
    """
    列出所有已注册的模型名称

    Args:
        registry_path: 注册表配置文件路径

    Returns:
        模型名称列表
    """
    registry = load_registry(registry_path)
    return list(registry.get("models", {}).keys())


def list_available_datasets(registry_path: str = "config/registry.yaml") -> List[str]:
    """
    列出所有已注册的数据集名称

    Args:
        registry_path: 注册表配置文件路径

    Returns:
        数据集名称列表
    """
    registry = load_registry(registry_path)
    return list(registry.get("datasets", {}).keys())


def get_gpu_config(registry_path: str = "config/registry.yaml") -> Dict[str, Any]:
    """
    获取GPU配置信息

    Args:
        registry_path: 注册表配置文件路径

    Returns:
        GPU配置字典
    """
    registry = load_registry(registry_path)
    gpu_config = registry.get("gpu", {})
    return {
        "available_gpus": gpu_config.get("available_gpus", [0]),
        "default_gpu": gpu_config.get("default_gpu", 0),
        "oom_retry_wait_minutes": gpu_config.get("oom_retry_wait_minutes", 20),
    }
