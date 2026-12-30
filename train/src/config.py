#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置加载模块：从YAML文件加载配置，支持命令行参数覆盖
"""

import os
import yaml
import argparse
import copy
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """
    从YAML文件加载配置

    Args:
        config_path: YAML配置文件路径

    Returns:
        配置字典
    """
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(path_str: Optional[str], base_dir: Path = PROJECT_ROOT) -> Optional[str]:
    """
    将相对路径转换为绝对路径

    Args:
        path_str: 路径字符串，可以是相对路径或绝对路径
        base_dir: 基准目录

    Returns:
        绝对路径字符串
    """
    if path_str is None:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return str(path)
    return str(base_dir / path)


def deep_update(base: Dict, override: Dict) -> Dict:
    """
    深度合并两个字典，override中的值覆盖base中的值
    当override中的值为None时跳过，保留base中的原始值（YAML null表示"未设置"，应继承基础配置）

    Args:
        base: 基础字典
        override: 覆盖字典

    Returns:
        合并后的字典
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if value is None:
            continue
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def build_argument_parser() -> argparse.ArgumentParser:
    """
    构建命令行参数解析器

    Returns:
        ArgumentParser实例
    """
    parser = argparse.ArgumentParser(description="因果图推理数据微调项目")

    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="配置文件路径")
    parser.add_argument("--train_mode", type=str, default=None,
                        choices=["multi_loss", "multi_task"],
                        help="训练模式: multi_loss(多损失函数加权) 或 multi_task(多任务联合)")
    parser.add_argument("--model_name", type=str, default=None,
                        help="模型名称或路径")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="学习率")
    parser.add_argument("--num_epochs", type=int, default=None,
                        help="训练轮数")
    parser.add_argument("--train_batch_size", type=int, default=None,
                        help="训练批次大小")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
                        help="梯度累积步数")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子")
    parser.add_argument("--input_file", type=str, default=None,
                        help="输入数据文件路径")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="从指定checkpoint恢复训练")
    parser.add_argument("--no_resume", action="store_true",
                        help="不从checkpoint恢复训练")
    parser.add_argument("--mlflow_tracking_uri", type=str, default=None,
                        help="MLflow追踪服务器URI")
    parser.add_argument("--mlflow_experiment_name", type=str, default=None,
                        help="MLflow实验名称")
    parser.add_argument("--mlflow_run_name", type=str, default=None,
                        help="MLflow运行名称")
    parser.add_argument("--max_seq_length", type=int, default=None,
                        help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=None,
                        help="LoRA秩")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha")
    parser.add_argument("--model", type=str, default=None,
                        help="模型名称（需在registry.yaml中注册），指定后适配器按模型/数据集分目录存储")
    parser.add_argument("--dataset", type=str, default=None,
                        help="数据集名称（需在registry.yaml中注册），指定后适配器按模型/数据集分目录存储")
    parser.add_argument("--registry", type=str, default="config/registry.yaml",
                        help="注册表配置文件路径")
    parser.add_argument("--no_gpu_fallback", action="store_true",
                        help="禁用GPU自动切换和OOM重试机制")

    return parser


def apply_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """
    使用命令行参数覆盖配置

    Args:
        config: 原始配置字典
        args: 命令行参数

    Returns:
        更新后的配置字典
    """
    overrides = {}

    if args.train_mode is not None:
        overrides["train_mode"] = args.train_mode
    if args.model_name is not None:
        if "model" not in overrides:
            overrides["model"] = {}
        overrides["model"]["model_name"] = args.model_name
    if args.learning_rate is not None:
        if "training" not in overrides:
            overrides["training"] = {}
        overrides["training"]["learning_rate"] = args.learning_rate
    if args.num_epochs is not None:
        if "training" not in overrides:
            overrides["training"] = {}
        overrides["training"]["num_epochs"] = float(args.num_epochs)
    if args.train_batch_size is not None:
        if "training" not in overrides:
            overrides["training"] = {}
        overrides["training"]["train_batch_size"] = args.train_batch_size
    if args.gradient_accumulation_steps is not None:
        if "training" not in overrides:
            overrides["training"] = {}
        overrides["training"]["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.seed is not None:
        if "training" not in overrides:
            overrides["training"] = {}
        overrides["training"]["seed"] = args.seed
    if args.input_file is not None:
        if "data" not in overrides:
            overrides["data"] = {}
        overrides["data"]["input_file"] = args.input_file
    if args.output_dir is not None:
        if "output" not in overrides:
            overrides["output"] = {}
        overrides["output"]["output_dir"] = args.output_dir
    if args.max_seq_length is not None:
        if "model" not in overrides:
            overrides["model"] = {}
        overrides["model"]["max_seq_length"] = args.max_seq_length
    if args.lora_r is not None:
        if "lora" not in overrides:
            overrides["lora"] = {}
        overrides["lora"]["r"] = args.lora_r
    if args.lora_alpha is not None:
        if "lora" not in overrides:
            overrides["lora"] = {}
        overrides["lora"]["lora_alpha"] = args.lora_alpha
    if args.mlflow_tracking_uri is not None:
        if "mlflow" not in overrides:
            overrides["mlflow"] = {}
        overrides["mlflow"]["tracking_uri"] = args.mlflow_tracking_uri
    if args.mlflow_experiment_name is not None:
        if "mlflow" not in overrides:
            overrides["mlflow"] = {}
        overrides["mlflow"]["experiment_name"] = args.mlflow_experiment_name
    if args.mlflow_run_name is not None:
        if "mlflow" not in overrides:
            overrides["mlflow"] = {}
        overrides["mlflow"]["run_name"] = args.mlflow_run_name

    if args.no_resume:
        if "resume" not in overrides:
            overrides["resume"] = {}
        overrides["resume"]["enabled"] = False
    elif args.resume_from_checkpoint is not None:
        if "resume" not in overrides:
            overrides["resume"] = {}
        overrides["resume"]["enabled"] = True
        overrides["resume"]["checkpoint_dir"] = args.resume_from_checkpoint

    if overrides:
        config = deep_update(config, overrides)

    return config


def resolve_all_paths(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    解析配置中所有相对路径为绝对路径

    Args:
        config: 配置字典

    Returns:
        路径解析后的配置字典
    """
    config["data"]["input_file"] = resolve_path(config["data"]["input_file"])
    config["data"]["preview_file"] = resolve_path(config["data"]["preview_file"])
    config["data"]["stats_file"] = resolve_path(config["data"]["stats_file"])
    config["output"]["output_dir"] = resolve_path(config["output"]["output_dir"])
    config["output"]["logging_dir"] = resolve_path(config["output"]["logging_dir"])
    config["output"]["debug_log_dir"] = resolve_path(config["output"]["debug_log_dir"])

    for role_key in ("user", "model"):
        role_prompts = config["prompts"].get(role_key, {})
        for prompt_key, prompt_path in role_prompts.items():
            role_prompts[prompt_key] = resolve_path(prompt_path)

    if config["resume"].get("checkpoint_dir") is not None:
        config["resume"]["checkpoint_dir"] = resolve_path(config["resume"]["checkpoint_dir"])

    return config


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """
    加载完整配置：YAML文件 + 命令行覆盖 + 路径解析

    Args:
        args: 命令行参数

    Returns:
        完整配置字典
    """
    config = load_yaml_config(args.config)
    config = apply_cli_overrides(config, args)
    config = resolve_all_paths(config)

    os.makedirs(config["output"]["output_dir"], exist_ok=True)
    os.makedirs(config["output"]["logging_dir"], exist_ok=True)
    os.makedirs(config["output"]["debug_log_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(config["data"]["preview_file"]), exist_ok=True)
    os.makedirs(os.path.dirname(config["data"]["stats_file"]), exist_ok=True)

    return config


def load_config_from_registry(
    model_name: str,
    dataset_name: str,
    registry_path: str = "config/registry.yaml",
    base_config_path: str = "config/config.yaml",
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    从注册表加载合并配置：基础配置 + 模型配置 + 数据集配置 + 命令行覆盖 + 路径解析

    合并优先级：命令行覆盖 > 数据集配置 > 模型配置 > 基础配置

    Args:
        model_name: 模型名称（需在registry中注册）
        dataset_name: 数据集名称（需在registry中注册）
        registry_path: 注册表配置文件路径
        base_config_path: 基础配置文件路径
        cli_overrides: 命令行覆盖字典

    Returns:
        合并后的完整配置字典
    """
    from src.registry import build_merged_config

    config = build_merged_config(model_name, dataset_name, registry_path, base_config_path)

    if cli_overrides:
        config = deep_update(config, cli_overrides)

    config = resolve_all_paths(config)

    os.makedirs(config["output"]["output_dir"], exist_ok=True)
    os.makedirs(config["output"]["logging_dir"], exist_ok=True)
    os.makedirs(config["output"]["debug_log_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(config["data"]["preview_file"]), exist_ok=True)
    os.makedirs(os.path.dirname(config["data"]["stats_file"]), exist_ok=True)

    return config
