#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本入口：支持单独触发模型测试
从数据集随机抽取测试样本，对训练好的适配器进行评估
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import load_yaml_config, resolve_path
from src.registry import (
    get_model_config_path,
    get_dataset_config_path,
    load_registry,
    list_available_models,
    list_available_datasets,
)
from src.testing.evaluator import ModelEvaluator

PROJECT_ROOT = Path(__file__).resolve().parent


def setup_logging(logging_dir: str) -> None:
    """
    配置日志系统

    Args:
        logging_dir: 日志目录
    """
    os.makedirs(logging_dir, exist_ok=True)

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file = os.path.join(logging_dir, f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )

    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)


def build_test_argument_parser() -> argparse.ArgumentParser:
    """
    构建测试脚本的命令行参数解析器

    Returns:
        ArgumentParser实例
    """
    parser = argparse.ArgumentParser(description="模型测试脚本")

    parser.add_argument(
        "--model", type=str, default=None,
        help="模型名称（需在registry.yaml中注册），不指定则测试所有注册模型"
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="数据集名称（需在registry.yaml中注册），不指定则测试所有注册数据集"
    )
    parser.add_argument(
        "--adapter_path", type=str, default=None,
        help="适配器路径（手动指定，优先级高于自动查找）"
    )
    parser.add_argument(
        "--base_model", type=str, default=None,
        help="基础模型路径（手动指定，优先级高于配置文件）"
    )
    parser.add_argument(
        "--data_file", type=str, default=None,
        help="测试数据文件路径（手动指定，优先级高于配置文件）"
    )
    parser.add_argument(
        "--registry", type=str, default="config/registry.yaml",
        help="注册表配置文件路径"
    )
    parser.add_argument(
        "--test_samples", type=int, default=20,
        help="测试样本数量（默认20）"
    )
    parser.add_argument(
        "--test_seed", type=int, default=42,
        help="随机种子（默认42）"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=512,
        help="最大生成token数（默认512）"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="温度参数（默认0.7）"
    )
    parser.add_argument(
        "--top_p", type=float, default=0.9,
        help="top_p参数（默认0.9）"
    )
    parser.add_argument(
        "--batch_size", type=int, default=16,
        help="批次大小（默认16）"
    )
    parser.add_argument(
        "--output_dir", type=str, default="test_results",
        help="测试结果输出目录（默认test_results）"
    )
    parser.add_argument(
        "--debug_log_dir", type=str, default="logs/debug",
        help="调试日志目录（默认logs/debug）"
    )
    parser.add_argument(
        "--no_save_raw", action="store_true",
        help="不保存原始回复"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="列出所有已注册的模型和数据集"
    )

    return parser


def collect_test_tasks(
    model_names: Optional[List[str]],
    dataset_names: Optional[List[str]],
    registry_path: str,
) -> List[tuple]:
    """
    收集需要执行的测试任务（模型×数据集组合）

    Args:
        model_names: 指定的模型名称列表，None表示使用所有注册模型
        dataset_names: 指定的数据集名称列表，None表示使用所有注册数据集
        registry_path: 注册表配置文件路径

    Returns:
        (model_name, dataset_name) 元组列表
    """
    if model_names is None:
        model_names = list_available_models(registry_path)
    if dataset_names is None:
        dataset_names = list_available_datasets(registry_path)

    tasks = []
    for model_name in model_names:
        for dataset_name in dataset_names:
            tasks.append((model_name, dataset_name))

    return tasks


def get_adapter_path(
    model_name: str,
    dataset_name: str,
    adapter_base_dir: str = "adapters",
    custom_path: Optional[str] = None,
) -> str:
    """
    获取适配器路径

    Args:
        model_name: 模型名称
        dataset_name: 数据集名称
        adapter_base_dir: 适配器基础目录
        custom_path: 自定义路径

    Returns:
        适配器路径
    """
    if custom_path:
        return custom_path

    adapter_path = Path(adapter_base_dir) / model_name / dataset_name / "final"

    if not adapter_path.exists():
        adapter_path = Path(adapter_base_dir) / model_name / dataset_name

    return str(adapter_path)


def load_model_dataset_config(
    model_name: str,
    dataset_name: str,
    registry_path: str,
) -> Dict[str, Any]:
    """
    加载模型和数据集配置

    Args:
        model_name: 模型名称
        dataset_name: 数据集名称
        registry_path: 注册表配置文件路径

    Returns:
        合并后的配置字典
    """
    registry = load_registry(registry_path)

    model_config_path = get_model_config_path(registry, model_name)
    model_config = load_yaml_config(model_config_path)

    dataset_config_path = get_dataset_config_path(registry, dataset_name)
    dataset_config = load_yaml_config(dataset_config_path)

    config = {}
    config.update(model_config)
    config.update(dataset_config)

    return config


def run_single_test(
    model_name: str,
    dataset_name: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    执行单个模型+数据集的测试

    Args:
        model_name: 模型名称
        dataset_name: 数据集名称
        args: 命令行参数

    Returns:
        测试结果字典
    """
    logger = logging.getLogger(__name__)

    config = load_model_dataset_config(
        model_name=model_name,
        dataset_name=dataset_name,
        registry_path=args.registry,
    )

    base_model = args.base_model or config.get("model", {}).get("model_name")
    if not base_model:
        raise ValueError(f"未找到模型路径配置，请通过--base_model参数指定")

    adapter_path = get_adapter_path(
        model_name=model_name,
        dataset_name=dataset_name,
        adapter_base_dir=config.get("output", {}).get("output_dir", "adapters"),
        custom_path=args.adapter_path,
    )

    data_file = args.data_file or config.get("data", {}).get("input_file")
    if not data_file:
        raise ValueError(f"未找到数据文件配置，请通过--data_file参数指定")

    data_file = resolve_path(data_file)
    if data_file is None or not Path(data_file).exists():
        raise FileNotFoundError(f"数据文件不存在: {data_file}")

    prompt_dir = str(PROJECT_ROOT / "prompts")

    evaluator = ModelEvaluator(
        base_model_path=base_model,
        adapter_path=adapter_path,
        test_samples=args.test_samples,
        test_seed=args.test_seed,
        load_in_4bit=config.get("model", {}).get("load_in_4bit", True),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        debug_log_dir=args.debug_log_dir,
        save_raw_responses=not args.no_save_raw,
    )

    return evaluator.run_evaluation(
        data_file=data_file,
        prompt_dir=prompt_dir,
        model_name=model_name,
        dataset_name=dataset_name,
    )


def main():
    """主函数：测试流程入口"""
    parser = build_test_argument_parser()
    args = parser.parse_args()

    if args.list:
        models = list_available_models(args.registry)
        datasets = list_available_datasets(args.registry)

        print("=" * 60)
        print("已注册的模型:")
        for m in models:
            print(f"  - {m}")
        print("\n已注册的数据集:")
        for d in datasets:
            print(f"  - {d}")
        print("=" * 60)
        return

    logging_dir = Path(args.debug_log_dir).parent
    setup_logging(str(logging_dir))

    logger = logging.getLogger(__name__)

    model_names = [args.model] if args.model else None
    dataset_names = [args.dataset] if args.dataset else None

    tasks = collect_test_tasks(model_names, dataset_names, args.registry)

    if not tasks:
        print("没有找到可测试的任务，请检查注册表配置")
        return

    print("=" * 60)
    print(f"测试任务列表 ({len(tasks)} 个):")
    for i, (m, d) in enumerate(tasks, 1):
        print(f"  {i}. 模型: {m}, 数据集: {d}")
    print(f"\n测试样本数: {args.test_samples}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)

    all_results = {}

    for task_idx, (model_name, dataset_name) in enumerate(tasks, 1):
        print(f"\n{'#' * 60}")
        print(f"# 任务 {task_idx}/{len(tasks)}: 模型={model_name}, 数据集={dataset_name}")
        print(f"{'#' * 60}")

        try:
            result = run_single_test(
                model_name=model_name,
                dataset_name=dataset_name,
                args=args,
            )
            all_results[f"{model_name}_{dataset_name}"] = result

        except Exception as e:
            logger.error(f"测试失败: {e}", exc_info=True)
            all_results[f"{model_name}_{dataset_name}"] = {"error": str(e)}

    print("\n" + "=" * 60)
    print("测试汇总:")
    for task_key, result in all_results.items():
        if "error" in result:
            print(f"  {task_key}: 失败 - {result['error']}")
        else:
            metrics = result.get("metrics", {}).get("overall", {})
            print(f"  {task_key}: 准确率 {metrics.get('accuracy', 0):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
