#!/usr/bin/env python3
"""上下文测试主脚本，测试不同模板对模型推理结果的影响。"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_script_dir = str(Path(__file__).resolve().parent)
if _script_dir in sys.path:
    sys.path.remove(_script_dir)

from src.vllm_client import VLLMClient

from context_test.src.template_manager import TemplateManager
from context_test.src.scenario_runner import ScenarioRunner
from context_test.src.result_analyzer import ResultAnalyzer

CONTEXT_TEST_DIR = PROJECT_ROOT / "context_test"
DEFAULT_CONFIG = str(CONTEXT_TEST_DIR / "configs" / "config.yaml")

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """
    加载YAML配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(log_dir: str, log_level: str = "INFO") -> logging.Logger:
    """
    配置日志输出到文件和控制台

    Args:
        log_dir: 日志目录
        log_level: 日志级别

    Returns:
        根日志器
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"context_test_{timestamp}.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(getattr(logging, log_level.upper()))
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    root_logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper()))
    ch.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    root_logger.addHandler(ch)

    logger.info(f"日志文件: {log_file}")
    return root_logger


def load_dataset(data_path: str) -> list:
    """
    加载JSON数据集文件

    Args:
        data_path: 数据集文件路径

    Returns:
        样本列表
    """
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_fewshot_data(fewshot_dir: str, dataset_name: str) -> list:
    """
    加载few-shot示例数据

    Args:
        fewshot_dir: fewshot数据目录
        dataset_name: 数据集名称

    Returns:
        fewshot样本列表
    """
    fewshot_path = os.path.join(fewshot_dir, f"{dataset_name}.json")
    if not os.path.exists(fewshot_path):
        logger.warning(f"Few-shot文件不存在: {fewshot_path}")
        return []
    return load_dataset(fewshot_path)


def resolve_model_path(model_name: str, models_config: dict) -> str:
    """
    解析模型路径

    Args:
        model_name: 注册模型名称
        models_config: 模型配置

    Returns:
        模型完整路径
    """
    model_base_path = models_config.get("model_base_path", "")
    registered = models_config.get("registered_models", [])

    for model in registered:
        if model["name"] == model_name:
            return os.path.join(model_base_path, model["path"])

    raise ValueError(f"未找到注册模型: {model_name}")


def resolve_dataset_path(dataset_name: str, datasets_config: dict) -> str:
    """
    解析数据集路径

    Args:
        dataset_name: 注册数据集名称
        datasets_config: 数据集配置

    Returns:
        数据集完整路径
    """
    data_dir = datasets_config.get("data_dir", "context_test/data")
    registered = datasets_config.get("registered_datasets", [])

    for dataset in registered:
        if dataset["name"] == dataset_name:
            full_path = os.path.join(str(PROJECT_ROOT), data_dir, dataset["path"])
            if not os.path.isabs(data_dir):
                return full_path
            return os.path.join(data_dir, dataset["path"])

    raise ValueError(f"未找到注册数据集: {dataset_name}")


def resolve_template_config(template_name: str, templates_config: dict) -> dict:
    """
    解析模板配置

    Args:
        template_name: 注册模板名称
        templates_config: 模板配置

    Returns:
        模板配置字典
    """
    registered = templates_config.get("registered_templates", [])

    for template in registered:
        if template["name"] == template_name:
            return dict(template)

    raise ValueError(f"未找到注册模板: {template_name}")


def create_vllm_client(
    model_path: str,
    vllm_config: dict,
    lora_config: dict,
) -> VLLMClient:
    """
    创建vLLM推理客户端

    Args:
        model_path: 模型路径
        vllm_config: vLLM配置
        lora_config: LoRA配置

    Returns:
        VLLMClient实例
    """
    use_lora = lora_config.get("use_lora", False)
    lora_path = lora_config.get("lora_path", "") if use_lora else None

    return VLLMClient(
        model_path=model_path,
        temperature=vllm_config.get("temperature", 0.0),
        max_tokens=vllm_config.get("max_tokens", 2048),
        top_p=vllm_config.get("top_p", 1.0),
        use_lora=use_lora,
        lora_path=lora_path,
        tensor_parallel_size=vllm_config.get("tensor_parallel_size", 1),
        gpu_memory_utilization=vllm_config.get("gpu_memory_utilization", 0.5),
        max_model_len=vllm_config.get("max_model_len"),
    )


def generate_full_scenarios(
    full_config: dict, config: dict
) -> List[dict]:
    """
    生成全量测试场景列表

    遍历顺序：模型 → 数据集 → 模板

    Args:
        full_config: 全量测试配置
        config: 主配置

    Returns:
        测试场景列表
    """
    scenarios = []
    models = full_config.get("models", [])
    datasets = full_config.get("datasets", [])
    templates = full_config.get("templates", [])

    for model_name in models:
        for dataset_name in datasets:
            for template_name in templates:
                scenarios.append({
                    "name": f"{model_name}_{dataset_name}_{template_name}",
                    "model": model_name,
                    "dataset": dataset_name,
                    "template": template_name,
                })

    return scenarios


def generate_flexible_scenarios(flexible_config: dict) -> List[dict]:
    """
    生成灵活测试场景列表

    Args:
        flexible_config: 灵活测试配置

    Returns:
        测试场景列表
    """
    return flexible_config.get("scenarios", [])


def run_full_test(
    config: dict,
    full_config: dict,
    batch_size: int,
    max_samples: Optional[int],
    sample_method: str,
    fewshot_k: int,
    default_k: int,
    use_chat_template: bool = False,
    max_model_len: Optional[int] = None,
):
    """
    运行全量测试模式

    遍历顺序：模型 → 数据集 → 模板
    全量测试模式时，仅在初始和切换模型时加载一次

    Args:
        config: 主配置
        full_config: 全量测试配置
        batch_size: 批量推理大小
        max_samples: 最大样本数量
        sample_method: 样本抽取方式 ("first" 或 "random")
        fewshot_k: fewshot样本数量
        default_k: 默认的fewshot样本数量（从配置文件读取）
        use_chat_template: 是否使用模型的chatML模板
        max_model_len: 模型最大序列长度，超过此长度的样本不参与正确率统计
    """
    models_config = config.get("models", {})
    datasets_config = config.get("datasets", {})
    templates_config = config.get("templates", {})
    vllm_config = config.get("vllm", {})
    lora_config = config.get("lora", {})
    fewshot_config = config.get("fewshot", {})
    output_config = config.get("output", {})

    template_dir = os.path.join(
        str(PROJECT_ROOT), templates_config.get("template_dir", "context_test/templates")
    )
    fewshot_dir = os.path.join(
        str(PROJECT_ROOT), fewshot_config.get("fewshot_dir", "context_test/data/fewshot")
    )
    result_dir = os.path.join(
        str(PROJECT_ROOT), output_config.get("result_dir", "context_test/results")
    )
    checkpoint_interval = output_config.get("checkpoint_interval", 16)

    template_manager = TemplateManager(template_dir, default_k=default_k)
    result_analyzer = ResultAnalyzer(result_dir)
    scenario_runner = ScenarioRunner(
        template_manager, result_analyzer, checkpoint_interval
    )

    scenarios = generate_full_scenarios(full_config, config)
    logger.info(f"全量测试模式，共 {len(scenarios)} 个场景")

    all_summaries = []
    current_model = None
    client = None

    for idx, scenario in enumerate(scenarios, 1):
        model_name = scenario["model"]
        dataset_name = scenario["dataset"]
        template_name = scenario["template"]

        logger.info(f"\n{'=' * 60}")
        logger.info(f"场景 [{idx}/{len(scenarios)}]: {scenario['name']}")
        logger.info(f"{'=' * 60}")

        if model_name != current_model:
            if client is not None:
                logger.info(f"切换模型: {current_model} → {model_name}")
                del client

            model_path = resolve_model_path(model_name, models_config)
            logger.info(f"加载模型: {model_path}")
            client = create_vllm_client(model_path, vllm_config, lora_config)
            current_model = model_name

        dataset_path = resolve_dataset_path(dataset_name, datasets_config)
        dataset = load_dataset(dataset_path)
        logger.info(f"已加载数据集: {dataset_name} ({len(dataset)} 个样本)")

        template_config = resolve_template_config(template_name, templates_config)
        fewshot_data = load_fewshot_data(fewshot_dir, dataset_name)

        summary = scenario_runner.run_scenario(
            client=client,
            model_name=model_name,
            dataset_name=dataset_name,
            dataset=dataset,
            template_name=template_name,
            template_config=template_config,
            fewshot_data=fewshot_data,
            fewshot_k=fewshot_k,
            batch_size=batch_size,
            max_samples=max_samples,
            sample_method=sample_method,
            use_chat_template=use_chat_template,
            max_model_len=max_model_len,
        )
        all_summaries.append(summary)

    overall = result_analyzer.generate_overall_summary(all_summaries, "full")
    result_analyzer.save_overall_summary(overall)

    _print_summary(all_summaries)


def run_flexible_test(
    config: dict,
    flexible_config: dict,
    batch_size: int,
    max_samples: Optional[int],
    sample_method: str,
    fewshot_k: int,
    default_k: int,
    use_chat_template: bool = False,
    max_model_len: Optional[int] = None,
):
    """
    运行灵活测试模式

    每个场景指定特定的模型、数据集和模板

    Args:
        config: 主配置
        flexible_config: 灵活测试配置
        batch_size: 批量推理大小
        max_samples: 最大样本数量
        sample_method: 样本抽取方式 ("first" 或 "random")
        fewshot_k: fewshot样本数量
        default_k: 默认的fewshot样本数量（从配置文件读取）
        use_chat_template: 是否使用模型的chatML模板
        max_model_len: 模型最大序列长度，超过此长度的样本不参与正确率统计
    """
    models_config = config.get("models", {})
    datasets_config = config.get("datasets", {})
    templates_config = config.get("templates", {})
    vllm_config = config.get("vllm", {})
    lora_config = config.get("lora", {})
    fewshot_config = config.get("fewshot", {})
    output_config = config.get("output", {})

    template_dir = os.path.join(
        str(PROJECT_ROOT), templates_config.get("template_dir", "context_test/templates")
    )
    fewshot_dir = os.path.join(
        str(PROJECT_ROOT), fewshot_config.get("fewshot_dir", "context_test/data/fewshot")
    )
    result_dir = os.path.join(
        str(PROJECT_ROOT), output_config.get("result_dir", "context_test/results")
    )
    checkpoint_interval = output_config.get("checkpoint_interval", 16)

    template_manager = TemplateManager(template_dir, default_k=default_k)
    result_analyzer = ResultAnalyzer(result_dir)
    scenario_runner = ScenarioRunner(
        template_manager, result_analyzer, checkpoint_interval
    )

    scenarios = generate_flexible_scenarios(flexible_config)
    logger.info(f"灵活测试模式，共 {len(scenarios)} 个场景")

    all_summaries = []
    model_clients: Dict[str, VLLMClient] = {}

    for idx, scenario in enumerate(scenarios, 1):
        model_name = scenario["model"]
        dataset_name = scenario["dataset"]
        template_name = scenario["template"]

        logger.info(f"\n{'=' * 60}")
        logger.info(f"场景 [{idx}/{len(scenarios)}]: {scenario.get('name', scenario['name'])}")
        logger.info(f"{'=' * 60}")

        if model_name not in model_clients:
            model_path = resolve_model_path(model_name, models_config)
            logger.info(f"加载模型: {model_path}")
            model_clients[model_name] = create_vllm_client(
                model_path, vllm_config, lora_config
            )

        client = model_clients[model_name]

        dataset_path = resolve_dataset_path(dataset_name, datasets_config)
        dataset = load_dataset(dataset_path)
        logger.info(f"已加载数据集: {dataset_name} ({len(dataset)} 个样本)")

        template_config = resolve_template_config(template_name, templates_config)
        fewshot_data = load_fewshot_data(fewshot_dir, dataset_name)

        summary = scenario_runner.run_scenario(
            client=client,
            model_name=model_name,
            dataset_name=dataset_name,
            dataset=dataset,
            template_name=template_name,
            template_config=template_config,
            fewshot_data=fewshot_data,
            fewshot_k=fewshot_k,
            batch_size=batch_size,
            max_samples=max_samples,
            sample_method=sample_method,
            use_chat_template=use_chat_template,
            max_model_len=max_model_len,
        )
        all_summaries.append(summary)

    overall = result_analyzer.generate_overall_summary(all_summaries, "flexible")
    result_analyzer.save_overall_summary(overall)

    _print_summary(all_summaries)


def _print_summary(summaries: List[dict]):
    """
    打印所有场景的统计摘要

    Args:
        summaries: 场景摘要列表
    """
    logger.info("\n" + "=" * 60)
    logger.info("所有测试场景统计摘要")
    logger.info("=" * 60)

    for summary in summaries:
        scenario = summary.get("scenario", {})
        stats = summary.get("statistics", {})
        skipped = stats.get("skipped_samples", 0)
        evaluated = stats.get("evaluated_samples", stats.get("total_samples", 0))
        skip_info = f" 跳过={skipped}" if skipped > 0 else ""
        logger.info(
            f"  {scenario.get('model', '')}/{scenario.get('dataset', '')}/{scenario.get('template', '')}: "
            f"准确率={stats.get('accuracy', 0.0):.4f} "
            f"({stats.get('correct', 0)}/{evaluated}){skip_info} "
            f"耗时={stats.get('elapsed_seconds', 0.0):.2f}s"
        )

    logger.info("=" * 60)


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="上下文测试：测试不同模板对模型推理结果的影响")

    parser.add_argument(
        "--config", type=str, default=DEFAULT_CONFIG,
        help="主配置文件路径",
    )
    parser.add_argument(
        "--mode", type=str, default=None,
        choices=["full", "flexible"],
        help="测试模式: full(全量) 或 flexible(灵活)",
    )
    parser.add_argument(
        "--models", type=str, nargs="+", default=None,
        help="待测模型名称列表(覆盖配置文件)",
    )
    parser.add_argument(
        "--datasets", type=str, nargs="+", default=None,
        help="待测数据集名称列表(覆盖配置文件)",
    )
    parser.add_argument(
        "--templates", type=str, nargs="+", default=None,
        help="待测模板名称列表(覆盖配置文件)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="灵活模式: 指定单个模型",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="灵活模式: 指定单个数据集",
    )
    parser.add_argument(
        "--template", type=str, default=None,
        help="灵活模式: 指定单个模板",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="批量推理批次大小",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="每个数据集的最大样本数量(用于快速测试)",
    )
    parser.add_argument(
        "--sample-method", type=str, default=None,
        choices=["first", "random"],
        help="样本抽取方式: first(取前max_samples个) 或 random(随机抽取max_samples个)",
    )
    parser.add_argument(
        "--fewshot-k", type=int, default=None,
        help="few-shot示例数量",
    )
    parser.add_argument(
        "--log-level", type=str, default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    parser.add_argument(
        "--log-dir", type=str, default=None,
        help="日志输出目录",
    )
    parser.add_argument(
        "--result-dir", type=str, default=None,
        help="结果输出目录",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="采样温度",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="最大生成token数",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=None,
        help="GPU内存利用率",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=None,
        help="张量并行大小",
    )
    parser.add_argument(
        "--use-lora", action="store_true", default=None,
        help="使用LoRA适配器",
    )
    parser.add_argument(
        "--lora-path", type=str, default=None,
        help="LoRA适配器路径",
    )

    return parser.parse_args()


def main():
    """主入口函数。"""
    args = parse_args()

    config = load_config(args.config)

    mode = args.mode or config.get("mode", "full")

    vllm_config = config.get("vllm", {})
    lora_config = config.get("lora", {})
    output_config = config.get("output", {})
    fewshot_config = config.get("fewshot", {})

    if args.temperature is not None:
        vllm_config["temperature"] = args.temperature
    if args.max_tokens is not None:
        vllm_config["max_tokens"] = args.max_tokens
    if args.gpu_memory_utilization is not None:
        vllm_config["gpu_memory_utilization"] = args.gpu_memory_utilization
    if args.tensor_parallel_size is not None:
        vllm_config["tensor_parallel_size"] = args.tensor_parallel_size

    if args.use_lora:
        lora_config["use_lora"] = True
    if args.lora_path:
        lora_config["lora_path"] = args.lora_path

    batch_size = args.batch_size or vllm_config.get("inference_batch_size", 64)
    data_sampling_config = config.get("data_sampling", {})
    max_samples = args.max_samples if args.max_samples is not None else data_sampling_config.get("max_samples")
    sample_method = args.sample_method or data_sampling_config.get("sample_method", "random")
    default_k = fewshot_config.get("default_k", 3)
    fewshot_k = args.fewshot_k if args.fewshot_k is not None else default_k
    use_chat_template = vllm_config.get("use_chat_template", False)

    log_dir = args.log_dir or os.path.join(
        str(PROJECT_ROOT), output_config.get("log_dir", "context_test/logs")
    )
    result_dir = args.result_dir or os.path.join(
        str(PROJECT_ROOT), output_config.get("result_dir", "context_test/results")
    )
    log_level = args.log_level or output_config.get("log_level", "INFO")

    config["vllm"] = vllm_config
    config["lora"] = lora_config
    config["output"]["log_dir"] = log_dir
    config["output"]["result_dir"] = result_dir

    setup_logging(log_dir, log_level)

    logger.info("启动上下文测试")
    logger.info(f"测试模式: {mode}")
    logger.info(f"批量推理批次大小: {batch_size}")
    logger.info(f"Few-shot示例数量: {fewshot_k}")
    if max_samples:
        logger.info(f"样本数量限制: {max_samples}, 抽取方式: {sample_method}")

    # 获取max_model_len配置
    max_model_len = vllm_config.get("max_model_len")
    if max_model_len:
        logger.info(f"模型最大序列长度: {max_model_len}")

    start_time = time.time()

    if mode == "full":
        full_config = config.get("full_test", {})
        if args.models:
            full_config["models"] = args.models
        if args.datasets:
            full_config["datasets"] = args.datasets
        if args.templates:
            full_config["templates"] = args.templates

        run_full_test(
            config=config,
            full_config=full_config,
            batch_size=batch_size,
            max_samples=max_samples,
            sample_method=sample_method,
            fewshot_k=fewshot_k,
            default_k=default_k,
            use_chat_template=use_chat_template,
            max_model_len=max_model_len,
        )
    elif mode == "flexible":
        flexible_config = config.get("flexible_test", {})

        if args.model and args.dataset and args.template:
            flexible_config["scenarios"] = [
                {
                    "name": f"{args.model}_{args.dataset}_{args.template}",
                    "model": args.model,
                    "dataset": args.dataset,
                    "template": args.template,
                }
            ]

        run_flexible_test(
            config=config,
            flexible_config=flexible_config,
            batch_size=batch_size,
            max_samples=max_samples,
            sample_method=sample_method,
            fewshot_k=fewshot_k,
            default_k=default_k,
            use_chat_template=use_chat_template,
            max_model_len=max_model_len,
        )

    elapsed = time.time() - start_time
    logger.info(f"上下文测试完成，总耗时: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
