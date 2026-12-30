#!/usr/bin/env python3
"""主评估脚本，使用vLLM离线推理评估数据集。"""

import argparse
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.vllm_client import VLLMClient
from src.evaluators import get_evaluator, EVALUATOR_MAP

logger = logging.getLogger(__name__)


def setup_logging(log_dir: str, log_level: str = "INFO") -> logging.Logger:
    """配置日志输出到文件和控制台。"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"eval_{timestamp}.log")

    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))

    fh = logging.FileHandler(log_file)
    fh.setLevel(getattr(logging, log_level.upper()))
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper()))
    ch.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(ch)

    return logger


def load_config(config_path: str) -> dict:
    """加载YAML配置文件。"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_dataset(data_path: str) -> list:
    """加载JSON数据集文件。"""
    with open(data_path, "r") as f:
        return json.load(f)


def save_results(results: list, result_path: str):
    """保存评估结果到JSON文件。"""
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def save_checkpoint(
    results: list,
    checkpoint_dir: str,
    processed_count: int,
):
    """保存中间结果检查点。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        "processed_count": processed_count,
        "results": results,
        "timestamp": datetime.now().isoformat(),
    }
    save_path = os.path.join(checkpoint_dir, f"checkpoint_{processed_count}.json")
    save_results([checkpoint], save_path)
    logger.info(f"检查点已保存，处理样本数: {processed_count}: {save_path}")


def compute_accuracy(results: list) -> float:
    """计算准确率。"""
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.get("is_correct", False))
    return correct / len(results)


def get_template_name(template_path: Optional[str]) -> str:
    """从模板路径中提取模板名称（去掉路径和扩展名）。"""
    if not template_path:
        return "default"
    template_name = os.path.basename(template_path)
    if "." in template_name:
        template_name = os.path.splitext(template_name)[0]
    return template_name


def evaluate_dataset(
    dataset_name: str,
    dataset: list,
    client: VLLMClient,
    batch_size: int,
    result_dir: str,
    model_name: str,
    template_path: Optional[str] = None,
    compute_dag_metrics: bool = True,
) -> dict:
    """
    评估单个数据集，使用批量推理方式
    
    Args:
        dataset_name: 数据集文件名
        dataset: 数据集样本列表
        client: VLLM客户端实例
        batch_size: 批处理大小（用于推理和保存检查点）
        result_dir: 结果保存目录
        model_name: 模型名称
        template_path: 模板文件路径
        
    Returns:
        评估结果摘要
    """
    logger.info(f"开始评估 {dataset_name} ({len(dataset)} 个样本)")
    logger.info(f"批量推理批次大小: {batch_size}")

    dataset_base_name = dataset_name.replace('.json', '')
    template_name = get_template_name(template_path)
    
    dataset_result_dir = os.path.join(result_dir, dataset_base_name, model_name, template_name)
    checkpoint_dir = os.path.join(dataset_result_dir, "checkpoints")
    final_dir = os.path.join(dataset_result_dir, "final")
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)
    
    logger.info(f"结果目录结构: {dataset_result_dir}")
    logger.info(f"  - 检查点目录: {checkpoint_dir}")
    logger.info(f"  - 最终结果目录: {final_dir}")

    evaluator = get_evaluator(dataset_name, client, template_path=template_path)
    results = []
    start_time = time.time()

    for i in range(0, len(dataset), batch_size):
        batch_samples = dataset[i:i + batch_size]
        batch_indices = list(range(i, min(i + batch_size, len(dataset))))
        
        logger.info(f"[{dataset_name}] 处理批次 {i // batch_size + 1}/{(len(dataset) + batch_size - 1) // batch_size} (样本 {i + 1}-{min(i + batch_size, len(dataset))})")
        
        batch_results = evaluator.evaluate_batch(batch_samples)
        
        for idx, result in zip(batch_indices, batch_results):
            result["sample_index"] = idx
            results.append(result)
        
        current_accuracy = compute_accuracy(results)
        logger.info(
            f"[{dataset_name}] 检查点 {min(i + batch_size, len(dataset))}/{len(dataset)} - "
            f"当前准确率: {current_accuracy:.4f} ({sum(1 for r in results if r['is_correct'])}/{len(results)})"
        )
        save_checkpoint(
            results,
            checkpoint_dir,
            min(i + batch_size, len(dataset)),
        )

    elapsed = time.time() - start_time
    accuracy = compute_accuracy(results)
    correct_count = sum(1 for r in results if r.get("is_correct", False))

    logger.info(
        f"[{dataset_name}] 评估完成，耗时 {elapsed:.2f}s - "
        f"准确率: {accuracy:.4f} ({correct_count}/{len(dataset)})"
    )

    final_result_path = os.path.join(final_dir, "results.json")
    summary = {
        "dataset": dataset_name,
        "total_samples": len(dataset),
        "correct": correct_count,
        "accuracy": accuracy,
        "elapsed_seconds": elapsed,
        "results": results,
    }
    save_results([summary], final_result_path)
    logger.info(f"[{dataset_name}] 最终结果已保存至 {final_result_path}")

    # 结构指标：DAG 解析率 / 无环率 / 平均边数，以及（有 gold DAG 时的）
    # 边级 P/R/F1 与节点覆盖率。论文在 DAG effectiveness 分析中报告这些指标。
    if compute_dag_metrics:
        try:
            from src.metrics.dag_metrics import aggregate, gold_dag_for_sample

            gold_dags = [gold_dag_for_sample(s) for s in dataset]
            if not any(gold_dags):
                gold_dags = None  # 数据集无 gold 图时只报预测侧结构指标
            dag_agg = aggregate(results, gold_dags)
            summary["dag_metrics"] = dag_agg["metrics"]
            for r, m in zip(results, dag_agg["per_sample"]):
                r.update({f"_{k}": v for k, v in m.items()})
            dag_metrics_path = os.path.join(final_dir, "dag_metrics.json")
            with open(dag_metrics_path, "w", encoding="utf-8") as f:
                json.dump({
                    "dataset": dataset_name,
                    "results_path": final_result_path,
                    "accuracy": accuracy,
                    "total_samples": len(dataset),
                    **dag_agg["metrics"],
                }, f, indent=2, ensure_ascii=False)
            # 结构指标回写进 results.json
            save_results([summary], final_result_path)
            logger.info(
                f"[{dataset_name}] DAG 指标: parse={dag_agg['metrics']['dag_parse_rate']:.4f} "
                f"acyclic={dag_agg['metrics']['dag_acyclic_rate']:.4f} "
                f"avg_edges={dag_agg['metrics']['dag_avg_edges']:.2f} -> {dag_metrics_path}"
            )
        except Exception as e:  # 指标不应影响主评估结果
            logger.warning(f"[{dataset_name}] DAG 指标计算失败（已跳过）: {e}")

    return summary


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="使用vLLM离线推理评估数据集")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--model-base-path",
        type=str,
        default=None,
        help="模型存储基础路径",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="模型名称",
    )
    parser.add_argument(
        "--use-lora",
        action="store_true",
        default=None,
        help="使用LoRA适配器",
    )
    parser.add_argument(
        "--no-lora",
        action="store_true",
        default=None,
        help="禁用LoRA适配器",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="LoRA适配器路径",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="要评估的数据集文件列表",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="批量推理批次大小（同时用于保存检查点间隔）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="采样温度",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="最大生成token数",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="张量并行大小",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="GPU内存利用率",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="禁用vLLM CUDA graph（省显存，适配拥塞GPU）",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="模板文件路径或模板名称",
    )
    parser.add_argument(
        "--grammar",
        type=str,
        default=None,
        help="BNF语法文件路径，用于结构化输出",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="每个数据集的最大样本数量（用于快速测试，为空或0表示不限制）",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="模型最大上下文长度",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子，用于max-samples抽样",
    )
    parser.add_argument(
        "--dag-metrics",
        dest="dag_metrics",
        action="store_true",
        default=None,
        help="计算 DAG 结构指标（解析率/无环率/边数与 gold 的 P/R/F1/节点覆盖率）",
    )
    parser.add_argument(
        "--no-dag-metrics",
        dest="dag_metrics",
        action="store_false",
        help="跳过 DAG 结构指标计算",
    )
    return parser.parse_args()


def main():
    """主入口函数。"""
    args = parse_args()

    config = load_config(args.config)

    vllm_config = config.get("vllm", {})
    lora_config = config.get("lora", {})
    eval_config = config.get("eval", {})
    datasets_config = config.get("datasets", [])
    prompt_config = config.get("prompt", {})

    model_base_path = args.model_base_path or os.environ.get("DDST_MODEL_ROOT") or vllm_config.get("model_base_path")
    model_name = args.model_name or vllm_config.get("model_name")
    if not model_base_path or not model_name:
        raise ValueError("必须指定模型基础路径和模型名 (--model-base-path, --model-name 或在配置文件中设置)")
    model_path = os.path.join(model_base_path, model_name)

    temperature = args.temperature if args.temperature is not None else vllm_config.get("temperature", 0.0)
    max_tokens = args.max_tokens if args.max_tokens is not None else vllm_config.get("max_tokens", 2048)
    top_p = vllm_config.get("top_p", 1.0)
    top_k = vllm_config.get("top_k", -1)
    stop = vllm_config.get("stop", None)
    answer_stop_patterns = vllm_config.get("answer_stop_patterns", None)
    tensor_parallel_size = args.tensor_parallel_size or vllm_config.get("tensor_parallel_size", 1)
    gpu_memory_utilization = args.gpu_memory_utilization or vllm_config.get("gpu_memory_utilization", 0.9)
    max_loras = vllm_config.get("max_loras", 1)
    max_lora_rank = vllm_config.get("max_lora_rank", 16)
    dtype = vllm_config.get("dtype", "auto")
    trust_remote_code = vllm_config.get("trust_remote_code", False)
    max_model_len = args.max_model_len if args.max_model_len is not None else vllm_config.get("max_model_len")
    attention_backend = (
        os.environ.get("DDST_VLLM_ATTENTION_BACKEND")
        or vllm_config.get("attention_backend")
        or "TRITON_ATTN"
    )

    if args.no_lora:
        use_lora = False
    elif args.use_lora:
        use_lora = True
    else:
        use_lora = lora_config.get("use_lora", True)

    lora_path = args.lora_path or lora_config.get("lora_path")

    batch_size = args.batch_size or vllm_config.get("inference_batch_size", 16)
    max_samples = args.max_samples if args.max_samples is not None else eval_config.get("max_samples")
    seed = args.seed if args.seed is not None else eval_config.get("seed", 42)
    data_dir = eval_config.get("data_dir", "data")
    log_dir = eval_config.get("log_dir", "logs")
    result_dir = eval_config.get("result_dir", "results")
    log_level = args.log_level or eval_config.get("log_level", "INFO")

    template_path = args.template or prompt_config.get("default_template", "generation_template.txt")
    grammar_path = args.grammar or prompt_config.get("grammar_path")
    if args.dag_metrics is not None:
        compute_dag_metrics = args.dag_metrics
    else:
        compute_dag_metrics = eval_config.get("dag_metrics", True)

    datasets = args.datasets or datasets_config

    setup_logging(log_dir, log_level)
    logger.info("启动评估流程")
    logger.info(f"模型路径: {model_path}")
    logger.info(f"使用LoRA: {use_lora}")
    if use_lora:
        logger.info(f"LoRA路径: {lora_path}")
    logger.info(f"模板路径: {template_path}")
    if grammar_path:
        logger.info(f"语法文件路径: {grammar_path}")
    logger.info(f"张量并行大小: {tensor_parallel_size}")
    logger.info(f"GPU内存利用率: {gpu_memory_utilization}")
    logger.info(f"批量推理批次大小: {batch_size}")

    client = VLLMClient(
        model_path=model_path,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_k=top_k,
        stop=stop,
        use_lora=use_lora,
        lora_path=lora_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_loras=max_loras,
        max_lora_rank=max_lora_rank,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        max_model_len=max_model_len,
        grammar_path=grammar_path,
        answer_stop_patterns=answer_stop_patterns,
        enforce_eager=args.enforce_eager,
        attention_backend=attention_backend,
    )

    all_summaries = []
    for dataset_name in datasets:
        data_path = os.path.join(data_dir, dataset_name)
        if not os.path.exists(data_path):
            logger.error(f"数据集文件不存在: {data_path}")
            continue

        logger.info(f"加载数据集: {dataset_name}")
        dataset = load_dataset(data_path)
        logger.info(f"已加载 {len(dataset)} 个样本，来自 {dataset_name}")

        if max_samples and max_samples > 0:
            if len(dataset) > max_samples:
                rng = random.Random(seed)
                dataset = rng.sample(dataset, max_samples)
                logger.info(f"样本数量已随机抽样限制为: {max_samples}, seed={seed}")
            else:
                logger.info(f"样本数量 {len(dataset)} 未超过上限 {max_samples}，使用全部样本")

        summary = evaluate_dataset(
            dataset_name=dataset_name,
            dataset=dataset,
            client=client,
            batch_size=batch_size,
            result_dir=result_dir,
            model_name=model_name,
            template_path=template_path,
            compute_dag_metrics=compute_dag_metrics,
        )
        all_summaries.append(summary)

    logger.info("=" * 60)
    logger.info("评估摘要")
    logger.info("=" * 60)
    for summary in all_summaries:
        logger.info(
            f"{summary['dataset']}: "
            f"准确率={summary['accuracy']:.4f} "
            f"({summary['correct']}/{summary['total_samples']}) "
            f"耗时={summary['elapsed_seconds']:.2f}s"
        )
        dm = summary.get("dag_metrics")
        if dm:
            logger.info(
                f"  DAG: parse={dm['dag_parse_rate']:.4f} acyclic={dm['dag_acyclic_rate']:.4f} "
                f"edges={dm['dag_avg_edges']:.2f}"
                + (f" edge_f1={dm['dag_edge_f1']:.4f} coverage={dm['dag_node_coverage']:.4f}"
                   if 'dag_edge_f1' in dm else "")
            )

    overall_summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "model_path": model_path,
            "use_lora": use_lora,
            "lora_path": lora_path if use_lora else None,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "template_path": template_path,
            "dag_metrics": compute_dag_metrics,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
        },
        "datasets": all_summaries,
    }
    overall_path = os.path.join(result_dir, f"overall_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    save_results([overall_summary], overall_path)
    logger.info(f"总体摘要已保存至 {overall_path}")


if __name__ == "__main__":
    main()
