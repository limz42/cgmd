#!/usr/bin/env python3
"""正确率重新计算脚本，仅提取答案并更新正确率，不重新生成模型输出。"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluators import (
    ANLIEvaluator,
    ARCEvaluator,
    CSQAEvaluator,
    DateEvaluator,
    GSM8KEvaluator,
    MATHEvaluator,
    SQAEvaluator,
)

DEFAULT_RESULT_DIR = str(PROJECT_ROOT / "context_test" / "results")
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "context_test" / "recalculated")
DEFAULT_FORMAT_DIR = str(PROJECT_ROOT / "context_test" / "format")

logger = logging.getLogger(__name__)

DATASET_EVALUATOR_MAP = {
    "ANLI": ANLIEvaluator,
    "ARC": ARCEvaluator,
    "CSQA": CSQAEvaluator,
    "Date": DateEvaluator,
    "GSM8K": GSM8KEvaluator,
    "MATH": MATHEvaluator,
    "SQA": SQAEvaluator,
}

DATASETS_ORDER = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "TabMWP", "ANLI", "Date"]

METHOD_MAPPING = {
    "zero_shot": "zero_shot",
    "reasoning_few_shot": "reasoning",
    "zero_shot_with_causal_graph": "zero_dag",
}

METHOD_ORDER = ["zero_shot", "reasoning", "zero_dag"]


class DummyClient:
    """虚拟客户端，用于评估器初始化（不实际调用模型）。"""

    def generate(self, prompt: str) -> str:
        raise NotImplementedError("DummyClient 不支持生成操作")

    def generate_batch(self, prompts: List[str]) -> List[str]:
        raise NotImplementedError("DummyClient 不支持批量生成操作")


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """配置日志输出。"""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper()))
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root_logger.addHandler(ch)

    return root_logger


def get_evaluator(dataset_name: str):
    """获取数据集对应的评估器实例。"""
    evaluator_class = DATASET_EVALUATOR_MAP.get(dataset_name)
    if evaluator_class is None:
        raise ValueError(f"未找到数据集对应的评估器: {dataset_name}")
    return evaluator_class(DummyClient())


def extract_and_evaluate(
    evaluator,
    response: str,
    sample: dict,
    gold: str,
) -> Dict:
    """提取答案并评估正确性。"""
    try:
        predicted = evaluator.extract_answer(response, sample)
        is_correct = evaluator.evaluate_answer(predicted, gold)
        return {
            "predicted": predicted,
            "is_correct": is_correct,
            "error": None,
        }
    except Exception as e:
        logger.error(f"答案提取失败: {e}")
        return {
            "predicted": "",
            "is_correct": False,
            "error": str(e),
        }


def compute_statistics(results: List[dict]) -> dict:
    """计算统计指标。"""
    if not results:
        return {
            "total_samples": 0,
            "correct": 0,
            "accuracy": 0.0,
        }

    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct", False))
    accuracy = correct / total if total > 0 else 0.0

    return {
        "total_samples": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
    }


def process_results_file(
    results_path: str,
    output_path: str,
    dataset_name: str,
) -> dict:
    """处理单个结果文件，重新计算正确率。"""
    logger.info(f"处理结果文件: {results_path}")

    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    evaluator = get_evaluator(dataset_name)

    updated_results = []
    for result in results:
        response = result.get("response", "")
        gold = result.get("gold", "")
        sample = {"question": result.get("question", "")}

        eval_result = extract_and_evaluate(evaluator, response, sample, gold)

        updated_result = dict(result)
        updated_result["predicted"] = eval_result["predicted"]
        updated_result["is_correct"] = eval_result["is_correct"]
        if eval_result["error"]:
            updated_result["extract_error"] = eval_result["error"]

        updated_results.append(updated_result)

    statistics = compute_statistics(updated_results)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(updated_results, f, indent=2, ensure_ascii=False)

    summary_path = os.path.join(os.path.dirname(output_path), "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(statistics, f, indent=2, ensure_ascii=False)

    logger.info(
        f"结果已更新: {output_path} - "
        f"准确率: {statistics['accuracy']:.4f} "
        f"({statistics['correct']}/{statistics['total_samples']})"
    )

    return statistics


def process_scenario_dir(
    scenario_dir: str,
    output_dir: str,
) -> Optional[dict]:
    """处理单个场景目录。"""
    scenario_name = os.path.basename(scenario_dir)
    parts = scenario_name.split("_")

    if len(parts) < 3:
        logger.warning(f"无法解析场景名称: {scenario_name}")
        return None

    model_name = parts[0]
    dataset_name = parts[1]
    template_name = "_".join(parts[2:])

    results_path = os.path.join(scenario_dir, "results.json")
    if not os.path.exists(results_path):
        logger.warning(f"结果文件不存在: {results_path}")
        return None

    output_scenario_dir = os.path.join(output_dir, scenario_name)
    output_path = os.path.join(output_scenario_dir, "results.json")

    statistics = process_results_file(results_path, output_path, dataset_name)

    return {
        "scenario": scenario_name,
        "model": model_name,
        "dataset": dataset_name,
        "template": template_name,
        "statistics": statistics,
    }


def process_result_dir(
    result_dir: str,
    output_dir: str,
    scenarios: Optional[List[str]] = None,
) -> dict:
    """处理结果目录下的所有场景。"""
    if not os.path.exists(result_dir):
        logger.error(f"结果目录不存在: {result_dir}")
        return {}

    scenario_dirs = []
    for item in os.listdir(result_dir):
        item_path = os.path.join(result_dir, item)
        if os.path.isdir(item_path) and not item.startswith("overall"):
            if scenarios and item not in scenarios:
                continue
            scenario_dirs.append(item_path)

    if not scenario_dirs:
        logger.warning(f"未找到场景目录: {result_dir}")
        return {}

    logger.info(f"找到 {len(scenario_dirs)} 个场景目录")

    all_summaries = []
    for scenario_dir in scenario_dirs:
        summary = process_scenario_dir(scenario_dir, output_dir)
        if summary:
            all_summaries.append(summary)

    overall = {
        "timestamp": datetime.now().isoformat(),
        "result_dir": result_dir,
        "output_dir": output_dir,
        "scenarios": all_summaries,
    }

    overall_path = os.path.join(output_dir, "overall_summary.json")
    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    logger.info(f"总体摘要已保存: {overall_path}")

    return overall


def generate_accuracy_table(summaries: List[dict]) -> str:
    """生成准确率表格，格式与 accuracy_table_*.txt 一致。"""
    results = defaultdict(lambda: defaultdict(dict))

    for summary in summaries:
        model = summary.get("model", "")
        template = summary.get("template", "")
        dataset = summary.get("dataset", "")
        stats = summary.get("statistics", {})
        accuracy = stats.get("accuracy", 0.0) * 100

        display_method = METHOD_MAPPING.get(template, template)
        results[model][display_method][dataset] = accuracy

    lines = []
    for model in sorted(results.keys()):
        model_results = results[model]

        header = f"{model}".ljust(15)
        for dataset in DATASETS_ORDER:
            header += f"\t{dataset}"
        lines.append(header)

        for method in METHOD_ORDER:
            if method not in model_results:
                continue

            method_data = model_results[method]
            row = f"{method}".ljust(15)

            for dataset in DATASETS_ORDER:
                accuracy = method_data.get(dataset)
                if accuracy is not None:
                    row += f"\t{accuracy:.2f}"
                else:
                    row += f"\t-"

            lines.append(row)

        lines.append("")

    return "\n".join(lines)


def save_format_output(
    summaries: List[dict],
    format_dir: str,
) -> None:
    """保存表格和 JSON 格式的结果到 format 目录。"""
    os.makedirs(format_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    table_content = generate_accuracy_table(summaries)
    table_path = os.path.join(format_dir, f"accuracy_table_{timestamp}.txt")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_content)
    logger.info(f"表格已保存到: {table_path}")

    results = defaultdict(lambda: defaultdict(dict))
    for summary in summaries:
        model = summary.get("model", "")
        template = summary.get("template", "")
        dataset = summary.get("dataset", "")
        stats = summary.get("statistics", {})
        accuracy = stats.get("accuracy", 0.0) * 100

        display_method = METHOD_MAPPING.get(template, template)
        results[model][display_method][dataset] = accuracy

    json_data = {
        "timestamp": datetime.now().isoformat(),
        "results": {model: dict(methods) for model, methods in results.items()},
    }
    json_path = os.path.join(format_dir, f"accuracy_data_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON 数据已保存到: {json_path}")


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="重新计算正确率，仅提取答案并更新，不重新生成模型输出"
    )

    parser.add_argument(
        "--result-dir",
        type=str,
        default=DEFAULT_RESULT_DIR,
        help="原始结果目录路径",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="更新后的结果输出目录",
    )
    parser.add_argument(
        "--format-dir",
        type=str,
        default=DEFAULT_FORMAT_DIR,
        help="表格格式输出目录",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=None,
        help="指定处理的场景名称列表（可选）",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="直接更新原结果文件（不创建新目录）",
    )
    parser.add_argument(
        "--only-format",
        action="store_true",
        help="仅生成表格格式输出，不保存详细结果",
    )

    return parser.parse_args()


def main():
    """主入口函数。"""
    args = parse_args()

    setup_logging(args.log_level)

    logger.info("启动正确率重新计算")
    logger.info(f"原始结果目录: {args.result_dir}")

    output_dir = args.output_dir
    if args.in_place:
        output_dir = args.result_dir
        logger.info("模式: 直接更新原结果文件")
    elif args.only_format:
        output_dir = None
        logger.info("模式: 仅生成表格格式输出")
    else:
        logger.info(f"输出目录: {output_dir}")

    if args.scenarios:
        logger.info(f"指定场景: {args.scenarios}")

    overall = process_result_dir(
        args.result_dir,
        output_dir if output_dir else args.result_dir,
        args.scenarios,
    )

    if overall and overall.get("scenarios"):
        summaries = overall["scenarios"]

        logger.info("\n" + "=" * 60)
        logger.info("重新计算结果摘要")
        logger.info("=" * 60)

        for summary in summaries:
            stats = summary.get("statistics", {})
            logger.info(
                f"  {summary['scenario']}: "
                f"准确率={stats.get('accuracy', 0.0):.4f} "
                f"({stats.get('correct', 0)}/{stats.get('total_samples', 0)})"
            )

        logger.info("=" * 60)

        logger.info("\n准确率表格:")
        logger.info(generate_accuracy_table(summaries))

        save_format_output(summaries, args.format_dir)

    logger.info("正确率重新计算完成")


if __name__ == "__main__":
    main()