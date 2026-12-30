"""结果分析模块，负责统计和分析测试结果。"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ResultAnalyzer:
    """结果分析器，负责统计、比较和导出测试结果。"""

    def __init__(self, result_dir: str):
        """
        初始化结果分析器

        Args:
            result_dir: 结果输出根目录
        """
        self.result_dir = result_dir
        os.makedirs(result_dir, exist_ok=True)

    def compute_statistics(self, results: List[dict]) -> dict:
        """
        计算统计指标

        排除被跳过的样本（skipped=True），只统计有效样本的正确率

        Args:
            results: 评估结果列表，每项包含is_correct、skipped等字段

        Returns:
            统计指标字典
        """
        if not results:
            return {
                "total_samples": 0,
                "correct": 0,
                "accuracy": 0.0,
                "skipped_samples": 0,
                "evaluated_samples": 0,
            }

        # 统计跳过的样本数量
        skipped_samples = sum(1 for r in results if r.get("skipped", False))

        # 只统计未跳过的样本
        valid_results = [r for r in results if not r.get("skipped", False)]
        evaluated_samples = len(valid_results)

        if evaluated_samples == 0:
            return {
                "total_samples": len(results),
                "correct": 0,
                "accuracy": 0.0,
                "skipped_samples": skipped_samples,
                "evaluated_samples": 0,
            }

        correct = sum(1 for r in valid_results if r.get("is_correct", False))
        accuracy = correct / evaluated_samples if evaluated_samples > 0 else 0.0

        return {
            "total_samples": len(results),
            "correct": correct,
            "accuracy": round(accuracy, 4),
            "skipped_samples": skipped_samples,
            "evaluated_samples": evaluated_samples,
        }

    def generate_scenario_summary(
        self,
        scenario_info: dict,
        results: List[dict],
        elapsed_seconds: float,
    ) -> dict:
        """
        生成单个场景的摘要

        Args:
            scenario_info: 场景信息（model, dataset, template）
            results: 评估结果列表
            elapsed_seconds: 耗时秒数

        Returns:
            场景摘要字典
        """
        stats = self.compute_statistics(results)
        stats["elapsed_seconds"] = round(elapsed_seconds, 2)

        return {
            "scenario": scenario_info,
            "statistics": stats,
            "samples": results,
        }

    def generate_overall_summary(
        self,
        scenario_summaries: List[dict],
        mode: str,
    ) -> dict:
        """
        生成总体摘要

        Args:
            scenario_summaries: 所有场景摘要列表
            mode: 测试模式（full/flexible）

        Returns:
            总体摘要字典
        """
        scenario_list = []
        for summary in scenario_summaries:
            scenario_info = summary.get("scenario", {})
            stats = summary.get("statistics", {})
            scenario_list.append({
                "name": f"{scenario_info.get('model', '')}_{scenario_info.get('dataset', '')}_{scenario_info.get('template', '')}",
                "model": scenario_info.get("model", ""),
                "dataset": scenario_info.get("dataset", ""),
                "template": scenario_info.get("template", ""),
                "accuracy": stats.get("accuracy", 0.0),
                "total_samples": stats.get("total_samples", 0),
                "correct": stats.get("correct", 0),
                "elapsed_seconds": stats.get("elapsed_seconds", 0.0),
            })

        template_comparison = self.compare_templates(scenario_summaries)

        return {
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "scenarios": scenario_list,
            "template_comparison": template_comparison,
        }

    def compare_templates(self, scenario_summaries: List[dict]) -> dict:
        """
        比较不同模板的效果

        Args:
            scenario_summaries: 所有场景摘要列表

        Returns:
            模板对比结果字典
        """
        template_stats: Dict[str, Dict] = {}

        for summary in scenario_summaries:
            scenario_info = summary.get("scenario", {})
            stats = summary.get("statistics", {})
            template_name = scenario_info.get("template", "unknown")

            if template_name not in template_stats:
                template_stats[template_name] = {
                    "accuracies": [],
                    "total_samples": 0,
                    "total_correct": 0,
                }

            template_stats[template_name]["accuracies"].append(stats.get("accuracy", 0.0))
            template_stats[template_name]["total_samples"] += stats.get("total_samples", 0)
            template_stats[template_name]["total_correct"] += stats.get("correct", 0)

        comparison = {}
        for template_name, data in template_stats.items():
            accs = data["accuracies"]
            avg_acc = sum(accs) / len(accs) if accs else 0.0
            overall_acc = (
                data["total_correct"] / data["total_samples"]
                if data["total_samples"] > 0
                else 0.0
            )
            comparison[template_name] = {
                "avg_accuracy": round(avg_acc, 4),
                "overall_accuracy": round(overall_acc, 4),
                "scenarios_count": len(accs),
                "total_samples": data["total_samples"],
                "total_correct": data["total_correct"],
            }

        return comparison

    def export_results(self, results: List[dict], output_path: str):
        """
        导出结果到JSON文件

        Args:
            results: 结果数据
            output_path: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"结果已导出至: {output_path}")

    def export_statistics(self, statistics: dict, output_path: str):
        """
        导出统计数据到单独的JSON文件

        Args:
            statistics: 统计数据
            output_path: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(statistics, f, indent=2, ensure_ascii=False)
        logger.info(f"统计数据已导出至: {output_path}")

    def export_debug_log(
        self,
        debug_records: List[dict],
        output_path: str,
    ):
        """
        导出调试日志（包含大模型原始输入和输出）

        Args:
            debug_records: 调试记录列表，每项包含prompt和response
            output_path: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(debug_records, f, indent=2, ensure_ascii=False)
        logger.info(f"调试日志已导出至: {output_path}")

    def save_scenario_results(
        self,
        scenario_info: dict,
        results: List[dict],
        statistics: dict,
        debug_records: List[dict],
    ):
        """
        保存单个场景的完整结果

        包含：详细结果、统计摘要、调试日志

        Args:
            scenario_info: 场景信息
            results: 详细结果列表
            statistics: 统计数据
            debug_records: 调试记录列表
        """
        scenario_name = (
            f"{scenario_info.get('model', 'unknown')}_"
            f"{scenario_info.get('dataset', 'unknown')}_"
            f"{scenario_info.get('template', 'unknown')}"
        )
        scenario_dir = os.path.join(self.result_dir, scenario_name)
        os.makedirs(scenario_dir, exist_ok=True)

        self.export_results(results, os.path.join(scenario_dir, "results.json"))
        self.export_statistics(statistics, os.path.join(scenario_dir, "summary.json"))
        self.export_debug_log(debug_records, os.path.join(scenario_dir, "debug_log.json"))

        logger.info(f"场景 '{scenario_name}' 结果已保存至: {scenario_dir}")

    def save_overall_summary(self, overall_summary: dict):
        """
        保存总体摘要

        Args:
            overall_summary: 总体摘要数据
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            self.result_dir, f"overall_summary_{timestamp}.json"
        )
        self.export_statistics(overall_summary, output_path)
