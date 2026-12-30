#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估器模块：完整的模型评估流程
支持从数据集抽样、模型推理、指标计算、结果保存
"""

import json
import logging
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.testing.metrics import (
    aggregate_metrics,
    calculate_metrics,
    compare_answers,
    compare_dags,
    extract_number,
)
from src.testing.inference import (
    load_model_for_inference,
    load_prompt_template,
    run_multi_task_inference,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    模型评估器：执行完整的模型评估流程
    """

    def __init__(
        self,
        base_model_path: str,
        adapter_path: str,
        test_samples: int = 20,
        test_seed: int = 42,
        load_in_4bit: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        batch_size: int = 16,
        output_dir: str = "test_results",
        debug_log_dir: str = "logs/debug",
        save_raw_responses: bool = True,
    ):
        """
        初始化评估器

        Args:
            base_model_path: 基础模型路径
            adapter_path: 适配器路径
            test_samples: 测试样本数量
            test_seed: 随机种子
            load_in_4bit: 是否使用4bit量化
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top_p参数
            batch_size: 批次大小
            output_dir: 输出目录
            debug_log_dir: 调试日志目录
            save_raw_responses: 是否保存原始回复
        """
        self.base_model_path = base_model_path
        self.adapter_path = adapter_path
        self.test_samples = test_samples
        self.test_seed = test_seed
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = batch_size
        self.output_dir = output_dir
        self.debug_log_dir = debug_log_dir
        self.save_raw_responses = save_raw_responses

        self.model = None
        self.tokenizer = None

    def load_model(self) -> None:
        """加载模型和适配器"""
        self.model, self.tokenizer = load_model_for_inference(
            base_model_path=self.base_model_path,
            adapter_path=self.adapter_path,
            load_in_4bit=self.load_in_4bit,
        )

    def sample_test_data(
        self,
        data_file: str,
    ) -> List[Dict[str, Any]]:
        """
        从数据集随机抽取测试样本

        Args:
            data_file: 数据文件路径

        Returns:
            测试样本列表
        """
        logger.info(f"从数据集抽取测试样本: {data_file}")

        with open(data_file, "r", encoding="utf-8") as f:
            all_data = json.load(f)

        logger.info(f"数据集总样本数: {len(all_data)}")

        rng = random.Random(self.test_seed)
        sample_count = min(self.test_samples, len(all_data))
        test_data = rng.sample(all_data, sample_count)

        logger.info(f"抽取测试样本数: {len(test_data)}")
        return test_data

    def load_prompt_templates(
        self,
        prompt_dir: str,
    ) -> Dict[str, str]:
        """
        加载提示词模板

        Args:
            prompt_dir: 提示词目录

        Returns:
            提示词模板字典
        """
        prompt_dir = Path(prompt_dir)
        templates = {}

        dag_prompt_path = prompt_dir / "user" / "dag_prompt.md"
        if dag_prompt_path.exists():
            templates["dag"] = load_prompt_template(str(dag_prompt_path))

        reasoning_prompt_path = prompt_dir / "user" / "dag_reasoning_prompt.md"
        if reasoning_prompt_path.exists():
            templates["reasoning"] = load_prompt_template(str(reasoning_prompt_path))

        combined_prompt_path = prompt_dir / "user" / "combined_prompt.md"
        if combined_prompt_path.exists():
            templates["combined"] = load_prompt_template(str(combined_prompt_path))

        logger.info(f"加载提示词模板: {list(templates.keys())}")
        return templates

    def evaluate_results(
        self,
        inference_results: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """
        评估推理结果，计算指标

        Args:
            inference_results: 各任务的推理结果

        Returns:
            评估结果字典
        """
        evaluated_results = {}

        for task_name, results in inference_results.items():
            task_evaluated = []

            for result in results:
                evaluated = dict(result)

                if task_name == "dag":
                    dag_comparison = compare_dags(
                        predicted_dag=result["model_output"],
                        gold_dag=result["gold_dag"],
                    )
                    evaluated["dag_comparison"] = dag_comparison

                else:
                    predicted_answer = extract_number(result["model_output"])
                    answer_comparison = compare_answers(
                        predicted=predicted_answer,
                        gold=result["gold_answer"],
                    )
                    evaluated["answer_comparison"] = answer_comparison

                task_evaluated.append(evaluated)

            evaluated_results[task_name] = task_evaluated

        metrics = aggregate_metrics(evaluated_results)

        return {
            "results": evaluated_results,
            "metrics": metrics,
        }

    def save_results(
        self,
        evaluation_results: Dict[str, Any],
        model_name: str,
        dataset_name: str,
    ) -> Dict[str, str]:
        """
        保存评估结果

        Args:
            evaluation_results: 评估结果
            model_name: 模型名称
            dataset_name: 数据集名称

        Returns:
            保存的文件路径字典
        """
        output_dir = Path(self.output_dir) / model_name / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        saved_files = {}

        metrics_file = output_dir / f"test_metrics_{timestamp}.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(evaluation_results["metrics"], f, ensure_ascii=False, indent=2)
        saved_files["metrics"] = str(metrics_file)
        logger.info(f"评估指标已保存: {metrics_file}")

        if self.save_raw_responses:
            for task_name, results in evaluation_results["results"].items():
                results_file = output_dir / f"test_results_{task_name}_{timestamp}.json"
                with open(results_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                saved_files[f"results_{task_name}"] = str(results_file)
                logger.info(f"{task_name}任务结果已保存: {results_file}")

        summary_file = output_dir / f"test_summary_{timestamp}.json"
        summary = {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "test_samples": self.test_samples,
            "test_seed": self.test_seed,
            "timestamp": timestamp,
            "metrics": evaluation_results["metrics"],
            "files": saved_files,
        }
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        saved_files["summary"] = str(summary_file)
        logger.info(f"测试摘要已保存: {summary_file}")

        return saved_files

    def run_evaluation(
        self,
        data_file: str,
        prompt_dir: str,
        model_name: str = "unknown",
        dataset_name: str = "unknown",
    ) -> Dict[str, Any]:
        """
        执行完整的评估流程

        Args:
            data_file: 数据文件路径
            prompt_dir: 提示词目录
            model_name: 模型名称
            dataset_name: 数据集名称

        Returns:
            评估结果字典
        """
        total_start = time.time()
        logger.info("=" * 60)
        logger.info("开始模型评估")
        logger.info(f"模型: {model_name}")
        logger.info(f"数据集: {dataset_name}")
        logger.info(f"测试样本数: {self.test_samples}")
        logger.info("=" * 60)

        if self.model is None:
            step_start = time.time()
            self.load_model()
            logger.info(f"[测试耗时] 加载模型耗时: {time.time() - step_start:.2f}秒")

        step_start = time.time()
        test_data = self.sample_test_data(data_file)
        logger.info(f"[测试耗时] 抽取测试样本耗时: {time.time() - step_start:.2f}秒")

        step_start = time.time()
        prompt_templates = self.load_prompt_templates(prompt_dir)
        logger.info(f"[测试耗时] 加载提示词模板耗时: {time.time() - step_start:.2f}秒")

        task_output_dir = Path(self.output_dir) / model_name / dataset_name
        task_debug_dir = Path(self.debug_log_dir) / model_name / dataset_name

        step_start = time.time()
        inference_results = run_multi_task_inference(
            model=self.model,
            tokenizer=self.tokenizer,
            test_samples=test_data,
            prompt_templates=prompt_templates,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            batch_size=self.batch_size,
            output_dir=str(task_output_dir),
            debug_log_dir=str(task_debug_dir),
        )
        logger.info(f"[测试耗时] 多任务推理耗时: {time.time() - step_start:.2f}秒")

        step_start = time.time()
        evaluation_results = self.evaluate_results(inference_results)
        logger.info(f"[测试耗时] 评估结果耗时: {time.time() - step_start:.2f}秒")

        step_start = time.time()
        saved_files = self.save_results(
            evaluation_results,
            model_name,
            dataset_name,
        )
        logger.info(f"[测试耗时] 保存结果耗时: {time.time() - step_start:.2f}秒")

        logger.info("=" * 60)
        logger.info("评估完成")
        logger.info(f"整体准确率: {evaluation_results['metrics']['overall']['accuracy']:.4f}")
        for task_name, task_metrics in evaluation_results["metrics"].items():
            if task_name != "overall":
                logger.info(f"{task_name}任务 - 准确率: {task_metrics['accuracy']:.4f}, F1: {task_metrics['f1']:.4f}")
        logger.info(f"[测试耗时] 总评估耗时: {time.time() - total_start:.2f}秒")
        logger.info("=" * 60)

        return {
            "metrics": evaluation_results["metrics"],
            "saved_files": saved_files,
        }


def run_test_after_training(
    config: Dict[str, Any],
    model_name: str,
    dataset_name: str,
) -> Optional[Dict[str, Any]]:
    """
    训练后自动执行测试

    Args:
        config: 配置字典
        model_name: 模型名称
        dataset_name: 数据集名称

    Returns:
        测试结果字典，如果测试未启用则返回None
    """
    test_config = config.get("testing", {})

    if not test_config.get("enabled", False):
        logger.info("测试功能未启用，跳过自动测试")
        return None

    base_model_path = config["model"]["model_name"]
    adapter_path = os.path.join(config["output"]["output_dir"], "final")
    data_file = config["data"]["input_file"]
    prompt_dir = str(Path(__file__).parent.parent.parent / "prompts")

    evaluator = ModelEvaluator(
        base_model_path=base_model_path,
        adapter_path=adapter_path,
        test_samples=test_config.get("test_samples", 20),
        test_seed=test_config.get("test_seed", 42),
        load_in_4bit=config["model"].get("load_in_4bit", True),
        max_new_tokens=test_config.get("max_new_tokens", 512),
        temperature=test_config.get("temperature", 0.7),
        top_p=test_config.get("top_p", 0.9),
        batch_size=config["data"].get("batch_save_size", 16),
        output_dir=test_config.get("output_dir", "test_results"),
        debug_log_dir=config["output"].get("debug_log_dir", "logs/debug"),
        save_raw_responses=test_config.get("save_raw_responses", True),
    )

    return evaluator.run_evaluation(
        data_file=data_file,
        prompt_dir=prompt_dir,
        model_name=model_name,
        dataset_name=dataset_name,
    )
