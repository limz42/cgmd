#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指标计算模块：计算准确率、召回率、F1值等评估指标
支持答案对比和DAG结构评估
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def extract_number(text: str) -> Optional[float]:
    """
    从文本中提取数字答案

    Args:
        text: 模型输出文本

    Returns:
        提取的数字，如果未找到则返回None
    """
    if not text:
        return None

    patterns = [
        r'(?:final\s*answer|answer|result)[:\s]*([+-]?\d+(?:\.\d+)?)',
        r'(?:答案是|答案为|答案)[:\s]*([+-]?\d+(?:\.\d+)?)',
        r'\*\*([+-]?\d+(?:\.\d+)?)\*\*',
        r'([+-]?\d+(?:\.\d+)?)(?:\s*$)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1])
            except ValueError:
                continue

    all_numbers = re.findall(r'[+-]?\d+(?:\.\d+)?', text)
    if all_numbers:
        try:
            return float(all_numbers[-1])
        except ValueError:
            pass

    return None


def normalize_answer(answer: Any) -> Optional[str]:
    """
    标准化答案格式

    Args:
        answer: 原始答案（可以是数字、字符串等）

    Returns:
        标准化后的答案字符串
    """
    if answer is None:
        return None

    if isinstance(answer, (int, float)):
        if answer == int(answer):
            return str(int(answer))
        return str(round(answer, 4))

    answer_str = str(answer).strip()
    answer_str = re.sub(r'[^\d\.\-]', '', answer_str)

    try:
        num = float(answer_str)
        if num == int(num):
            return str(int(num))
        return str(round(num, 4))
    except ValueError:
        return answer_str


def compare_answers(
    predicted: Any,
    gold: Any,
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """
    对比预测答案和标准答案

    Args:
        predicted: 预测答案
        gold: 标准答案
        tolerance: 数值容差

    Returns:
        对比结果字典，包含是否匹配、预测值、标准值等
    """
    pred_normalized = normalize_answer(predicted)
    gold_normalized = normalize_answer(gold)

    is_match = False
    if pred_normalized is not None and gold_normalized is not None:
        try:
            pred_num = float(pred_normalized)
            gold_num = float(gold_normalized)
            is_match = abs(pred_num - gold_num) < tolerance
        except ValueError:
            is_match = pred_normalized == gold_normalized

    return {
        "is_match": is_match,
        "predicted": pred_normalized,
        "gold": gold_normalized,
        "predicted_raw": predicted,
        "gold_raw": gold,
    }


def extract_dag_components(dag_text: str) -> List[Tuple[str, str]]:
    """
    从DAG文本中提取因果边

    Args:
        dag_text: DAG文本

    Returns:
        因果边列表，每个元素为 (cause, effect) 元组
    """
    if not dag_text:
        return []

    edges = []

    pattern = r'\[Causes\]:\s*([^[]+)\s*\[Effect\]:\s*([^[]+)'
    matches = re.findall(pattern, dag_text, re.IGNORECASE | re.DOTALL)

    for cause, effect in matches:
        cause = cause.strip()
        effect = effect.strip()
        if cause and effect:
            edges.append((cause, effect))

    return edges


def compare_dags(
    predicted_dag: str,
    gold_dag: str,
) -> Dict[str, Any]:
    """
    对比预测DAG和标准DAG

    Args:
        predicted_dag: 预测的DAG文本
        gold_dag: 标准DAG文本

    Returns:
        对比结果字典，包含精确匹配、边召回率等信息
    """
    pred_edges = set(extract_dag_components(predicted_dag))
    gold_edges = set(extract_dag_components(gold_dag))

    exact_match = pred_edges == gold_edges

    if gold_edges:
        recall = len(pred_edges & gold_edges) / len(gold_edges)
    else:
        recall = 0.0

    if pred_edges:
        precision = len(pred_edges & gold_edges) / len(pred_edges)
    else:
        precision = 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "exact_match": exact_match,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_edges": list(pred_edges),
        "gold_edges": list(gold_edges),
        "correct_edges": list(pred_edges & gold_edges),
        "missing_edges": list(gold_edges - pred_edges),
        "extra_edges": list(pred_edges - gold_edges),
    }


def calculate_metrics(
    results: List[Dict[str, Any]],
    task_type: str = "answer",
) -> Dict[str, Any]:
    """
    计算评估指标

    Args:
        results: 测试结果列表
        task_type: 任务类型，可选 "answer", "dag", "reasoning"

    Returns:
        评估指标字典
    """
    if not results:
        return {
            "total_samples": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    total = len(results)
    correct = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for result in results:
        if task_type == "answer":
            if result.get("answer_comparison", {}).get("is_match", False):
                correct += 1
                true_positives += 1
            else:
                pred = result.get("answer_comparison", {}).get("predicted")
                gold = result.get("answer_comparison", {}).get("gold")
                if pred is not None:
                    false_positives += 1
                if gold is not None:
                    false_negatives += 1

        elif task_type == "dag":
            dag_comp = result.get("dag_comparison", {})
            if dag_comp.get("exact_match", False):
                correct += 1
            true_positives += len(dag_comp.get("correct_edges", []))
            false_positives += len(dag_comp.get("extra_edges", []))
            false_negatives += len(dag_comp.get("missing_edges", []))

        elif task_type == "reasoning":
            if result.get("answer_comparison", {}).get("is_match", False):
                correct += 1
                true_positives += 1

    accuracy = correct / total if total > 0 else 0.0

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "total_samples": total,
        "correct_samples": correct,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def aggregate_metrics(
    all_results: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    汇总多个任务的评估指标

    Args:
        all_results: 各任务的测试结果字典，key为任务名称

    Returns:
        汇总后的评估指标字典
    """
    aggregated = {}

    for task_name, results in all_results.items():
        if task_name == "dag":
            task_type = "dag"
        elif task_name in ["reasoning", "combined"]:
            task_type = "reasoning"
        else:
            task_type = "answer"

        aggregated[task_name] = calculate_metrics(results, task_type)

    total_samples = sum(r.get("total_samples", 0) for r in aggregated.values())
    total_correct = sum(r.get("correct_samples", 0) for r in aggregated.values())

    aggregated["overall"] = {
        "total_samples": total_samples,
        "correct_samples": total_correct,
        "accuracy": total_correct / total_samples if total_samples > 0 else 0.0,
    }

    return aggregated
