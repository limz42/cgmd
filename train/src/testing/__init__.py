#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试功能模块：提供模型训练后的自动测试能力
支持从数据集随机抽取测试样本，执行推理，计算评估指标
"""

from src.testing.evaluator import ModelEvaluator
from src.testing.metrics import calculate_metrics, compare_answers
from src.testing.inference import load_model_for_inference, run_inference

__all__ = [
    "ModelEvaluator",
    "calculate_metrics",
    "compare_answers",
    "load_model_for_inference",
    "run_inference",
]
