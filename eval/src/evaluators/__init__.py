"""Evaluators package."""

from typing import Optional

from src.evaluators.base import BaseEvaluator, extract_final_answer
from src.evaluators.anli import ANLIEvaluator
from src.evaluators.arc import ARCEvaluator
from src.evaluators.boolq import BoolQEvaluator
from src.evaluators.csqa import CSQAEvaluator
from src.evaluators.date import DateEvaluator
from src.evaluators.esnli import ESNLIEvaluator
from src.evaluators.gsm8k import GSM8KEvaluator
from src.evaluators.gsm8k_r import GSM8KREvaluator
from src.evaluators.math import MATHEvaluator
from src.evaluators.obqa import OBQAEvaluator
from src.evaluators.sqa import SQAEvaluator
from src.evaluators.tabmwp import TabMWPEvaluator

# Mapping from dataset file name to evaluator class.
# 前 7 个是论文 Table 1 的主评测集；最后 4 个是 Table 3 的泛化评测集。
EVALUATOR_MAP = {
    # Table 1: main benchmarks
    "ANLI_test.json": ANLIEvaluator,
    "ARC_test.json": ARCEvaluator,
    "CSQA_test.json": CSQAEvaluator,
    "Date_test.json": DateEvaluator,
    "GSM8K_test.json": GSM8KEvaluator,
    "MATH_test.json": MATHEvaluator,
    "SQA_test.json": SQAEvaluator,
    # Extra in-repo variants
    "MATH_train_selfeval.json": MATHEvaluator,
    "MATH_selfdistill_small_test.json": MATHEvaluator,
    "TabMWP_test.json": TabMWPEvaluator,
    # Table 3: generalization benchmarks
    "BoolQ_test.json": BoolQEvaluator,
    "OBQA_test.json": OBQAEvaluator,
    "eSNLI_test.json": ESNLIEvaluator,
    "GSM8K_R_test.json": GSM8KREvaluator,
}

# Mapping from dataset file name to fewshot dataset name
FEWSHOT_MAP = {
    "ANLI_test.json": "ANLI",
    "ARC_test.json": "ARC",
    "CSQA_test.json": "CSQA",
    "Date_test.json": "Date",
    "GSM8K_test.json": "GSM8K",
    "MATH_test.json": "MATH",
    "MATH_train_selfeval.json": "MATH",
    "MATH_selfdistill_small_test.json": "MATH",
    "SQA_test.json": "SQA",
    "TabMWP_test.json": "TabMWP",
    "BoolQ_test.json": "BoolQ",
    "OBQA_test.json": "OBQA",
    "eSNLI_test.json": "ANLI",      # e-SNLI 与 ANLI 同为 3 分类 NLI，复用示例
    "GSM8K_R_test.json": "GSM8K",   # 数值答案格式一致，复用示例
}

# 论文 Table 1 / Table 3 的数据集清单（供驱动脚本与文档引用）
PAPER_TABLE1_DATASETS = ["ANLI", "ARC", "CSQA", "Date", "GSM8K", "MATH", "SQA"]
PAPER_TABLE3_DATASETS = ["BoolQ", "OBQA", "eSNLI", "GSM8K_R"]


def get_evaluator(
    dataset_name: str,
    client,
    template_path: Optional[str] = None,
) -> BaseEvaluator:
    """
    获取数据集对应的评估器
    
    Args:
        dataset_name: 数据集文件名 (例如 "GSM8K_test.json")
        client: VLLMClient实例
        template_path: 模板文件路径，默认使用配置文件中的默认模板
        
    Returns:
        对应的评估器实例
    """
    evaluator_class = EVALUATOR_MAP.get(dataset_name)
    if evaluator_class is None:
        raise ValueError(f"未找到数据集对应的评估器: {dataset_name}")
    
    fewshot_name = FEWSHOT_MAP.get(dataset_name, None)
    if fewshot_name is None:
        raise ValueError(f"未找到数据集对应的fewshot映射: {dataset_name}")
    
    evaluator = evaluator_class(
        client,
        fewshot_dataset_name=fewshot_name,
        template_path=template_path,
    )
    
    return evaluator
