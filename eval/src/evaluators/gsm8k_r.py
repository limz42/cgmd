"""GSM8K-R evaluator - reverse-inference variant of GSM8K.

GSM8K-R (Guo et al. 2024) 是 GSM8K 的反向推理变体：给定结果与部分条件，反推
未知量。答案仍是数值，因此判定逻辑与 GSM8K 一致（容差 < 0.01）；这里显式
继承并保留独立类名，便于 config/registry 与结果目录区分。
"""

from src.evaluators.gsm8k import GSM8KEvaluator


class GSM8KREvaluator(GSM8KEvaluator):
    """Evaluator for GSM8K-R (numeric answers, tolerance < 0.01)."""

    pass
