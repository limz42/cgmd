"""SQA evaluator - StrategyQA (Yes/No reasoning)."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer


class SQAEvaluator(BaseEvaluator):
    """Evaluator for SQA dataset (yes/no questions)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        fa_match = re.search(r"Final Answer:\s*(yes|no)\b", response, re.IGNORECASE)
        if fa_match:
            return fa_match.group(1).lower()
        final_ans = extract_final_answer(response)
        match = re.search(r"\b(yes|no)\b", final_ans, re.IGNORECASE)
        if match:
            return match.group(1).lower()
        all_yn = list(re.finditer(r"\b(yes|no)\b", response, re.IGNORECASE))
        if all_yn:
            return all_yn[-1].group(1).lower()
        return final_ans.lower()

    def evaluate_answer(self, predicted: str, gold) -> bool:
        # 论文要求 yes/no 不区分大小写：两侧都归一化后再比较。
        return str(predicted).strip().lower() == str(gold).strip().lower()
