"""CSQA evaluator - Commonsense QA."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer


class CSQAEvaluator(BaseEvaluator):
    """Evaluator for CSQA dataset (5-choice commonsense questions)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        predicted = extract_letter_answer(final_ans, "A-E")
        if predicted in ("A", "B", "C", "D", "E"):
            return predicted
        return extract_letter_answer(response, "A-E")

    def evaluate_answer(self, predicted: str, gold: str) -> bool:
        return predicted == gold
