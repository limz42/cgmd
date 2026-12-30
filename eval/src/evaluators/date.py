"""Date evaluator - Date reasoning."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer


class DateEvaluator(BaseEvaluator):
    """Evaluator for Date dataset (date calculation questions)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        predicted = extract_letter_answer(final_ans, "A-F")
        if predicted in ("A", "B", "C", "D", "E", "F"):
            return predicted
        return extract_letter_answer(response, "A-F")

    def evaluate_answer(self, predicted: str, gold: str) -> bool:
        return predicted == gold
