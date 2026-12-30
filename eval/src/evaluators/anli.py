"""ANLI evaluator - Adversarial Natural Language Inference."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer


class ANLIEvaluator(BaseEvaluator):
    """Evaluator for ANLI dataset (3-class NLI)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        predicted = extract_letter_answer(final_ans, "A-C")
        if predicted in ("A", "B", "C"):
            return predicted
        return extract_letter_answer(response, "A-C")

    def evaluate_answer(self, predicted: str, gold: str) -> bool:
        return predicted == gold
