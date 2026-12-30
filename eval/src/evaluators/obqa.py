"""OBQA evaluator - OpenBookQA (4-choice science MCQA)."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer

_LETTER_TO_INDEX = {"A": 1, "B": 2, "C": 3, "D": 4}


class OBQAEvaluator(BaseEvaluator):
    """Evaluator for OpenBookQA (4-choice, A-D)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        letter = extract_letter_answer(final_ans, "A-D")
        if letter in ("A", "B", "C", "D"):
            return letter
        letter = extract_letter_answer(response, "A-D")
        if letter in ("A", "B", "C", "D"):
            return letter
        num = re.search(r"\b([1-4])\b", final_ans or "") or re.search(r"\b([1-4])\b", response or "")
        return num.group(1) if num else letter

    @staticmethod
    def _canonical(value) -> str:
        s = str(value).strip().upper()
        if s in _LETTER_TO_INDEX:
            return s
        m = re.search(r"\b([1-4])\b", s)
        if m:
            idx = int(m.group(1))
            for letter, i in _LETTER_TO_INDEX.items():
                if i == idx:
                    return letter
        return s

    def evaluate_answer(self, predicted: str, gold) -> bool:
        return self._canonical(predicted) == self._canonical(gold)
