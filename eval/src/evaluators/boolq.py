"""BoolQ evaluator - Boolean yes/no question answering over a passage.

新增于 Table 3（generalization to unseen benchmarks）。BoolQ 样本形如
`{"question": "<passage>\\n\\nQuestion: ...?\\nAnswer:", "gold_answer": "yes"}`，
答案只有 yes / no 两种，比较时不区分大小写。
"""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer

_YES = {"yes", "true", "y"}
_NO = {"no", "false", "n"}


class BoolQEvaluator(BaseEvaluator):
    """Evaluator for BoolQ (binary yes/no)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        fa_match = re.search(r"Final Answer:\s*(yes|no)\b", response, re.IGNORECASE)
        if fa_match:
            return fa_match.group(1).lower()

        final_ans = extract_final_answer(response)
        match = re.search(r"\b(yes|no)\b", final_ans or "", re.IGNORECASE)
        if match:
            return match.group(1).lower()

        all_yn = list(re.finditer(r"\b(yes|no)\b", response or "", re.IGNORECASE))
        if all_yn:
            return all_yn[-1].group(1).lower()
        return (final_ans or "").strip().lower()

    def evaluate_answer(self, predicted: str, gold) -> bool:
        pred = str(predicted).strip().lower()
        gold_s = str(gold).strip().lower()
        pred = "yes" if pred in _YES else ("no" if pred in _NO else pred)
        gold_s = "yes" if gold_s in _YES else ("no" if gold_s in _NO else gold_s)
        return pred == gold_s
