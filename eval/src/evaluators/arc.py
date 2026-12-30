"""ARC evaluator - AI2 Reasoning Challenge (Science MCQA)."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer

_LETTER_TO_INDEX = {"A": 1, "B": 2, "C": 3, "D": 4}


class ARCEvaluator(BaseEvaluator):
    """Evaluator for ARC dataset (4-choice science questions).

    ARC 的 gold_answer 有两种写法：选项字母 (A-D) 和选项序号 (1-4)。
    `eval/data/ARC_test.json` 里有约 22 条用序号（题面也用 "(1) (2) (3) (4)"
    编号）。原实现只接受字母，这些样本永远不可能判对，准确率被人为压低。
    这里把两种写法统一到序号再比较。
    """

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        letter = extract_letter_answer(final_ans, "A-D")
        if letter in ("A", "B", "C", "D"):
            return letter
        # 数字编号作答（"(2)" / "2" / "option 2"）
        num = re.search(r"\b([1-4])\b", final_ans or "")
        if num:
            return num.group(1)
        letter = extract_letter_answer(response, "A-D")
        if letter in ("A", "B", "C", "D"):
            return letter
        num = re.search(r"\b([1-4])\b", response or "")
        if num:
            return num.group(1)
        return letter

    @staticmethod
    def _canonical(value) -> str:
        """把预测/gold 统一成同一表示（字母优先，其次序号）。"""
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
