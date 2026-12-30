"""TabMWP evaluator - Table Math Word Problems."""

import re
import logging
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_letter_answer

logger = logging.getLogger(__name__)


class TabMWPEvaluator(BaseEvaluator):
    """
    TabMWP数据集评估器（表格数学问题）

    支持两种答案格式：
    - 数值答案：如 "18", "84.5", "1.47"
    - 字母选项：如 "A", "B", "C", "D"
    """

    def extract_answer(self, response: str, sample: dict) -> str:
        """
        从模型回复中提取答案

        优先检测字母选项，然后提取数值答案

        支持的格式：
        - 字母选项：(A), (B), (C), (D) 或 Final Answer: A
        - 数值答案：The answer is 18, Final Answer: 18
        """
        question = sample.get("question", "")

        has_options = bool(re.search(r'\([A-D]\)', question))

        if has_options:
            letter_answer = extract_letter_answer(response, valid_range="A-D")
            if letter_answer in ["A", "B", "C", "D"]:
                return letter_answer

        answer_patterns = [
            r"The answer is\s+(-?[\d,]+\.?\d*)",
            r"\*\*The answer is\s+(-?[\d,]+\.?\d*)\*\*",
        ]
        for pattern in answer_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                num_str = match.group(1).replace(",", "")
                return num_str

        final_ans = extract_final_answer(response)

        if has_options and len(final_ans.strip()) == 1 and final_ans.strip().upper() in ["A", "B", "C", "D"]:
            return final_ans.strip().upper()

        final_ans = final_ans.replace(",", "")
        final_ans = final_ans.lstrip("$")
        match = re.search(r"-?[\d.]+", final_ans)
        if match:
            return match.group(0)

        return final_ans.strip()

    def evaluate_answer(self, predicted: str, gold) -> bool:
        """
        比较预测答案与标准答案

        支持数值比较（带容差）和字符串比较
        """
        try:
            pred_num = float(predicted)
            gold_num = float(gold)
            return abs(pred_num - gold_num) < 0.01
        except (ValueError, TypeError):
            pred_clean = str(predicted).strip().upper()
            gold_clean = str(gold).strip().upper()
            return pred_clean == gold_clean