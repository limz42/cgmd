"""GSM8K evaluator - Grade School Math."""

import re
import logging
from src.evaluators.base import BaseEvaluator, extract_final_answer, extract_all_final_answers

logger = logging.getLogger(__name__)


class GSM8KEvaluator(BaseEvaluator):
    """Evaluator for GSM8K dataset (math word problems)."""

    def extract_answer(self, response: str, sample: dict) -> str:
        """
        从模型回复中提取数值答案
        
        支持的格式：
        - "The answer is 18"
        - "**The answer is 18**"
        - "Final Answer: 18"
        - 纯数字在最后一行
        """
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
        final_ans = final_ans.replace(",", "")
        final_ans = final_ans.lstrip("$")
        match = re.search(r"-?[\d.]+", final_ans)
        if match:
            return match.group(0)
        return final_ans.strip()

    def extract_all_answers(self, response: str, sample: dict) -> list[str]:
        """
        从模型回复中提取所有可能的数值答案
        
        返回所有匹配的答案列表，用于后续判断第一个或最后一个是否正确
        """
        answers = []
        
        answer_patterns = [
            r"The answer is\s+(-?[\d,]+\.?\d*)",
            r"\*\*The answer is\s+(-?[\d,]+\.?\d*)\*\*",
        ]
        
        for pattern in answer_patterns:
            matches = re.finditer(pattern, response, re.IGNORECASE)
            for match in matches:
                num_str = match.group(1).replace(",", "")
                if num_str:
                    answers.append(num_str)
        
        all_final_ans = extract_all_final_answers(response)
        for ans in all_final_ans:
            ans_clean = ans.replace(",", "").lstrip("$")
            match = re.search(r"-?[\d.]+", ans_clean)
            if match:
                answers.append(match.group(0))
        
        return answers

    def evaluate_answer(self, predicted: str, gold) -> bool:
        """Compare numeric answers with some tolerance."""
        try:
            pred_num = float(predicted)
            gold_num = float(gold)
            return abs(pred_num - gold_num) < 0.01
        except (ValueError, TypeError):
            return str(predicted).strip() == str(gold).strip()
    
    def evaluate_sample(self, sample: dict) -> dict:
        """
        评估单个样本
        
        当检测到多个"Final Answer"时，只要第一个或最后一个与答案匹配即判为正确
        """
        prompt = self.build_prompt(sample)
        try:
            response = self.client.generate(prompt)
            gold = sample.get("gold_answer", "")
            
            all_answers = self.extract_all_answers(response, sample)
            
            if not all_answers:
                predicted = self.extract_answer(response, sample)
                is_correct = self.evaluate_answer(predicted, gold)
                return {
                    "prompt": prompt,
                    "response": response,
                    "predicted": predicted,
                    "gold": gold,
                    "is_correct": is_correct,
                    "all_answers": all_answers,
                }
            
            predicted = all_answers[0] if all_answers else ""
            is_correct = False
            
            if len(all_answers) == 1:
                is_correct = self.evaluate_answer(all_answers[0], gold)
            else:
                first_match = self.evaluate_answer(all_answers[0], gold)
                last_match = self.evaluate_answer(all_answers[-1], gold)
                is_correct = first_match or last_match
            
            return {
                "prompt": prompt,
                "response": response,
                "predicted": predicted,
                "gold": gold,
                "is_correct": is_correct,
                "all_answers": all_answers,
            }
        except Exception as e:
            logger.error(f"Error evaluating sample: {e}")
            return {
                "prompt": prompt,
                "response": "",
                "predicted": "",
                "gold": sample.get("gold_answer", ""),
                "is_correct": False,
                "error": str(e),
            }
