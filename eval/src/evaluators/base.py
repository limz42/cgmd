"""Base evaluator class and dataset-specific evaluators."""

import re
import json
import logging
import string
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
TEMPLATE_DIR = PROJECT_ROOT / "prompts"
FEWSHOT_DIR = PROJECT_ROOT / "prompts" / "fewshot"


def extract_template_fields(template: str) -> set[str]:
    """检测模板中的占位符字段"""
    formatter = string.Formatter()
    fields = set()
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is not None:
            fields.add(field_name)
    return fields


def load_template(template_path: str) -> str:
    """加载模板文件"""
    full_path = Path(template_path)
    if not full_path.is_absolute():
        full_path = TEMPLATE_DIR / template_path
    
    if not full_path.exists():
        raise FileNotFoundError(f"模板文件不存在: {full_path}")
    
    with open(full_path, "r", encoding="utf-8") as f:
        return f.read()


def load_fewshot_examples(dataset_name: str) -> list[dict]:
    """加载few-shot示例"""
    fewshot_path = FEWSHOT_DIR / f"{dataset_name}.json"
    if not fewshot_path.exists():
        logger.warning(f"Few-shot文件不存在: {fewshot_path}")
        return []
    with open(fewshot_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_all_final_answers(text: str) -> list[str]:
    """
    从模型输出中提取所有最终答案
    
    返回所有匹配的答案列表，用于后续判断第一个或最后一个是否正确
    
    支持的格式：
    - "The answer is [number]"
    - "**The answer is [number]**"
    - "Final Answer: [answer]"
    """
    answers = []
    
    patterns = [
        (r"The answer is\s+(-?[\d,]+\.?\d*)", True),
        (r"\*\*The answer is\s+(-?[\d,]+\.?\d*)\*\*", True),
        (r"Final Answer:\s*\[?(.*?)\]?\s*(?:\n|$)", False),
    ]
    
    for pattern, is_numeric in patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            answer = match.group(1).strip()
            if answer and answer != "[ANS]" and answer != "ANS":
                if is_numeric:
                    answer = answer.replace(",", "")
                answers.append(answer)
    
    return answers


def _is_meaningless(text: str) -> bool:
    """判断提取的文本是否为无意义内容（markdown标记、代码块标记等）"""
    cleaned = text.strip("*`").strip()
    if not cleaned:
        return True
    if cleaned in ("```", "```python", "```text"):
        return True
    if re.match(r"^Final Answer:?\s*$", cleaned, re.IGNORECASE):
        return True
    return False


def extract_final_answer(text: str) -> str:
    """
    从模型输出中提取最终答案，支持多种格式：
    - "The answer is [number]"
    - "**The answer is [number]**"
    - "Final Answer: [answer]"
    """
    patterns = [
        r"Final Answer:\s*\$?(.+?)(?:\n|$)",
        r"The answer is\s+(-?[\d,]+\.?\d*)",
        r"\*\*The answer is\s+(-?[\d,]+\.?\d*)\*\*",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    lines = text.split("\n")
    last_fa_idx = -1
    for i in range(len(lines) - 1, -1, -1):
        if re.search(r"Final Answer:\s*", lines[i], re.IGNORECASE):
            last_fa_idx = i
            break

    if last_fa_idx >= 0:
        after_colon = re.sub(
            r"^.*?Final Answer:\s*", "", lines[last_fa_idx], flags=re.IGNORECASE
        ).strip()
        after_colon = after_colon.strip("*").strip()
        if after_colon and not _is_meaningless(after_colon):
            return after_colon
        for j in range(last_fa_idx + 1, len(lines)):
            stripped = lines[j].strip()
            stripped = stripped.strip("*").strip()
            if stripped and not _is_meaningless(stripped):
                return stripped

    for line in reversed(lines):
        line = line.strip()
        if line and not _is_meaningless(line):
            return line
    return text.strip()


def extract_letter_answer(text: str, valid_range: str = "A-D") -> str:
    """
    从文本中提取选项字母，优先匹配括号格式

    Args:
        text: 待提取的文本
        valid_range: 有效字母范围，如 "A-C"、"A-D"、"A-E"、"A-F"

    Returns:
        提取到的大写字母，或原文大写形式
    """
    range_start = valid_range[0]
    range_end = valid_range[-1]

    bracket_pattern = rf"\([{range_start}-{range_end}]\)"
    match = re.search(bracket_pattern, text)
    if match:
        return match.group(0)[1].upper()

    fa_pattern = rf"Final Answer:\s*[{range_start}-{range_end}]\b"
    match = re.search(fa_pattern, text, re.IGNORECASE)
    if match:
        return match.group(0).strip()[-1].upper()

    standalone_pattern = rf"\b[{valid_range}]\b"
    match = re.search(standalone_pattern, text)
    if match:
        return match.group(0).upper()

    text_upper = text.strip().upper()
    semantic_map = {
        "ENTAILMENT": "A",
        "NEUTRAL": "B",
        "CONTRADICTION": "C",
    }
    for keyword, letter in semantic_map.items():
        if keyword in text_upper and letter in valid_range:
            return letter

    return text_upper


class BaseEvaluator(ABC):
    """数据集评估器基类"""

    def __init__(
        self,
        client,
        fewshot_dataset_name: Optional[str] = None,
        template_path: Optional[str] = None,
    ):
        """
        初始化评估器
        
        Args:
            client: vLLM客户端实例
            fewshot_dataset_name: few-shot示例数据集名称，默认使用当前数据集名称
            template_path: 模板文件路径，可以是相对路径或绝对路径
        """
        self.client = client
        self.dataset_name = self.__class__.__name__.replace("Evaluator", "")
        self.fewshot_dataset_name = fewshot_dataset_name if fewshot_dataset_name else self.dataset_name
        
        self.template_path = template_path or "generation_template.txt"
        self.template = load_template(self.template_path)
        self.template_fields = extract_template_fields(self.template)
        
        if self._requires_fewshot():
            self.fewshot_examples = load_fewshot_examples(self.fewshot_dataset_name)
        else:
            self.fewshot_examples = []
        
        logger.info(f"加载模板: {self.template_path}")
        logger.info(f"检测到模板字段: {self.template_fields}")

    def _requires_fewshot(self) -> bool:
        """检查模板是否需要few-shot示例字段（以f_开头的字段）"""
        fewshot_fields = {field for field in self.template_fields if field.startswith("f_")}
        return bool(fewshot_fields)

    def _get_fewshot_values(self) -> dict[str, str]:
        """获取few-shot示例的值，自适应填充所有以f_开头的字段"""
        fewshot_fields = [field for field in self.template_fields if field.startswith("f_")]
        
        if not self.fewshot_examples:
            return {field: "" for field in fewshot_fields}
        
        values = {field: "" for field in fewshot_fields}
        for example in self.fewshot_examples:
            for field in fewshot_fields:
                if not values[field] and example.get(field):
                    values[field] = example[field]
        return values

    def build_prompt(self, sample: dict) -> str:
        """
        构建提示词，根据模板字段自动填充
        
        Args:
            sample: 样本数据，包含question等字段
            
        Returns:
            构建好的提示词
        """
        format_values = {}
        
        if "question" in self.template_fields:
            format_values["question"] = sample.get("question", "")
        
        if self._requires_fewshot():
            format_values.update(self._get_fewshot_values())
        
        try:
            return self.template.format(**format_values)
        except KeyError as e:
            logger.error(f"模板字段缺失: {e}, 可用字段: {self.template_fields}")
            raise

    @abstractmethod
    def extract_answer(self, response: str, sample: dict) -> str:
        """Extract and normalize the predicted answer."""
        pass

    @abstractmethod
    def evaluate_answer(self, predicted: str, gold: Any) -> bool:
        """Compare predicted answer with gold standard."""
        pass

    def evaluate_sample(self, sample: dict) -> dict:
        """Evaluate a single sample."""
        prompt = self.build_prompt(sample)
        try:
            response = self.client.generate(prompt)
            predicted = self.extract_answer(response, sample)
            gold = sample.get("gold_answer", "")
            is_correct = self.evaluate_answer(predicted, gold)
            return {
                "prompt": prompt,
                "response": response,
                "predicted": predicted,
                "gold": gold,
                "is_correct": is_correct,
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

    def evaluate_batch(self, samples: list[dict]) -> list[dict]:
        """
        批量评估多个样本
        
        Args:
            samples: 样本列表
            
        Returns:
            评估结果列表
        """
        prompts = []
        for sample in samples:
            prompt = self.build_prompt(sample)
            prompts.append(prompt)
        
        try:
            responses = self.client.generate_batch_with_chat(prompts)
            
            results = []
            for i, (sample, prompt, response) in enumerate(zip(samples, prompts, responses)):
                try:
                    predicted = self.extract_answer(response, sample)
                    gold = sample.get("gold_answer", "")
                    is_correct = self.evaluate_answer(predicted, gold)
                    results.append({
                        "prompt": prompt,
                        "response": response,
                        "predicted": predicted,
                        "gold": gold,
                        "is_correct": is_correct,
                    })
                except Exception as e:
                    logger.error(f"Error evaluating sample {i}: {e}")
                    results.append({
                        "prompt": prompt,
                        "response": response,
                        "predicted": "",
                        "gold": sample.get("gold_answer", ""),
                        "is_correct": False,
                        "error": str(e),
                    })
            
            return results
        except Exception as e:
            logger.error(f"Error in batch evaluation: {e}")
            return [
                {
                    "prompt": prompt,
                    "response": "",
                    "predicted": "",
                    "gold": sample.get("gold_answer", ""),
                    "is_correct": False,
                    "error": str(e),
                }
                for sample, prompt in zip(samples, prompts)
            ]
