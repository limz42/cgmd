"""测试场景执行器，负责执行单个测试场景并进行批量推理评估。"""

import json
import logging
import os
import random
import re
import time
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from context_test.src.template_manager import TemplateManager
from context_test.src.result_analyzer import ResultAnalyzer

logger = logging.getLogger(__name__)

DATASET_EVALUATOR_MAP = {
    "GSM8K": "gsm8k",
    "MATH": "math",
    "CSQA": "csqa",
    "ARC": "arc",
    "ANLI": "anli",
    "Date": "date",
    "SQA": "sqa",
}


def _count_tokens(prompt: str, model_path: str, trust_remote_code: bool = False) -> int:
    """
    计算提示词的token数量

    Args:
        prompt: 输入提示词
        model_path: 模型路径，用于加载对应的tokenizer
        trust_remote_code: 是否信任远程代码

    Returns:
        token数量
    """
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        return len(tokens)
    except Exception as e:
        logger.warning(f"无法计算token数量: {e}, 使用字符数估算")
        # 简单估算：假设平均每个token约4个字符
        return len(prompt) // 4


def _get_evaluator(dataset_name: str):
    """
    获取数据集对应的评估器类

    Args:
        dataset_name: 数据集名称

    Returns:
        评估器类
    """
    from src.evaluators import EVALUATOR_MAP

    evaluator_key = DATASET_EVALUATOR_MAP.get(dataset_name)
    if evaluator_key is None:
        raise ValueError(f"未找到数据集对应的评估器映射: {dataset_name}")

    dataset_file = f"{evaluator_key.upper()}_test.json"
    if dataset_file not in EVALUATOR_MAP:
        alt_mappings = {
            "GSM8K": "GSM8K_test.json",
            "MATH": "MATH_test.json",
            "CSQA": "CSQA_test.json",
            "ARC": "ARC_test.json",
            "ANLI": "ANLI_test.json",
            "Date": "Date_test.json",
            "SQA": "SQA_test.json",
        }
        dataset_file = alt_mappings.get(dataset_name, f"{dataset_name}_test.json")

    evaluator_class = EVALUATOR_MAP.get(dataset_file)
    if evaluator_class is None:
        raise ValueError(f"未找到数据集对应的评估器: {dataset_name} -> {dataset_file}")

    return evaluator_class


def _extract_answer(evaluator, response: str, sample: dict) -> str:
    """
    使用评估器提取答案

    Args:
        evaluator: 评估器实例
        response: 模型输出文本
        sample: 样本数据

    Returns:
        提取的答案字符串
    """
    return evaluator.extract_answer(response, sample)


def _evaluate_answer(evaluator, predicted: str, gold) -> bool:
    """
    使用评估器评估答案正确性

    Args:
        evaluator: 评估器实例
        predicted: 预测答案
        gold: 标准答案

    Returns:
        是否正确
    """
    return evaluator.evaluate_answer(predicted, gold)


def _extract_fewshot_answer(example: dict) -> Optional[str]:
    """
    从fewshot样本中提取答案

    优先从 f_dag_reasoning 字段提取 "Final Answer: X" 格式的答案
    如果不存在，尝试从其他字段提取

    Args:
        example: fewshot样本数据

    Returns:
        提取的答案字符串，如果无法提取则返回None
    """
    # 尝试从 f_dag_reasoning 提取 "Final Answer: X"
    if "f_dag_reasoning" in example:
        match = re.search(r"Final Answer:\s*([A-Za-z0-9]+)", example["f_dag_reasoning"])
        if match:
            return match.group(1).upper()

    # 尝试从 f_reasoning 提取 "The answer is (X)" 格式
    if "f_reasoning" in example:
        match = re.search(r"The answer is\s*\(?([A-Za-z0-9]+)\)?", example["f_reasoning"])
        if match:
            return match.group(1).upper()

    # 尝试从 gold_answer 字段提取
    if "gold_answer" in example:
        return str(example["gold_answer"]).upper()

    return None


def _log_fewshot_answer_distribution(fewshot_data: List[dict], k: int):
    """
    统计并打印fewshot样本的答案分布

    Args:
        fewshot_data: fewshot样本列表
        k: 选取的fewshot样本数量
    """
    if not fewshot_data or k <= 0:
        return

    selected = fewshot_data[:k]
    answers = []

    for example in selected:
        answer = _extract_fewshot_answer(example)
        if answer:
            answers.append(answer)

    if not answers:
        logger.warning(f"无法从fewshot样本中提取答案")
        return

    # 统计答案分布
    answer_counter = Counter(answers)
    total = len(answers)

    # 格式化输出
    distribution_str = ", ".join([f"{ans}: {count}({count/total*100:.1f}%)" for ans, count in sorted(answer_counter.items())])
    logger.info(f"Fewshot答案分布 (k={k}): {distribution_str}")


class ScenarioRunner:
    """测试场景执行器，负责执行单个测试场景。"""

    def __init__(
        self,
        template_manager: TemplateManager,
        result_analyzer: ResultAnalyzer,
        checkpoint_interval: int = 16,
    ):
        """
        初始化场景执行器

        Args:
            template_manager: 模板管理器实例
            result_analyzer: 结果分析器实例
            checkpoint_interval: 检查点保存间隔
        """
        self.template_manager = template_manager
        self.result_analyzer = result_analyzer
        self.checkpoint_interval = checkpoint_interval

    def run_scenario(
        self,
        client,
        model_name: str,
        dataset_name: str,
        dataset: List[dict],
        template_name: str,
        template_config: dict,
        fewshot_data: Optional[List[dict]] = None,
        fewshot_k: int = 3,
        batch_size: int = 64,
        max_samples: Optional[int] = None,
        sample_method: str = "random",
        use_chat_template: bool = False,
        max_model_len: Optional[int] = None,
    ) -> dict:
        """
        执行单个测试场景

        Args:
            client: VLLMClient实例
            model_name: 模型名称
            dataset_name: 数据集名称
            dataset: 数据集样本列表
            template_name: 模板名称
            template_config: 模板配置信息
            fewshot_data: fewshot样本数据
            fewshot_k: fewshot样本数量
            batch_size: 批量推理大小
            max_samples: 最大样本数量限制
            sample_method: 样本抽取方式 ("first" 取前max_samples个, "random" 随机抽取max_samples个)
            use_chat_template: 是否使用模型的chatML模板
            max_model_len: 模型最大序列长度，超过此长度的样本不参与正确率统计

        Returns:
            场景评估结果摘要
        """
        scenario_info = {
            "model": model_name,
            "dataset": dataset_name,
            "template": template_name,
        }

        logger.info(f"开始测试场景: model={model_name}, dataset={dataset_name}, template={template_name}")

        template_content = self.template_manager.load_template(
            template_config["path"]
        )
        requires_fewshot = template_config.get("requires_fewshot", False)
        fewshot_helper = template_config.get("fewshot_helper")

        if max_samples and max_samples > 0 and len(dataset) > max_samples:
            if sample_method == "first":
                dataset = dataset[:max_samples]
                logger.info(f"样本数量限制为: {max_samples}, 抽取方式: 取前{max_samples}个样本")
            else:
                dataset = random.sample(dataset, max_samples)
                logger.info(f"样本数量限制为: {max_samples}, 抽取方式: 随机抽取{max_samples}个样本")

        if requires_fewshot and fewshot_data:
            fewshot_questions = {ex.get("f_question", "") for ex in fewshot_data[:fewshot_k]}
            original_len = len(dataset)
            dataset = [s for s in dataset if s.get("question", "") not in fewshot_questions]
            removed = original_len - len(dataset)
            if removed > 0:
                logger.info(f"排除与fewshot重叠的样本: {removed} 个")

            # 打印fewshot答案分布
            _log_fewshot_answer_distribution(fewshot_data, fewshot_k)

        evaluator = _get_evaluator(dataset_name)(client)

        results = []
        debug_records = []
        skipped_count = 0
        start_time = time.time()

        # 获取模型路径用于计算token数量
        model_path = client.model_path
        trust_remote_code = client.trust_remote_code

        for i in range(0, len(dataset), batch_size):
            batch_samples = dataset[i : i + batch_size]
            batch_end = min(i + batch_size, len(dataset))
            batch_num = i // batch_size + 1
            total_batches = (len(dataset) + batch_size - 1) // batch_size

            logger.info(
                f"[{dataset_name}] 处理批次 {batch_num}/{total_batches} "
                f"(样本 {i + 1}-{batch_end})"
            )

            # 生成prompts并检查token数量
            prompts = []
            valid_indices = []  # 记录有效样本的索引
            skipped_in_batch = 0

            for j, sample in enumerate(batch_samples):
                prompt = self.template_manager.render_template(
                    template_content,
                    sample,
                    fewshot_data=fewshot_data if requires_fewshot else None,
                    fewshot_helper=fewshot_helper,
                    fewshot_k=fewshot_k,
                )

                # 检查token数量是否超过max_model_len
                if max_model_len is not None and max_model_len > 0:
                    token_count = _count_tokens(prompt, model_path, trust_remote_code)
                    if token_count > max_model_len:
                        # 样本超过最大长度，标记为跳过
                        gold = sample.get("gold_answer", "")
                        result = {
                            "sample_index": i + j,
                            "question": sample.get("question", ""),
                            "prompt": prompt,
                            "response": "",
                            "predicted": "",
                            "gold": gold,
                            "is_correct": False,
                            "skipped": True,
                            "skip_reason": f"token_count ({token_count}) exceeds max_model_len ({max_model_len})",
                            "token_count": token_count,
                        }
                        # 保留样本的其他字段
                        for key in sample:
                            if key not in result and key not in ("positive", "negative"):
                                result[key] = sample[key]
                        if "positive" in sample:
                            result["positive"] = sample["positive"]
                        if "negative" in sample:
                            result["negative"] = sample["negative"]

                        results.append(result)
                        debug_records.append({
                            "sample_index": i + j,
                            "prompt": prompt,
                            "response": "",
                            "skipped": True,
                            "skip_reason": f"token_count ({token_count}) exceeds max_model_len ({max_model_len})",
                            "token_count": token_count,
                        })
                        skipped_in_batch += 1
                        skipped_count += 1
                        logger.debug(
                            f"样本 {i + j} 超过max_model_len: token_count={token_count}, max_model_len={max_model_len}"
                        )
                        continue

                prompts.append(prompt)
                valid_indices.append(j)

            if skipped_in_batch > 0:
                logger.info(
                    f"[{dataset_name}] 批次 {batch_num} 跳过 {skipped_in_batch} 个样本（token数量超过max_model_len）"
                )

            # 如果没有有效样本，跳过推理
            if not prompts:
                self._save_checkpoint(results, scenario_info)
                continue

            # 只对有效样本进行推理
            valid_samples = [batch_samples[j] for j in valid_indices]

            try:
                if use_chat_template:
                    responses = client.generate_batch_with_chat(prompts)
                else:
                    responses = client.generate_batch(prompts)
            except Exception as e:
                logger.error(f"批量推理失败: {e}")
                for j, (sample, prompt) in enumerate(zip(valid_samples, prompts)):
                    gold = sample.get("gold_answer", "")
                    results.append({
                        "sample_index": i + valid_indices[j],
                        "question": sample.get("question", ""),
                        "prompt": prompt,
                        "response": "",
                        "predicted": "",
                        "gold": gold,
                        "is_correct": False,
                        "skipped": False,
                        "error": str(e),
                    })
                    debug_records.append({
                        "sample_index": i + valid_indices[j],
                        "prompt": prompt,
                        "response": "",
                        "error": str(e),
                    })
                self._save_checkpoint(results, scenario_info)
                continue

            for j, (sample, prompt, response) in enumerate(
                zip(valid_samples, prompts, responses)
            ):
                gold = sample.get("gold_answer", "")
                try:
                    predicted = _extract_answer(evaluator, response, sample)
                    is_correct = _evaluate_answer(evaluator, predicted, gold)
                except Exception as e:
                    logger.error(f"样本 {i + valid_indices[j]} 评估失败: {e}")
                    predicted = ""
                    is_correct = False

                result = {
                    "sample_index": i + valid_indices[j],
                    "question": sample.get("question", ""),
                    "prompt": prompt,
                    "response": response,
                    "predicted": predicted,
                    "gold": gold,
                    "is_correct": is_correct,
                    "skipped": False,
                }

                for key in sample:
                    if key not in result and key not in ("positive", "negative"):
                        result[key] = sample[key]
                if "positive" in sample:
                    result["positive"] = sample["positive"]
                if "negative" in sample:
                    result["negative"] = sample["negative"]

                results.append(result)
                debug_records.append({
                    "sample_index": i + valid_indices[j],
                    "prompt": prompt,
                    "response": response,
                })

            current_stats = self.result_analyzer.compute_statistics(results)
            skipped_info = ""
            if current_stats.get("skipped_samples", 0) > 0:
                skipped_info = f" 跳过={current_stats['skipped_samples']}"
            logger.info(
                f"[{dataset_name}] 检查点 {batch_end}/{len(dataset)} - "
                f"当前准确率: {current_stats['accuracy']:.4f} "
                f"({current_stats['correct']}/{current_stats['evaluated_samples']}){skipped_info}"
            )
            self._save_checkpoint(results, scenario_info)

        elapsed = time.time() - start_time
        statistics = self.result_analyzer.compute_statistics(results)
        statistics["elapsed_seconds"] = round(elapsed, 2)

        # 输出跳过样本的汇总信息
        if skipped_count > 0:
            logger.info(
                f"[{dataset_name}] 共跳过 {skipped_count} 个样本（token数量超过max_model_len）"
            )

        skipped_info = ""
        if statistics.get("skipped_samples", 0) > 0:
            skipped_info = f" 跳过={statistics['skipped_samples']}"
        logger.info(
            f"[{dataset_name}] 场景完成，耗时 {elapsed:.2f}s - "
            f"准确率: {statistics['accuracy']:.4f} "
            f"({statistics['correct']}/{statistics['evaluated_samples']}){skipped_info}"
        )

        self.result_analyzer.save_scenario_results(
            scenario_info, results, statistics, debug_records
        )

        return self.result_analyzer.generate_scenario_summary(
            scenario_info, results, elapsed
        )

    def _save_checkpoint(self, results: List[dict], scenario_info: dict):
        """
        保存中间结果检查点

        Args:
            results: 当前结果列表
            scenario_info: 场景信息
        """
        scenario_name = (
            f"{scenario_info.get('model', 'unknown')}_"
            f"{scenario_info.get('dataset', 'unknown')}_"
            f"{scenario_info.get('template', 'unknown')}"
        )
        checkpoint_dir = os.path.join(
            self.result_analyzer.result_dir, scenario_name, "checkpoints"
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(
            checkpoint_dir, f"checkpoint_{len(results)}.json"
        )
        checkpoint = {
            "processed_count": len(results),
            "timestamp": datetime.now().isoformat(),
            "results": results,
        }
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)
