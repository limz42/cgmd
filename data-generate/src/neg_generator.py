import os
import re
import json
import logging
import traceback
from typing import List, Dict, Optional

import networkx as nx

from .config import PipelineConfig
from .dag_utils import (  # noqa: F401  (re-export 保持旧导入路径可用)
    check_isomorphic,
    extract_clauses,
    is_valid_dag,
    parse_dag_text,
)
from .model_manager import ModelManager
from .state_manager import StateManager
from .utils import save_json, load_json
from .data_preview import save_preview
from .prompt_loader import load_prompt, load_fewshot, format_prompt_with_fewshot

logger = logging.getLogger(__name__)


def extract_dag_from_text(text: str) -> str:
    match = re.search(r'<dag>(.*?)</dag>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r'```\s*\n(.*?)\n```', text, re.DOTALL)
    if match and '[Causes]' in match.group(1) and '[Effect]' in match.group(1):
        return match.group(1).strip()
    if '[Causes]' in text and '[Effect]' in text:
        return text
    return ""


class NegGenerator:
    STAGE = "neg_generate"

    def __init__(self, config: PipelineConfig, model_manager: ModelManager, state_manager: StateManager):
        self.config = config
        self.model_mgr = model_manager
        self.state_mgr = state_manager
        self.template = load_prompt(config.paths.prompts_dir, self.STAGE, "negative_generation.md")
        self.fewshot_template = load_prompt(config.paths.prompts_dir, self.STAGE, "negative_fewshot.md")
        self.fewshot_num = config.processing.fewshot_num

    def _adjust_prompt_length(self, content: str, fewshot_data: List[Dict], 
                                max_tokens: int, sample_info: Optional[Dict] = None) -> tuple:
        """
        动态调整 prompt 长度以避免超过模型限制
        
        Args:
            content: 基础 prompt 内容
            fewshot_data: few-shot 示例数据
            max_tokens: 计划生成的最大 token 数
            sample_info: 样本信息（用于日志记录）
        
        Returns:
            tuple: (调整后的内容, 是否丢弃, 实际使用的 few-shot 数量)
        """
        prompt = self.model_mgr.format_chat_prompt(content)
        is_exceeded, prompt_tokens, max_model_len = self.model_mgr.check_prompt_length(
            prompt, max_tokens
        )
        
        if not is_exceeded:
            return content, False, len(fewshot_data) if fewshot_data else 0
        
        logger.warning(f"Prompt length {prompt_tokens} + {max_tokens} exceeds model limit {max_model_len}")
        
        if fewshot_data:
            for num_fewshot in range(len(fewshot_data), 0, -1):
                adjusted_content = format_prompt_with_fewshot(
                    self.template, self.fewshot_template, 
                    fewshot_data[:num_fewshot],
                    num_examples=num_fewshot,
                    question=content.split("**Question:**")[1].strip() if "**Question:**" in content else ""
                )
                adjusted_prompt = self.model_mgr.format_chat_prompt(adjusted_content)
                adjusted_tokens = self.model_mgr.count_tokens(adjusted_prompt)
                
                if adjusted_tokens + max_tokens <= max_model_len:
                    logger.info(f"Reduced few-shot examples to {num_fewshot} (tokens: {adjusted_tokens})")
                    return adjusted_content, False, num_fewshot
        
        if sample_info:
            logger.warning(f"Sample discarded due to excessive token length: {sample_info.get('question', 'N/A')[:100]}...")
        else:
            logger.warning("Sample discarded due to excessive token length")
        
        return content, True, 0

    def run(self, input_file: str, output_dir: str, resume: bool = False) -> str:
        stage_dir = os.path.join(output_dir, self.STAGE)
        batches_dir = os.path.join(stage_dir, "batches")
        os.makedirs(batches_dir, exist_ok=True)

        filtered = self._filter_dags(input_file, batches_dir)

        state = self.state_mgr.load_state(self.STAGE) if resume else None
        start_idx = 0
        existing_negatives = []

        if state:
            logger.info("Resuming negative generation from saved state")
            start_idx = state.get("sample_index", 0)
            existing_negatives = state.get("negative_samples", [])

        dataset_name = os.path.basename(input_file)
        fewshot_data = load_fewshot(self.config.paths.prompts_dir, self.STAGE, dataset_name)
        if fewshot_data:
            logger.info(f"Loaded {len(fewshot_data)} fewshot examples for neg_generate, using {self.fewshot_num}")

        lora_path = self.config.model.lora_path

        self.model_mgr.load_model(
            self.config.model.neg_generator_model_name,
            lora_path=lora_path if lora_path else ""
        )

        try:
            batch_size = self.config.processing.batch_size
            negative_samples = list(existing_negatives)
            isomorphic_count = 0
            non_isomorphic_count = 0
            failed = 0
            discarded_count = 0

            for batch_start in range(start_idx, len(filtered), batch_size):
                batch_end = min(batch_start + batch_size, len(filtered))
                batch_samples = filtered[batch_start:batch_end]

                batch_prompts = []
                batch_valid_indices = []
                batch_discarded = 0
                
                for idx, sample in enumerate(batch_samples):
                    question = sample.get('question', '')
                    positive_dag = sample.get('dag', '')
                    if not positive_dag:
                        failed += 1
                        continue
                    
                    prompt = format_prompt_with_fewshot(
                        self.template, self.fewshot_template, fewshot_data,
                        num_examples=self.fewshot_num,
                        question=question
                    )
                    
                    adjusted_prompt, should_discard, actual_fewshot = self._adjust_prompt_length(
                        prompt, fewshot_data, 1024, sample_info=sample
                    )
                    
                    if should_discard:
                        batch_discarded += 1
                        discarded_count += 1
                        continue
                    
                    formatted = self.model_mgr.format_chat_prompt(adjusted_prompt)
                    batch_prompts.append(formatted)
                    batch_valid_indices.append(idx)
                
                if batch_discarded > 0:
                    logger.warning(f"Batch {batch_end // batch_size}: discarded {batch_discarded} samples due to token limit")

                if not batch_prompts:
                    logger.info(f"Progress: {batch_end}/{len(filtered)} | non-iso={non_isomorphic_count}, iso={isomorphic_count}, fail={failed}, discarded={discarded_count}")
                    self.state_mgr.save_state(self.STAGE, {
                        "sample_index": batch_end,
                        "negative_samples": negative_samples,
                        "discarded_count": discarded_count,
                    })
                    continue

                try:
                    outputs = self.model_mgr.generate_batch(
                        batch_prompts, temperature=0.8, max_tokens=1024,
                        lora_path=lora_path if lora_path else "",
                    )
                except Exception as e:
                    logger.warning(f"Batch generation failed for batch {batch_start}: {e}")
                    failed += len(batch_prompts)
                    self.state_mgr.save_state(self.STAGE, {
                        "sample_index": batch_end,
                        "negative_samples": negative_samples,
                        "discarded_count": discarded_count,
                    })
                    continue

                for output_idx, sample_idx in enumerate(batch_valid_indices):
                    sample = batch_samples[sample_idx]
                    response = outputs[output_idx]
                    positive_dag = sample.get('dag', '')

                    generated_dag = extract_dag_from_text(response)
                    if not generated_dag:
                        failed += 1
                        continue

                    if not check_isomorphic(positive_dag, generated_dag):
                        negative_samples.append({
                            'question': sample.get('question', ''),
                            'positive_dag': positive_dag,
                            'negative_dag': generated_dag,
                            'gold_answer': sample.get('gold_answer'),
                            'forward_reasoning': sample.get('forward_reasoning', ''),
                        })
                        non_isomorphic_count += 1
                    else:
                        isomorphic_count += 1

                logger.info(f"Progress: {batch_end}/{len(filtered)} | non-iso={non_isomorphic_count}, iso={isomorphic_count}, fail={failed}, discarded={discarded_count}")
                self.state_mgr.save_state(self.STAGE, {
                    "sample_index": batch_end,
                    "negative_samples": negative_samples,
                    "discarded_count": discarded_count,
                })
                save_path = os.path.join(batches_dir, f"negative_batch_{batch_end // batch_size}.json")
                save_json(negative_samples, save_path)

            final_path = os.path.join(stage_dir, "negative_samples.json")
            save_json(negative_samples, final_path)
            save_preview(negative_samples, self.config.paths.preview_dir, "neg_generate_preview.json")

            self.state_mgr.clear_state(self.STAGE)
            logger.info(f"Negative generation complete: {non_isomorphic_count} non-isomorphic, {isomorphic_count} isomorphic, {failed} failed, {discarded_count} discarded")
            return final_path

        except Exception as e:
            logger.error(f"Error in neg_generate: {e}\n{traceback.format_exc()}")
            raise
        finally:
            self.model_mgr.unload_model()

    def _filter_dags(self, input_file: str, batches_dir: str) -> list:
        data = load_json(input_file)
        flat = []
        for item in data:
            positives = item.get('positive', [])
            if isinstance(positives, dict):
                positives = [positives]
            for pos in positives:
                if is_valid_dag(pos.get('dag', '')):
                    flat.append({
                        'question': item['question'],
                        'dag': pos['dag'],
                        'dag_reasoning': pos.get('dag_reasoning', ''),
                        'dag_answer': pos.get('dag_answer'),
                        'gold_answer': item.get('gold_answer'),
                        'forward_reasoning': item.get('forward_reasoning', ''),
                        'model': pos.get('model', ''),
                    })

        filtered_path = os.path.join(batches_dir, "filtered_dags.json")
        save_json(flat, filtered_path)
        logger.info(f"Filtered {len(flat)} valid DAGs from {len(data)} samples")
        return flat