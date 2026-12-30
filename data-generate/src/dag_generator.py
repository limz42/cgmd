import os
import random
import logging
import traceback
from typing import List, Dict, Optional
from collections import defaultdict

from .config import PipelineConfig
from .model_manager import ModelManager
from .state_manager import StateManager
from .utils import save_json, load_json
from .data_preview import save_preview
from .prompt_loader import load_prompt, load_fewshot, format_prompt_with_fewshot

logger = logging.getLogger(__name__)


class DAGGenerator:
    STAGE = "pos_generate"

    def __init__(self, config: PipelineConfig, model_manager: ModelManager, state_manager: StateManager):
        self.config = config
        self.model_mgr = model_manager
        self.state_mgr = state_manager
        self.gen_template = load_prompt(config.paths.prompts_dir, self.STAGE, "dag_generation.md")
        self.val_template = load_prompt(config.paths.prompts_dir, self.STAGE, "dag_validation.md")
        self.gen_fewshot_template = load_prompt(config.paths.prompts_dir, self.STAGE, "generation_fewshot.md")
        self.val_fewshot_template = load_prompt(config.paths.prompts_dir, self.STAGE, "validation_fewshot.md")
        self.fewshot_num = config.processing.fewshot_num
        self.generator_model_names = config.model.generator_model_names

    def _select_fewshot(self, fewshot_data: List[Dict], iteration: int) -> List[Dict]:
        if not fewshot_data:
            return []
        n = min(self.fewshot_num, len(fewshot_data))
        if iteration == 1:
            selected = fewshot_data[:n]
            logger.info(f"Iteration {iteration}: using first {n} fewshot examples")
        else:
            selected = random.sample(fewshot_data, n)
            logger.info(f"Iteration {iteration}: using random {n} fewshot examples")
        return selected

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
                    self.gen_template, self.gen_fewshot_template, 
                    fewshot_data[:num_fewshot],
                    num_examples=num_fewshot,
                    question=content.split("**Question:**")[1].split("**Forward Reasoning:**")[0].strip() if "**Question:**" in content else "",
                    forward_reasoning=content.split("**Forward Reasoning:**")[1].split("**Output:**")[0].strip() if "**Forward Reasoning:**" in content else ""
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

        state = self.state_mgr.load_state(self.STAGE) if resume else None
        samples = load_json(input_file)
        logger.info(f"Loaded {len(samples)} samples from {input_file}")
        logger.info(f"Generator models: {self.generator_model_names}")

        dataset_name = os.path.basename(input_file)
        fewshot_data = load_fewshot(self.config.paths.prompts_dir, self.STAGE, dataset_name)
        if fewshot_data:
            logger.info(f"Loaded {len(fewshot_data)} fewshot examples for pos_generate, using {self.fewshot_num}")

        all_positive = []
        all_negative = []
        start_model_idx = 0
        start_iteration = 1
        start_batch = 0
        start_stage = "generate"
        generated_samples = None
        validated_samples = None

        if state:
            logger.info("Resuming from saved state")
            start_model_idx = state.get("model_index", 0)
            start_iteration = state.get("iteration", 1)
            start_stage = state.get("sub_stage", "generate")
            start_batch = state.get("batch_index", 0)
            all_positive = state.get("all_positive", [])
            all_negative = state.get("all_negative", [])
            generated_samples = state.get("generated_samples")
            validated_samples = state.get("validated_samples")

        try:
            for model_idx in range(start_model_idx, len(self.generator_model_names)):
                model_name = self.generator_model_names[model_idx]
                logger.info(f"\n{'='*60}")
                logger.info(f"Generator Model [{model_idx+1}/{len(self.generator_model_names)}]: {model_name}")
                logger.info(f"{'='*60}")

                current_samples = samples
                if model_idx > 0:
                    start_iteration = 1
                    start_stage = "generate"
                    start_batch = 0
                    generated_samples = None
                    validated_samples = None

                for iteration in range(start_iteration, self.config.processing.max_iterations + 1):
                    logger.info(f"=== Model {model_name} | Iteration {iteration}/{self.config.processing.max_iterations} ===")

                    iter_fewshot = self._select_fewshot(fewshot_data, iteration)

                    cur_start_batch = start_batch if iteration == start_iteration else 0
                    cur_start_stage = start_stage if iteration == start_iteration else "generate"

                    if generated_samples is None or cur_start_stage == "generate":
                        gen_existing = generated_samples if cur_start_stage == "generate" and start_batch > 0 else None
                        generated_samples = self._generate_dags(
                            current_samples, iteration, iter_fewshot,
                            cur_start_batch if cur_start_stage == "generate" else 0,
                            batches_dir, all_positive, all_negative,
                            model_name=model_name,
                            existing_results=gen_existing
                        )
                        cur_start_batch = 0
                        validated_samples = None

                    val_existing = validated_samples if cur_start_stage == "validate" and start_batch > 0 else None
                    matched, unmatched = self._validate_dags(
                        generated_samples, iteration, iter_fewshot,
                        cur_start_batch if cur_start_stage == "validate" else 0,
                        batches_dir, all_positive, all_negative, current_samples,
                        existing_results=val_existing
                    )

                    logger.info(f"Model {model_name} | Iteration {iteration}: matched={len(matched)}, unmatched={len(unmatched)}")
                    all_positive.extend(matched)
                    all_negative.extend(unmatched)

                    save_path = os.path.join(batches_dir, f"model{model_idx}_iter{iteration}.json")
                    save_json({"positive": matched, "unmatched": unmatched}, save_path)

                    if not unmatched:
                        logger.info(f"Model {model_name}: all samples matched, ending early")
                        break

                    current_samples = unmatched
                    generated_samples = None
                    validated_samples = None

            final_dataset = self._merge_results(all_positive, all_negative)
            final_path = os.path.join(stage_dir, "final_dataset.json")
            save_json(final_dataset, final_path)
            save_preview(final_dataset, self.config.paths.preview_dir, "pos_generate_preview.json")

            self.state_mgr.clear_state(self.STAGE)
            logger.info(f"Positive generation complete: {len(all_positive)} matched, {len(all_negative)} unmatched")
            return final_path

        except Exception as e:
            logger.error(f"Error in pos_generate: {e}\n{traceback.format_exc()}")
            raise

    def _generate_dags(self, samples, iteration, fewshot_data, start_batch, batches_dir, all_positive, all_negative, model_name="", existing_results=None):
        self.model_mgr.load_model(model_name)
        batch_size = self.config.processing.batch_size
        results = list(existing_results) if existing_results else []
        discarded_count = 0

        try:
            for i in range(start_batch * batch_size, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                batch_idx = i // batch_size
                logger.info(f"Generating DAGs batch {batch_idx + 1} (model={model_name})")

                valid_samples = []
                prompts = []
                batch_discarded = 0
                
                for s in batch:
                    content = format_prompt_with_fewshot(
                        self.gen_template, self.gen_fewshot_template, fewshot_data,
                        num_examples=self.fewshot_num,
                        question=s['question'],
                        forward_reasoning=s['forward_reasoning']
                    )
                    
                    adjusted_content, should_discard, actual_fewshot = self._adjust_prompt_length(
                        content, fewshot_data, self.config.model.max_tokens, sample_info=s
                    )
                    
                    if should_discard:
                        batch_discarded += 1
                        discarded_count += 1
                        continue
                    
                    valid_samples.append(s)
                    prompts.append(self.model_mgr.format_chat_prompt(adjusted_content))
                
                if batch_discarded > 0:
                    logger.warning(f"Batch {batch_idx + 1}: discarded {batch_discarded} samples due to token limit")
                
                if not valid_samples:
                    logger.warning(f"Batch {batch_idx + 1}: all samples discarded, skipping")
                    continue

                outputs = self.model_mgr.generate_batch(
                    prompts,
                    temperature=self.config.model.generation_temperature,
                    max_tokens=self.config.model.max_tokens,
                )

                for s, dag_text in zip(valid_samples, outputs):
                    r = s.copy()
                    r['dag'] = dag_text
                    r['model'] = model_name
                    results.append(r)

                self.state_mgr.save_state(self.STAGE, {
                    "model_index": self.generator_model_names.index(model_name) if model_name in self.generator_model_names else 0,
                    "iteration": iteration,
                    "sub_stage": "generate",
                    "batch_index": batch_idx + 1,
                    "all_positive": all_positive,
                    "all_negative": all_negative,
                    "current_samples": samples,
                    "generated_samples": results,
                    "discarded_count": discarded_count,
                })

                save_path = os.path.join(batches_dir, f"generate_{model_name.replace('/', '_')}_iter{iteration}_batch{batch_idx}.json")
                save_json(results, save_path)
        finally:
            self.model_mgr.unload_model()
            
        if discarded_count > 0:
            logger.warning(f"Total discarded samples in generation: {discarded_count}")

        return results

    def _validate_dags(self, samples, iteration, fewshot_data, start_batch, batches_dir, all_positive, all_negative, current_samples, existing_results=None):
        from .utils import extract_answer_from_reasoning, check_answer_match
        from .dag_utils import is_valid_dag

        self.model_mgr.load_model(self.config.model.validator_model_name)
        batch_size = self.config.processing.batch_size
        results = list(existing_results) if existing_results else []
        discarded_count = 0
        invalid_count = 0
        check_valid = bool(getattr(self.config.processing, "validate_positive_dags", True))

        try:
            for i in range(start_batch * batch_size, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                batch_idx = i // batch_size
                logger.info(f"Validating DAGs batch {batch_idx + 1}")

                valid_samples = []
                prompts = []
                batch_discarded = 0
                
                for s in batch:
                    # 论文式 (1)：候选必须是可解析的无环 DAG。非法候选不做验证，
                    # 直接标为 unmatched 进入下一轮重试。
                    if check_valid and not is_valid_dag(s.get('dag', '')):
                        r = s.copy()
                        r['dag_reasoning'] = ''
                        r['dag_answer'] = None
                        r['is_match'] = False
                        r['invalid_dag'] = True
                        results.append(r)
                        invalid_count += 1
                        continue

                    content = format_prompt_with_fewshot(
                        self.val_template, self.val_fewshot_template, fewshot_data,
                        num_examples=self.fewshot_num,
                        question=s['question'],
                        dag=s['dag']
                    )
                    
                    adjusted_content, should_discard, actual_fewshot = self._adjust_prompt_length(
                        content, fewshot_data, self.config.model.max_tokens, sample_info=s
                    )
                    
                    if should_discard:
                        batch_discarded += 1
                        discarded_count += 1
                        continue
                    
                    valid_samples.append(s)
                    prompts.append(self.model_mgr.format_chat_prompt(adjusted_content))
                
                if batch_discarded > 0:
                    logger.warning(f"Batch {batch_idx + 1}: discarded {batch_discarded} samples due to token limit")
                
                if not valid_samples:
                    logger.warning(f"Batch {batch_idx + 1}: all samples discarded/invalid, skipping")
                    continue

                outputs = self.model_mgr.generate_batch(
                    prompts,
                    temperature=self.config.model.validation_temperature,
                    max_tokens=self.config.model.max_tokens,
                )

                for s, reasoning in zip(valid_samples, outputs):
                    r = s.copy()
                    r['dag_reasoning'] = reasoning
                    r['dag_answer'] = extract_answer_from_reasoning(reasoning)
                    r['is_match'] = check_answer_match(r['dag_answer'], s.get('gold_answer'))
                    results.append(r)

                model_name = samples[0].get('model', '') if samples else ''
                self.state_mgr.save_state(self.STAGE, {
                    "model_index": self.generator_model_names.index(model_name) if model_name in self.generator_model_names else 0,
                    "iteration": iteration,
                    "sub_stage": "validate",
                    "batch_index": batch_idx + 1,
                    "all_positive": all_positive,
                    "all_negative": all_negative,
                    "current_samples": current_samples,
                    "generated_samples": samples,
                    "validated_samples": results,
                    "discarded_count": discarded_count,
                })

                save_path = os.path.join(batches_dir, f"validate_{model_name.replace('/', '_')}_iter{iteration}_batch{batch_idx}.json")
                save_json(results, save_path)
        finally:
            self.model_mgr.unload_model()
            
        if discarded_count > 0:
            logger.warning(f"Total discarded samples in validation: {discarded_count}")
        if invalid_count > 0:
            logger.warning(f"Total invalid DAG candidates (format/cyclic/empty): {invalid_count}")

        matched = [s for s in results if s.get('is_match')]
        unmatched = [s for s in results if not s.get('is_match')]
        return matched, unmatched

    def _merge_results(self, positive, negative):
        pos_by_q = defaultdict(list)
        for p in positive:
            pos_by_q[p['question']].append({
                'model': p.get('model', ''),
                'dag': p['dag'],
                'dag_reasoning': p.get('dag_reasoning', ''),
                'dag_answer': p.get('dag_answer'),
            })

        neg_by_q = defaultdict(list)
        for n in negative:
            neg_by_q[n['question']].append({
                'model': n.get('model', ''),
                'dag': n['dag'],
                'dag_reasoning': n.get('dag_reasoning', ''),
                'dag_answer': n.get('dag_answer'),
            })

        all_questions = set(pos_by_q.keys()) | set(neg_by_q.keys())
        question_meta = {}
        for p in positive + negative:
            q = p['question']
            if q not in question_meta:
                question_meta[q] = {
                    'forward_reasoning': p.get('forward_reasoning', ''),
                    'gold_answer': p.get('gold_answer'),
                }

        final = []
        for q in all_questions:
            item = {
                'question': q,
                'forward_reasoning': question_meta.get(q, {}).get('forward_reasoning', ''),
                'gold_answer': question_meta.get(q, {}).get('gold_answer'),
                'positive': pos_by_q.get(q, []),
                'negative': neg_by_q.get(q, []),
            }
            final.append(item)

        return final
