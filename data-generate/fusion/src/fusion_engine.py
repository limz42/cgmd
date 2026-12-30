"""
融合引擎：核心业务逻辑，负责批量融合处理
"""

import os
import re
import sys
import json
import logging
import traceback
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.model_manager import ModelManager
from .config import FusionConfig
from .prompt_builder import FusionPromptBuilder

logger = logging.getLogger(__name__)


class FusionEngine:
    """
    融合引擎，负责执行推理和DAG的融合任务
    """
    
    STATE_FILE = "fusion_state.json"
    
    def __init__(self, config: FusionConfig):
        """
        初始化融合引擎
        
        Args:
            config: 融合模块配置
        """
        self.config = config
        
        fusion_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        templates_dir = config.paths.templates_dir
        if not os.path.isabs(templates_dir):
            templates_dir = os.path.join(fusion_dir, templates_dir)
        
        fewshot_dir = config.paths.fewshot_dir
        if not os.path.isabs(fewshot_dir):
            fewshot_dir = os.path.join(fusion_dir, fewshot_dir)
        
        debug_dir = config.paths.debug_dir
        if not os.path.isabs(debug_dir):
            debug_dir = os.path.join(fusion_dir, debug_dir)
        
        state_dir = config.paths.state_dir
        if not os.path.isabs(state_dir):
            state_dir = os.path.join(fusion_dir, state_dir)
        
        config.paths.templates_dir = templates_dir
        config.paths.fewshot_dir = fewshot_dir
        config.paths.debug_dir = debug_dir
        config.paths.state_dir = state_dir
        
        self.prompt_builder = FusionPromptBuilder(templates_dir)
        self.model_mgr = ModelManager(config)
        self.fewshot_data = []
    
    def _extract_answer_from_reasoning(self, reasoning: str) -> Optional[str]:
        """
        从推理文本中提取Final Answer
        
        Args:
            reasoning: 推理文本
            
        Returns:
            提取的答案，如果未找到则返回None
        """
        pattern = r"Final Answer:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, reasoning, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None
    
    def _load_fewshot_data(self, input_file: str) -> List[Dict]:
        """
        根据输入文件名加载对应的fewshot数据
        
        Args:
            input_file: 输入文件路径
            
        Returns:
            fewshot数据列表
        """
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        fewshot_file = os.path.join(self.config.paths.fewshot_dir, f"{base_name}_fewshot.json")
        
        if os.path.exists(fewshot_file):
            with open(fewshot_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"Loaded fewshot data: {fewshot_file}, {len(data)} examples")
            return data
        
        logger.warning(f"Fewshot file not found: {fewshot_file}")
        return []
    
    def _save_debug_log(self, prompts: List[str], outputs: List[str], batch_idx: int, log_type: str):
        """
        保存调试日志，记录模型的原始输入和输出
        
        Args:
            prompts: 提示词列表
            outputs: 模型输出列表
            batch_idx: 批次索引
            log_type: 日志类型（reasoning或dag）
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(
            self.config.paths.debug_dir,
            f"debug_{log_type}_batch_{timestamp}_{batch_idx}.json"
        )
        
        debug_data = {
            "timestamp": timestamp,
            "batch_idx": batch_idx,
            "log_type": log_type,
            "prompts": prompts,
            "raw_outputs": outputs
        }
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(debug_data, f, indent=2, ensure_ascii=False)
        logger.debug(f"Debug log saved: {log_file}")
    
    def _save_state(self, processed_idx: int, results: List[Dict]):
        """
        保存状态，用于断点续传
        
        Args:
            processed_idx: 已处理的样本索引
            results: 已处理的结果列表
        """
        state_file = os.path.join(self.config.paths.state_dir, self.STATE_FILE)
        state = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "processed_idx": processed_idx,
            "results": results
        }
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        logger.info(f"State saved: processed {processed_idx} samples")
    
    def _load_state(self) -> Optional[Dict]:
        """
        加载状态
        
        Returns:
            状态字典，如果不存在则返回None
        """
        state_file = os.path.join(self.config.paths.state_dir, self.STATE_FILE)
        if os.path.exists(state_file):
            with open(state_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def _clear_state(self):
        """
        清除状态文件
        """
        state_file = os.path.join(self.config.paths.state_dir, self.STATE_FILE)
        if os.path.exists(state_file):
            os.remove(state_file)
            logger.info("State cleared")
    
    def _save_statistics(self, results: List[Dict], output_dir: str):
        """
        保存统计数据
        
        Args:
            results: 融合结果列表
            output_dir: 输出目录
        """
        total = len(results)
        success = sum(1 for r in results if r.get("fused_dag_reasoning") and r.get("fused_dag"))
        failed = total - success
        
        answer_counts = {}
        for r in results:
            answer = r.get("fused_dag_answer", "Unknown")
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
        
        stats = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": total,
            "success_count": success,
            "failed_count": failed,
            "answer_distribution": answer_counts
        }
        
        stats_file = os.path.join(output_dir, "statistics.json")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        logger.info(f"Statistics saved: {stats_file}")
        logger.info(f"Total: {total}, Success: {success}, Failed: {failed}")
        logger.info(f"Answer distribution: {answer_counts}")
    
    def _save_results(self, results: List[Dict], output_file: str):
        """
        保存融合结果
        
        Args:
            results: 融合结果列表
            output_file: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved: {output_file}, {len(results)} samples")
    
    def _build_dag_prompt_with_token_check(
        self,
        sample: Dict,
        fewshot_data: List[Dict],
        max_fewshot_num: int,
    ) -> tuple:
        """构建 DAG 融合 prompt 并按 token 预算递减 few-shot。"""
        max_model_len = self.config.model.max_model_len
        max_output_tokens = self.config.model.max_tokens
        max_input_tokens = max(100, max_model_len - max_output_tokens - 100)

        for fewshot_num in range(max_fewshot_num, -1, -1):
            dag_prompt = self.prompt_builder.build_dag_prompt(sample, fewshot_data, fewshot_num)
            dag_formatted = self.model_mgr.format_chat_prompt(dag_prompt)
            if self.model_mgr.count_tokens(dag_formatted) <= max_input_tokens:
                return dag_prompt, fewshot_num
        return None, 0

    def _build_reasoning_prompt_with_token_check(
        self,
        sample: Dict,
        fused_dag: Optional[str],
        fewshot_data: List[Dict],
        max_fewshot_num: int,
    ) -> tuple:
        """构建（可选 graph-guided）reasoning 融合 prompt 并按 token 预算递减 few-shot。"""
        max_model_len = self.config.model.max_model_len
        max_output_tokens = self.config.model.max_tokens
        max_input_tokens = max(100, max_model_len - max_output_tokens - 100)

        for fewshot_num in range(max_fewshot_num, -1, -1):
            reasoning_prompt = self.prompt_builder.build_reasoning_prompt(
                sample, fewshot_data, fewshot_num, fused_dag=fused_dag
            )
            reasoning_formatted = self.model_mgr.format_chat_prompt(reasoning_prompt)
            if self.model_mgr.count_tokens(reasoning_formatted) <= max_input_tokens:
                return reasoning_prompt, fewshot_num
        return None, 0

    @staticmethod
    def _normalize_answer(text) -> str:
        if text is None:
            return ""
        s = str(text).strip().lower()
        s = s.replace("$", "").replace(",", "").replace("%", "")
        s = s.strip(" \t\r\n\"'`.,;:!?()[]{}")
        return re.sub(r"\s+", " ", s)

    def _check_answer_match(self, predicted, gold) -> Optional[bool]:
        """容差数值匹配 / 归一化精确匹配（与 data-generate 式 (3) 一致）。"""
        if predicted is None or gold is None:
            return None
        try:
            p, g = float(str(predicted).replace(",", "").strip()), float(str(gold).replace(",", "").strip())
            return abs(p - g) < 0.01
        except (TypeError, ValueError):
            return self._normalize_answer(predicted) == self._normalize_answer(gold)

    @staticmethod
    def _is_valid_dag(dag_text: str) -> bool:
        try:
            import networkx as nx
            G = nx.DiGraph()
            for causes_str, effect_str in re.findall(
                    r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)', dag_text or ""):
                effect = effect_str.strip()
                for cause in [c.strip() for c in causes_str.split(',') if c.strip()]:
                    if effect:
                        G.add_edge(cause, effect)
            return G.number_of_nodes() > 0 and nx.is_directed_acyclic_graph(G)
        except Exception:
            return False

    def fuse_batch(self, samples: List[Dict], fewshot_data: List[Dict], 
                   start_idx: int = 0) -> List[Dict]:
        """
        批量融合样本
        
        Args:
            samples: 输入样本列表
            fewshot_data: fewshot数据列表
            start_idx: 开始处理的样本索引
            
        Returns:
            融合结果列表
        """
        batch_size = self.config.processing.batch_size
        fewshot_num = self.config.processing.fewshot_num
        save_frequency = self.config.processing.save_frequency
        
        results = []
        skipped_samples = []
        
        for i in range(start_idx, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            batch_idx = i // batch_size
            logger.info(f"Processing batch {batch_idx + 1} (samples {i}-{i + len(batch) - 1})")
            
            dag_prompts = []
            dag_samples = []

            # 先生成融合 DAG（G_fused）。
            for sample in batch:
                dag_prompt, actual_fewshot_num = self._build_dag_prompt_with_token_check(
                    sample, fewshot_data, fewshot_num
                )

                if dag_prompt is None:
                    skipped_samples.append({
                        "index": i + len(dag_samples),
                        "question": sample.get("question", "")[:100]
                    })
                    logger.warning(f"Skipping sample {i + len(dag_samples)} due to length limit")
                    continue

                dag_samples.append(sample)
                dag_prompts.append(
                    self.model_mgr.format_chat_prompt(dag_prompt)
                )

            if not dag_samples:
                logger.warning(f"Batch {batch_idx + 1} has no valid samples, skipping")
                continue

            dag_outputs = self.model_mgr.generate_batch(
                dag_prompts,
                temperature=self.config.model.temperature,
                max_tokens=self.config.model.max_tokens,
                top_p=self.config.model.top_p
            )

            self._save_debug_log(dag_prompts, dag_outputs, batch_idx, "dag")

            # 再生成 graph-guided reasoning（R_fused），默认以 G_fused 为条件。
            condition_on_dag = bool(getattr(self.config.model, "condition_reasoning_on_dag", True))
            reasoning_prompts = []
            reasoning_samples = []
            fused_dags = []

            for sample, dag_output in zip(dag_samples, dag_outputs):
                reasoning_prompt, _ = self._build_reasoning_prompt_with_token_check(
                    sample,
                    dag_output if condition_on_dag else None,
                    fewshot_data,
                    fewshot_num,
                )
                if reasoning_prompt is None:
                    skipped_samples.append({
                        "index": i + len(reasoning_samples),
                        "question": sample.get("question", "")[:100]
                    })
                    logger.warning(f"Skipping sample {i + len(reasoning_samples)} reasoning prompt too long")
                    continue
                reasoning_samples.append(sample)
                fused_dags.append(dag_output)
                reasoning_prompts.append(
                    self.model_mgr.format_chat_prompt(reasoning_prompt)
                )

            if not reasoning_samples:
                continue

            reasoning_outputs = self.model_mgr.generate_batch(
                reasoning_prompts,
                temperature=self.config.model.temperature,
                max_tokens=self.config.model.max_tokens,
                top_p=self.config.model.top_p
            )

            self._save_debug_log(reasoning_prompts, reasoning_outputs, batch_idx, "reasoning")

            verify = bool(getattr(self.config.model, "verify_fused_output", True))
            for sample, dag_output, reasoning_output in zip(reasoning_samples, fused_dags, reasoning_outputs):
                result = sample.copy()
                result["fused_dag"] = dag_output
                result["fused_dag_reasoning"] = reasoning_output
                result["fused_dag_answer"] = self._extract_answer_from_reasoning(reasoning_output)
                if verify:
                    # 记录融合结果的可执行性，供数据质量分析（不丢弃样本）。
                    result["fused_dag_answer_match"] = self._check_answer_match(
                        result["fused_dag_answer"], sample.get("gold_answer"))
                    result["fused_dag_valid"] = self._is_valid_dag(dag_output)
                results.append(result)
            
            if len(results) >= save_frequency:
                self._save_state(i + len(batch), results)
        
        if skipped_samples:
            logger.warning(f"Total skipped samples: {len(skipped_samples)}")
            for skipped in skipped_samples:
                logger.warning(f"  - Sample {skipped['index']}: {skipped['question']}")
        
        return results
    
    def run(self, input_file: str, output_dir: str, resume: bool = False) -> str:
        """
        运行完整的融合流程
        
        Args:
            input_file: 输入文件路径
            output_dir: 输出目录
            resume: 是否从断点续传
            
        Returns:
            输出文件路径
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Fusion Engine Starting")
        logger.info(f"Input: {input_file}")
        logger.info(f"Output: {output_dir}")
        logger.info(f"Resume: {resume}")
        logger.info(f"{'='*60}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        with open(input_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        logger.info(f"Loaded {len(samples)} samples from {input_file}")
        
        fewshot_data = self._load_fewshot_data(input_file)
        
        start_idx = 0
        existing_results = []
        
        if resume:
            state = self._load_state()
            if state:
                start_idx = state.get("processed_idx", 0)
                existing_results = state.get("results", [])
                logger.info(f"Resuming from state: processed_idx={start_idx}")
        
        try:
            self.model_mgr.load_model(
                self.config.model.fusion_model_name,
                retry_wait=self.config.processing.retry_wait_time
            )
            
            if start_idx > 0:
                remaining_samples = samples[start_idx:]
                new_results = self.fuse_batch(remaining_samples, fewshot_data, 0)
                results = existing_results + new_results
            else:
                results = self.fuse_batch(samples, fewshot_data, 0)
            
            base_name = os.path.splitext(os.path.basename(input_file))[0]
            output_file = os.path.join(output_dir, f"{base_name}_fused.json")
            self._save_results(results, output_file)
            self._save_statistics(results, output_dir)
            
            self._clear_state()
            self.model_mgr.unload_model()
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Fusion Complete!")
            logger.info(f"Output: {output_file}")
            logger.info(f"{'='*60}")
            
            return output_file
            
        except Exception as e:
            logger.error(f"Error in fusion: {e}\n{traceback.format_exc()}")
            if hasattr(self.model_mgr, 'unload_model'):
                self.model_mgr.unload_model()
            raise