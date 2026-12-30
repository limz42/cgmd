"""
提示词构建器：用于构建推理融合和DAG融合的提示词
"""

import os
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class FusionPromptBuilder:
    """
    融合提示词构建器，负责加载模板并构建完整的提示词
    """
    
    def __init__(self, templates_dir: str):
        """
        初始化提示词构建器，加载所有模板文件
        
        Args:
            templates_dir: 模板目录路径
        """
        self.templates_dir = templates_dir
        self._load_templates()
    
    def _load_template(self, filename: str) -> str:
        """
        加载单个模板文件
        
        Args:
            filename: 模板文件名
            
        Returns:
            模板内容
        """
        path = os.path.join(self.templates_dir, filename)
        if not os.path.exists(path):
            logger.warning(f"Template file not found: {path}")
            return ""
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        logger.debug(f"Loaded template: {path}")
        return content
    
    def _load_templates(self):
        """
        加载所有模板文件
        """
        self.reasoning_template = self._load_template("fusion_reasoning.md")
        # 论文式 (5)：R_fused 是 G_fused 的 graph-guided reasoning。
        # 优先使用以融合 DAG 为条件的模板；缺失时回退旧模板（独立融合）。
        self.reasoning_conditioned_template = self._load_template("fusion_reasoning_conditioned.md")
        self.dag_template = self._load_template("fusion_dag.md")
        
        helper_dir = os.path.join(self.templates_dir, "helper")
        self.role_template = self._load_template(os.path.join("helper", "role.md"))
        self.dags_helper_template = self._load_template(os.path.join("helper", "dags.md"))
        self.reasonings_helper_template = self._load_template(os.path.join("helper", "reasonings.md"))
        self.reasoning_fewshot_template = self._load_template(os.path.join("helper", "reasoning_fewshot.md"))
        self.dag_fewshot_template = self._load_template(os.path.join("helper", "dag_fewshot.md"))
        
        logger.info("All templates loaded successfully")
    
    def _format_reasonings(self, positive_responses: List[Dict]) -> str:
        """
        格式化多个推理文本
        
        Args:
            positive_responses: 正向回答列表，每个包含dag_reasoning字段
            
        Returns:
            格式化后的推理文本
        """
        formatted_parts = []
        for i, response in enumerate(positive_responses, 1):
            reasoning = response.get("dag_reasoning", "")
            if reasoning:
                formatted = self.reasonings_helper_template.format(index=i, f_reasoning=reasoning)
                formatted_parts.append(formatted)
        return "\n".join(formatted_parts)
    
    def _format_dags(self, positive_responses: List[Dict]) -> str:
        """
        格式化多个DAG文本
        
        Args:
            positive_responses: 正向回答列表，每个包含dag字段
            
        Returns:
            格式化后的DAG文本
        """
        formatted_parts = []
        for i, response in enumerate(positive_responses, 1):
            dag = response.get("dag", "")
            if dag:
                formatted = self.dags_helper_template.format(index=i, f_dag=dag)
                formatted_parts.append(formatted)
        return "\n".join(formatted_parts)
    
    def _format_reasoning_fewshot_examples(self, fewshot_data: List[Dict], num_examples: int) -> str:
        """
        格式化推理融合的fewshot示例
        
        Args:
            fewshot_data: fewshot数据列表
            num_examples: 示例数量
            
        Returns:
            格式化后的fewshot示例文本
        """
        formatted_parts = []
        for i, example in enumerate(fewshot_data[:num_examples], 1):
            positive = example.get("positive", [])
            if len(positive) >= 3:
                try:
                    formatted = self.reasoning_fewshot_template.format(
                        index=i,
                        f_reasoning1=positive[0].get("dag_reasoning", ""),
                        f_reasoning2=positive[1].get("dag_reasoning", ""),
                        f_reasoning3=positive[2].get("dag_reasoning", ""),
                        f_fused_reasoning=example.get("fused_dag_reasoning", "")
                    )
                    formatted_parts.append(formatted)
                except KeyError as e:
                    logger.warning(f"Missing key {e} in fewshot example {i}, skipping")
                    continue
        return "\n".join(formatted_parts)
    
    def _format_dag_fewshot_examples(self, fewshot_data: List[Dict], num_examples: int) -> str:
        """
        格式化DAG融合的fewshot示例
        
        Args:
            fewshot_data: fewshot数据列表
            num_examples: 示例数量
            
        Returns:
            格式化后的fewshot示例文本
        """
        formatted_parts = []
        for i, example in enumerate(fewshot_data[:num_examples], 1):
            positive = example.get("positive", [])
            if len(positive) >= 3:
                try:
                    formatted = self.dag_fewshot_template.format(
                        index=i,
                        f_dag1=positive[0].get("dag", ""),
                        f_dag2=positive[1].get("dag", ""),
                        f_dag3=positive[2].get("dag", ""),
                        f_fused_dag=example.get("fused_dag", "")
                    )
                    formatted_parts.append(formatted)
                except KeyError as e:
                    logger.warning(f"Missing key {e} in fewshot example {i}, skipping")
                    continue
        return "\n".join(formatted_parts)
    
    def build_reasoning_prompt(
        self,
        sample: Dict,
        fewshot_data: List[Dict],
        fewshot_num: int,
        fused_dag: Optional[str] = None,
    ) -> str:
        """
        构建推理融合提示词

        Args:
            sample: 输入样本，包含question和positive字段
            fewshot_data: fewshot数据列表
            fewshot_num: fewshot示例数量
            fused_dag: 已融合的因果图；给定时使用 graph-guided 模板，
                使 R_fused 以 G_fused 为条件（论文式 (5)）

        Returns:
            完整的提示词
        """
        role = self.role_template.strip()
        examples = self._format_reasoning_fewshot_examples(fewshot_data, fewshot_num)
        question = sample.get("question", "")
        reasonings = self._format_reasonings(sample.get("positive", []))

        if fused_dag is not None and self.reasoning_conditioned_template:
            return self.reasoning_conditioned_template.format(
                role=role,
                examples=examples,
                question=question,
                reasonings=reasonings,
                fused_dag=fused_dag,
            )

        prompt = self.reasoning_template.format(
            role=role,
            examples=examples,
            question=question,
            reasonings=reasonings
        )
        return prompt
    
    def build_dag_prompt(self, sample: Dict, fewshot_data: List[Dict], fewshot_num: int) -> str:
        """
        构建DAG融合提示词
        
        Args:
            sample: 输入样本，包含question和positive字段
            fewshot_data: fewshot数据列表
            fewshot_num: fewshot示例数量
            
        Returns:
            完整的提示词
        """
        role = self.role_template.strip()
        examples = self._format_dag_fewshot_examples(fewshot_data, fewshot_num)
        question = sample.get("question", "")
        dags = self._format_dags(sample.get("positive", []))
        
        prompt = self.dag_template.format(
            role=role,
            examples=examples,
            question=question,
            dags=dags
        )
        return prompt
    
    def build_prompts_with_zero_fewshot(self, sample: Dict, fused_dag: Optional[str] = None) -> Tuple[str, str]:
        """
        构建0个fewshot示例的提示词（用于极端超长情况）
        
        Args:
            sample: 输入样本，包含question和positive字段
            fused_dag: 已融合的因果图（可选，用于 graph-guided 推理模板）
            
        Returns:
            (reasoning_prompt, dag_prompt)
        """
        reasoning_prompt = self.build_reasoning_prompt(sample, [], 0, fused_dag=fused_dag)
        dag_prompt = self.build_dag_prompt(sample, [], 0)
        return reasoning_prompt, dag_prompt