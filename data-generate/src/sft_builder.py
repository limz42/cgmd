import os
import logging
from typing import List, Dict

from .config import PipelineConfig
from .utils import save_json, load_json
from .data_preview import save_preview
from .dag_utils import is_valid_dag
from .prompt_loader import load_prompt

logger = logging.getLogger(__name__)


def _normalize_positive(positive):
    if isinstance(positive, dict):
        return [positive]
    if isinstance(positive, list):
        return positive
    return []


def _resolve_teacher_target(item: Dict):
    """取出论文式 (6) 的融合教师目标 (G_fused, R_fused)；不存在时回退到候选。

    论文式 (6)：D_fuse = {(q, G_fused, R_fused, a*)}。三个 SFT 任务都应从
    这个**融合后**的目标派生，而不是从单个教师的候选派生（否则同一题会产生
    多条互相冲突的监督目标）。

    Returns:
        (dag, reasoning, source) — source ∈ {"fused", "positive"}
    """
    fused_dag = (item.get("fused_dag") or "").strip()
    fused_reasoning = (item.get("fused_dag_reasoning") or "").strip()
    if fused_dag and fused_reasoning:
        return fused_dag, fused_reasoning, "fused"

    positives = _normalize_positive(item.get("positive", []))
    for pos in positives:
        dag = (pos.get("dag") or "").strip()
        reasoning = (pos.get("dag_reasoning") or "").strip()
        if dag and reasoning:
            return dag, reasoning, "positive"
    return "", "", "none"


class SFTBuilder:
    STAGE = "sft_build"

    def __init__(self, config):
        self.config = config
        self.instruct_dag = load_prompt(config.paths.prompts_dir, self.STAGE, "instruct_dag.md").strip()
        self.instruct_reasoning = load_prompt(config.paths.prompts_dir, self.STAGE, "instruct_reasoning.md").strip()
        self.instruct_dag_reasoning = load_prompt(config.paths.prompts_dir, self.STAGE, "instruct_dag_reasoning.md").strip()
        # 跳过非法（空/不可解析/有环）DAG，避免把坏结构送进 SFT 目标。
        self.validate_dag = bool(getattr(config.processing, "validate_positive_dags", True))

    def _is_usable(self, dag: str) -> bool:
        if not dag:
            return False
        return is_valid_dag(dag) if self.validate_dag else True

    def build_samples(self, item: Dict) -> List[Dict]:
        """把一条 D_fuse 样本展开为论文的三个任务（式 (7)）。

        任务 1 DAG Generation   : q          → G_fused
        任务 2 Graph-guided     : (q, G_fused) → R_fused
        任务 3 Joint Generation : q          → G_fused ∥ R_fused
        """
        question = item.get("question", "")
        if not question:
            return []

        gold_answer = item.get("gold_answer")
        dag, reasoning, source = _resolve_teacher_target(item)
        if not self._is_usable(dag) or not reasoning:
            return []

        combined_output = f"Causal Graph:\n{dag}\n\nReasoning:\n{reasoning}"
        meta = {
            "gold_answer": gold_answer,
            "source": source,
            "model": item.get("fused_model", "fusion" if source == "fused" else ""),
            "question": question,
            "dag": dag,
            "reasoning": reasoning,
        }
        return [
            {
                "instruction": self.instruct_dag,
                "input": question,
                "output": dag,
                "task_type": "dag",
                "task_index": 0,
                **meta,
            },
            {
                "instruction": self.instruct_reasoning,
                "input": f"{question}\n\nCausal Graph:\n{dag}",
                "output": reasoning,
                "task_type": "reasoning",
                "task_index": 1,
                **meta,
            },
            {
                "instruction": self.instruct_dag_reasoning,
                "input": question,
                "output": combined_output,
                "task_type": "dag_reasoning",
                "task_index": 2,
                **meta,
            },
        ]

    def run(self, input_file: str, output_dir: str, resume: bool = False) -> List[str]:
        stage_dir = os.path.join(output_dir, self.STAGE)
        os.makedirs(stage_dir, exist_ok=True)

        data = load_json(input_file)
        logger.info(f"Building SFT data from {len(data)} samples")

        dag_sft = []
        reasoning_sft = []
        dag_reasoning_sft = []
        skipped = 0
        source_counts = {"fused": 0, "positive": 0, "none": 0}

        for item in data:
            _, _, source = _resolve_teacher_target(item)
            source_counts[source] = source_counts.get(source, 0) + 1

            samples = self.build_samples(item)
            if not samples:
                skipped += 1
                continue

            for s in samples:
                if s["task_type"] == "dag":
                    dag_sft.append(s)
                elif s["task_type"] == "reasoning":
                    reasoning_sft.append(s)
                else:
                    dag_reasoning_sft.append(s)

        dag_path = os.path.join(stage_dir, "sft_dag.json")
        reasoning_path = os.path.join(stage_dir, "sft_reasoning.json")
        dag_reasoning_path = os.path.join(stage_dir, "sft_dag_reasoning.json")
        combined_path = os.path.join(stage_dir, "sft_combined.json")

        save_json(dag_sft, dag_path)
        save_json(reasoning_sft, reasoning_path)
        save_json(dag_reasoning_sft, dag_reasoning_path)

        combined_sft = dag_sft + reasoning_sft + dag_reasoning_sft
        save_json(combined_sft, combined_path)

        save_preview(dag_sft, self.config.paths.preview_dir, "sft_dag_preview.json")
        save_preview(reasoning_sft, self.config.paths.preview_dir, "sft_reasoning_preview.json")
        save_preview(dag_reasoning_sft, self.config.paths.preview_dir, "sft_dag_reasoning_preview.json")
        save_preview(combined_sft, self.config.paths.preview_dir, "sft_combined_preview.json")

        logger.info(
            f"SFT data built from D_fuse: {len(dag_sft)} dag / {len(reasoning_sft)} reasoning / "
            f"{len(dag_reasoning_sft)} joint samples (skipped {skipped} samples)"
        )
        logger.info(
            f"Teacher target source: fused={source_counts.get('fused', 0)}, "
            f"positive_fallback={source_counts.get('positive', 0)}, none={source_counts.get('none', 0)}"
        )
        # Keep the canonical downstream SFT file last for older callers that
        # still select result[-1]. New pipeline code selects by filename.
        return [combined_path]
