import os
import logging
from typing import Dict

from .config import PipelineConfig
from .utils import save_json, load_json
from .data_preview import save_preview
from .cleaner import DataCleaner
from .prompt_loader import load_prompt

logger = logging.getLogger(__name__)


class DPOBuilder:
    """
    DPO数据构建器，构建偏好优化数据
    """
    STAGE = "dpo_build"

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.instruct = load_prompt(config.paths.prompts_dir, self.STAGE, "instruct.md").strip()

    def run(self, pos_file: str, neg_file: str, output_dir: str, resume: bool = False) -> str:
        stage_dir = os.path.join(output_dir, self.STAGE)
        batches_dir = os.path.join(stage_dir, "batches")
        os.makedirs(batches_dir, exist_ok=True)

        pos_data = load_json(pos_file)
        neg_data = load_json(neg_file)

        logger.info(f"Building DPO data: {len(pos_data)} positive, {len(neg_data)} negative")

        neg_by_q: Dict[str, list] = {}
        for n in neg_data:
            q = n.get('question', '')
            neg_by_q.setdefault(q, []).append(n)

        dpo_raw = []
        for item in pos_data:
            question = item.get('question', '')
            positives = item.get('positive', [])
            if isinstance(positives, dict):
                positives = [positives]

            neg_list = neg_by_q.get(question, [])

            for pos in positives:
                pos_dag = pos.get('dag', '')
                pos_reasoning = pos.get('dag_reasoning', '')
                model_name = pos.get('model', '')

                for neg in neg_list:
                    neg_dag = neg.get('negative_dag', '')
                    dpo_raw.append({
                        'prompt': f"Instruct:\n{self.instruct}\n\nQuestion:\n{question}",
                        'chosen': f"Causal Graph:\n\n{pos_dag}\n\nReasoning:\n\n{pos_reasoning}",
                        'rejected': f"Causal Graph:\n\n{neg_dag}",
                        'question': question,
                        'gold_answer': item.get('gold_answer'),
                        'model': model_name,
                    })

        merged_path = os.path.join(batches_dir, "dpo_raw.json")
        save_json(dpo_raw, merged_path)
        logger.info(f"Raw DPO pairs: {len(dpo_raw)}")

        cleaner = DataCleaner(self.config)
        final_path = os.path.join(stage_dir, "dpo_final.json")
        stats = cleaner.clean(dpo_raw, final_path, max_length=self.config.processing.max_length)

        save_preview(load_json(final_path), self.config.paths.preview_dir, "dpo_preview.json")

        logger.info(f"DPO data built: {stats['kept']} kept, {stats['removed']} removed")
        return final_path
