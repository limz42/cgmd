import os
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def load_prompt(prompts_dir: str, stage: str, filename: str) -> str:
    path = os.path.join(prompts_dir, stage, filename)
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    logger.debug(f"Loaded prompt: {path}")
    return content


def load_fewshot(prompts_dir: str, stage: str, dataset_name: str) -> List[Dict]:
    fewshot_dir = os.path.join(prompts_dir, stage, "fewshot")
    base_name = os.path.splitext(dataset_name)[0]

    target_path = os.path.join(fewshot_dir, f"{base_name}.json")
    if os.path.exists(target_path):
        with open(target_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded fewshot for dataset '{base_name}': {target_path}")
        return data

    default_path = os.path.join(fewshot_dir, "default.json")
    if os.path.exists(default_path):
        with open(default_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded default fewshot: {default_path}")
        return data

    if os.path.isdir(fewshot_dir):
        for f_name in sorted(os.listdir(fewshot_dir)):
            if f_name.endswith('.json'):
                fallback_path = os.path.join(fewshot_dir, f_name)
                with open(fallback_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                logger.info(f"Loaded fallback fewshot: {fallback_path}")
                return data

    logger.warning(f"No fewshot found for stage='{stage}', dataset='{dataset_name}'")
    return []


def format_fewshot_examples(fewshot_template: str, fewshot_data: List[Dict],
                            num_examples: int = 3) -> str:
    formatted_parts = []
    for i, example in enumerate(fewshot_data[:num_examples]):
        try:
            formatted = fewshot_template.format(index=i + 1, **example)
            formatted_parts.append(formatted)
        except KeyError as e:
            logger.warning(f"Missing key {e} in fewshot example {i+1}, skipping")
            continue
    return "\n".join(formatted_parts)


def format_prompt_with_fewshot(template: str, fewshot_template: str,
                               fewshot_data: List[Dict], num_examples: int = 3,
                               **task_kwargs) -> str:
    examples_str = ""
    if fewshot_data and fewshot_template:
        examples_str = format_fewshot_examples(fewshot_template, fewshot_data, num_examples)

    result = template.format(examples=examples_str, **task_kwargs)
    return result
