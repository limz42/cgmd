import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)


def _sample_length(sample: Dict) -> int:
    total = 0
    for key in ['prompt', 'chosen', 'rejected', 'instruction', 'input', 'output', 'question', 'dag']:
        if key in sample and isinstance(sample[key], str):
            total += len(sample[key])
    if total == 0:
        for v in sample.values():
            if isinstance(v, str):
                total += len(v)
    return total


def _is_valid_format(sample: Dict) -> bool:
    if 'prompt' in sample and 'chosen' in sample and 'rejected' in sample:
        return bool(sample['prompt'] and sample['chosen'] and sample['rejected'])
    if 'instruction' in sample and 'output' in sample:
        return bool(sample['instruction'] and sample['output'])
    return True


class DataCleaner:
    def __init__(self, config):
        self.config = config

    def clean(self, data: List[Dict], output_path: str, max_length: int = 2000) -> Dict:
        from .utils import save_json

        kept = []
        removed_too_long = 0
        removed_bad_format = 0

        for sample in data:
            length = _sample_length(sample)
            if length > max_length:
                removed_too_long += 1
                continue
            if not _is_valid_format(sample):
                removed_bad_format += 1
                continue
            kept.append(sample)

        save_json(kept, output_path)
        stats = {
            'total': len(data),
            'kept': len(kept),
            'removed': removed_too_long + removed_bad_format,
            'removed_too_long': removed_too_long,
            'removed_bad_format': removed_bad_format,
        }
        logger.info(f"Cleaning: {stats['kept']}/{stats['total']} kept, {stats['removed']} removed "
                     f"(long={removed_too_long}, format={removed_bad_format})")
        return stats
