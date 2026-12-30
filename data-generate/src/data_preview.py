import json
import os
import random
import logging

logger = logging.getLogger(__name__)


def save_preview(data: list, output_dir: str, filename: str, n: int = 10):
    if not data:
        return
    os.makedirs(output_dir, exist_ok=True)
    preview = random.sample(data, min(n, len(data)))
    path = os.path.join(output_dir, filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(preview, f, indent=2, ensure_ascii=False)
    logger.info(f"Preview saved: {path} ({len(preview)} samples)")
