"""
重新融合fewshot文件中的fused_dag和fused_dag_reasoning字段
使用大模型提取关键步骤、合并共识、剔除冗余、补充缺失，生成简洁完整的融合内容
"""

import os
import re
import sys
import json
import logging
import argparse
import traceback
from datetime import datetime
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

INPUT_FILE = "./data-generate/fusion/data/fewshot/ANLI_fewshot.json"
OUTPUT_DIR = "./data-generate/fusion/data/fewshot"
TEMPLATES_DIR = "./data-generate/fusion/templates"
DEBUG_DIR = "./data-generate/fusion/logs/debug"
STATE_DIR = "./data-generate/fusion/data/output/state"
MODEL_PATH = "/workspace/models/meta-llama"
MODEL_NAME = "Llama-3.1-8B-Instruct"
BATCH_SIZE = 16
SAVE_FREQUENCY = 16
TEMPERATURE = 0.3
MAX_TOKENS = 4096
TOP_P = 0.9
MAX_MODEL_LEN = 4096

STATE_FILE = "refuse_state.json"


def ensure_directories():
    for dir_path in [DEBUG_DIR, STATE_DIR]:
        os.makedirs(dir_path, exist_ok=True)


def load_template(filename: str) -> str:
    path = os.path.join(TEMPLATES_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Template not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def format_reasonings(positive_responses: List[Dict]) -> str:
    formatted_parts = []
    for i, response in enumerate(positive_responses, 1):
        reasoning = response.get("dag_reasoning", "")
        if reasoning:
            formatted_parts.append(f"**Reasoning {i}:**\n{reasoning}")
    return "\n\n".join(formatted_parts)


def format_dags(positive_responses: List[Dict]) -> str:
    formatted_parts = []
    for i, response in enumerate(positive_responses, 1):
        dag = response.get("dag", "")
        if dag:
            formatted_parts.append(f"**DAG {i}:**\n{dag}")
    return "\n\n".join(formatted_parts)


def build_reasoning_prompt(sample: Dict, template: str) -> str:
    question = sample.get("question", "")
    reasonings = format_reasonings(sample.get("positive", []))
    return template.format(question=question, reasonings=reasonings)


def build_dag_prompt(sample: Dict, template: str) -> str:
    question = sample.get("question", "")
    dags = format_dags(sample.get("positive", []))
    return template.format(question=question, dags=dags)


def extract_answer_from_reasoning(reasoning: str) -> Optional[str]:
    pattern = r"Final Answer:\s*(.+?)(?:\n|$)"
    match = re.search(pattern, reasoning, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def save_debug_log(prompts: List[str], outputs: List[str], batch_idx: int, log_type: str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(DEBUG_DIR, f"refuse_{log_type}_batch_{timestamp}_{batch_idx}.json")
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


def save_state(processed_idx: int, results: List[Dict]):
    state_file = os.path.join(STATE_DIR, STATE_FILE)
    state = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "processed_idx": processed_idx,
        "results": results
    }
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    logger.info(f"State saved: processed {processed_idx} samples")


def load_state() -> Optional[Dict]:
    state_file = os.path.join(STATE_DIR, STATE_FILE)
    if os.path.exists(state_file):
        with open(state_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def clear_state():
    state_file = os.path.join(STATE_DIR, STATE_FILE)
    if os.path.exists(state_file):
        os.remove(state_file)
        logger.info("State cleared")


def save_statistics(results: List[Dict], output_dir: str):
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
    
    stats_file = os.path.join(output_dir, "refuse_statistics.json")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logger.info(f"Statistics saved: {stats_file}")
    logger.info(f"Total: {total}, Success: {success}, Failed: {failed}")
    logger.info(f"Answer distribution: {answer_counts}")


class ModelManager:
    def __init__(self, model_name: str, model_path: str):
        self.model_name = model_name
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
    
    def load_model(self):
        full_path = self.model_name if os.path.sep in self.model_name \
            else os.path.join(self.model_path, self.model_name)
        
        logger.info(f"Loading model: {full_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(full_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            full_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        logger.info("Model loaded successfully")
    
    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        torch.cuda.empty_cache()
        logger.info("Model unloaded")
    
    def format_chat_prompt(self, content: str) -> str:
        messages = [{"role": "user", "content": content}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    
    def generate_batch(self, prompts: List[str], temperature: float, max_tokens: int, top_p: float) -> List[str]:
        outputs = []
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            output = self.tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            outputs.append(output)
        return outputs


def refuse_batch(
    samples: List[Dict],
    model_mgr: ModelManager,
    reasoning_template: str,
    dag_template: str,
    start_idx: int = 0
) -> List[Dict]:
    results = []
    
    for i in range(start_idx, len(samples), BATCH_SIZE):
        batch = samples[i:i + BATCH_SIZE]
        batch_idx = i // BATCH_SIZE
        logger.info(f"Processing batch {batch_idx + 1} (samples {i}-{i + len(batch) - 1})")
        
        reasoning_prompts = []
        dag_prompts = []
        
        for sample in batch:
            reasoning_prompt = build_reasoning_prompt(sample, reasoning_template)
            dag_prompt = build_dag_prompt(sample, dag_template)
            reasoning_prompts.append(model_mgr.format_chat_prompt(reasoning_prompt))
            dag_prompts.append(model_mgr.format_chat_prompt(dag_prompt))
        
        reasoning_outputs = model_mgr.generate_batch(
            reasoning_prompts,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            top_p=TOP_P
        )
        
        save_debug_log(reasoning_prompts, reasoning_outputs, batch_idx, "reasoning")
        
        dag_outputs = model_mgr.generate_batch(
            dag_prompts,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            top_p=TOP_P
        )
        
        save_debug_log(dag_prompts, dag_outputs, batch_idx, "dag")
        
        for sample, reasoning_output, dag_output in zip(batch, reasoning_outputs, dag_outputs):
            result = sample.copy()
            result["fused_dag_reasoning"] = reasoning_output
            result["fused_dag"] = dag_output
            result["fused_dag_answer"] = extract_answer_from_reasoning(reasoning_output)
            results.append(result)
        
        if len(results) >= SAVE_FREQUENCY:
            save_state(i + len(batch), results)
    
    return results


def run_refuse(input_file: str, output_dir: str, resume: bool = False) -> str:
    logger.info(f"\n{'='*60}")
    logger.info(f"Refuse Engine Starting")
    logger.info(f"Input: {input_file}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Resume: {resume}")
    logger.info(f"{'='*60}")
    
    ensure_directories()
    
    with open(input_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    logger.info(f"Loaded {len(samples)} samples from {input_file}")
    
    reasoning_template = load_template("refuse_reasoning.md")
    dag_template = load_template("refuse_dag.md")
    
    start_idx = 0
    existing_results = []
    
    if resume:
        state = load_state()
        if state:
            start_idx = state.get("processed_idx", 0)
            existing_results = state.get("results", [])
            logger.info(f"Resuming from state: processed_idx={start_idx}")
    
    model_mgr = ModelManager(MODEL_NAME, MODEL_PATH)
    
    try:
        model_mgr.load_model()
        
        if start_idx > 0:
            remaining_samples = samples[start_idx:]
            new_results = refuse_batch(
                remaining_samples, model_mgr, reasoning_template, dag_template, 0
            )
            results = existing_results + new_results
        else:
            results = refuse_batch(
                samples, model_mgr, reasoning_template, dag_template, 0
            )
        
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_refused.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved: {output_file}, {len(results)} samples")
        
        save_statistics(results, output_dir)
        clear_state()
        model_mgr.unload_model()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Refuse Complete!")
        logger.info(f"Output: {output_file}")
        logger.info(f"{'='*60}")
        
        return output_file
        
    except Exception as e:
        logger.error(f"Error in refuse: {e}\n{traceback.format_exc()}")
        if hasattr(model_mgr, 'unload_model'):
            model_mgr.unload_model()
        raise


def main():
    parser = argparse.ArgumentParser(description="重新融合fewshot文件中的推理和DAG")
    parser.add_argument("--input", type=str, default=INPUT_FILE, help="输入文件路径")
    parser.add_argument("--output", type=str, default=OUTPUT_DIR, help="输出目录")
    parser.add_argument("--resume", type=bool, default=False, help="是否从断点续传")
    args = parser.parse_args()
    
    run_refuse(args.input, args.output, args.resume)


if __name__ == "__main__":
    main()