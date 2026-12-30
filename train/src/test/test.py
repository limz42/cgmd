# 使用LoRA适配器进行推理测试
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# base_model_path = "/workspace/models/google/gemma-7b-it"
base_model_path = "/workspace/models/mistralai/Mistral-7B-Instruct-v0.3"
adapter_path = "/workspace/legacy/unsloth_train/adapters/final"

model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter_path).eval()

tokenizer = AutoTokenizer.from_pretrained(base_model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

messages = [
    {"role": "user", "content": "# Instruct\nYour task is to analyze a given question and construct a causal graph (DAG) that captures the causal relationships between key variables and events.\n\n# Question\nHannah is making banana bread. She needs to use 3 cups of flour for every cup of banana mush. It takes 4 bananas to make one cup of mush. If Hannah uses 20 bananas, how many cups of flour should she use?"},
]
input_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )
response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
