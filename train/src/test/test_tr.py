import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# from unsloth import FastLanguageModel
import torch

# from unsloth import FastLanguageModel
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "/workspace/models/google/gemma-7b-it"
# model_path = "/workspace/models/unsloth/gemma-7b-it-bnb-4bit"
# model_path = "/workspace/models/mistralai/Mistral-7B-Instruct-v0.3"

# # 用 FastLanguageModel 加载模型主体（保持训练兼容）
# model, _ = FastLanguageModel.from_pretrained(
#     model_name = model_path,
#     # model_type = "gemma",
#     max_seq_length = 2048,
#     load_in_4bit = True,  # 按你的显存
# )

# # 用标准方式加载 tokenizer，完全覆盖前面可能错误的 tokenizer
# tokenizer = AutoTokenizer.from_pretrained(model_path)

# # 如果有 pad_token 未设置，补上（Gemma 通常没有 pad_token）
# if tokenizer.pad_token is None:
#     tokenizer.pad_token = tokenizer.eos_token
def test_unsloth_model():
    print("test_unsloth_model")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,  # 训练完保存的目录
        max_seq_length = 2048,
        load_in_4bit = False,
    )
    FastLanguageModel.for_inference(model)

    input_text = "The capital of France is"
    inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

    # 打印一下 input_ids 和解码结果，确保没有乱码
    print("Input IDs:", inputs["input_ids"])
    print("Decoded:", tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False))

    outputs = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=True,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    # 注意：skip_special_tokens=False 可以看到是否生成了 <bos> 或其他特殊 token
    print("Full output:", tokenizer.decode(outputs[0], skip_special_tokens=False))
    print("Cleaned output:", tokenizer.decode(outputs[0], skip_special_tokens=True))



def test_transformers_model():
    print("test_transformers_model")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    # model = PeftModel.from_pretrained(model, adapter_path).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_text = "The capital of France is"
    inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

    # 打印一下 input_ids 和解码结果，确保没有乱码
    print("Input IDs:", inputs["input_ids"])
    print("Decoded:", tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False))

    outputs = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=True,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    # 注意：skip_special_tokens=False 可以看到是否生成了 <bos> 或其他特殊 token
    print("Full output:", tokenizer.decode(outputs[0], skip_special_tokens=False))
    print("Cleaned output:", tokenizer.decode(outputs[0], skip_special_tokens=True))

# test_unsloth_model()
print("-----------------------------------------------------")
test_transformers_model()