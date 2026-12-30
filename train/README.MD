## 新增功能实现总结

### 需求回顾
根据 [新增功能.md](file:///workspace/legacy/docs/新增功能.md) 的要求，实现了以下5项功能：

### 1. 分数据集和模型训练

**新增入口** [train.py](file:///workspace/legacy/train.py) — 支持按模型和数据集分别训练：

```bash
# 列出所有已注册的模型和数据集
python train.py --list

# 训练指定模型+数据集
python train.py --model gemma-7b-it --dataset final_dataset

# 训练所有模型×数据集组合
python train.py

# 覆盖训练超参数
python train.py --model gemma-7b-it --dataset final_dataset --learning_rate 1e-4 --num_epochs 5
```

### 2. 模型和数据集通过独立配置文件设置

**注册表配置** [config/registry.yaml](file:///workspace/legacy/config/registry.yaml) — 集中管理所有已注册的模型和数据集，以及GPU配置

**模型配置**（每个模型独立配置文件）：
- [config/models/gemma-7b-it.yaml](file:///workspace/legacy/config/models/gemma-7b-it.yaml)
- [config/models/mistral-7b-it.yaml](file:///workspace/legacy/config/models/mistral-7b-it.yaml)

**数据集配置** [config/datasets/final_dataset.yaml](file:///workspace/legacy/config/datasets/final_dataset.yaml)

### 3. 每个模型独立训练超参数

每个模型配置文件包含完整的模型参数、LoRA参数和训练超参数。例如 `gemma-7b-it` 的学习率为 `5e-5`，而 `mistral-7b-it` 为 `3e-5`。

### 4. 适配器按模型和数据集分目录存储

目录结构：
```
adapters/
  gemma-7b-it/           # 模型目录
    final_dataset/        # 数据集目录
      checkpoint-xxx/
      final/
    another_dataset/      # 同一模型不同数据集
      ...
  mistral-7b-it/
    final_dataset/
      ...
```

### 5. GPU自动切换和OOM重试机制

**GPU管理模块** [src/gpu_manager.py](file:///workspace/legacy/src/gpu_manager.py)：

- 默认使用GPU0
- 遇到OOM错误 → 自动切换到GPU1
- 仍OOM → 等待20分钟 → 重新从GPU0依次尝试
- 循环直到成功

GPU配置在 [registry.yaml](file:///workspace/legacy/config/registry.yaml) 中集中管理，可通过 `--no_gpu_fallback` 禁用。

### 新增/修改的文件

| 文件 | 操作 | 说明 |
|------|------|------|
| `config/registry.yaml` | 新增 | 模型/数据集注册表 + GPU配置 |
| `config/models/gemma-7b-it.yaml` | 新增 | Gemma模型训练配置 |
| `config/models/mistral-7b-it.yaml` | 新增 | Mistral模型训练配置 |
| `config/datasets/final_dataset.yaml` | 新增 | 数据集配置 |
| `src/registry.py` | 新增 | 注册表加载和配置合并模块 |
| `src/gpu_manager.py` | 新增 | GPU自动切换和OOM重试模块 |
| `src/config.py` | 修改 | 新增 `load_config_from_registry` 函数和 `--model`/`--dataset`/`--registry`/`--no_gpu_fallback` 参数 |
| `main.py` | 修改 | 支持按模型/数据集分目录存储 + GPU自动切换 |
| `train.py` | 新增 | 按模型和数据集分别训练的入口脚本 |


# 列出可用模型和数据集
python test.py --list

# 测试指定模型和数据集
python test.py --model gemma-7b-it --dataset GSM8K

# 自定义参数
python test.py --model gemma-7b-it --dataset GSM8K --test_samples 50 --temperature 0.5