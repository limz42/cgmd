# 原始数据集（Raw Data）

本目录只保存任务使用的最原始数据集划分，不包含任何图生成、DAG 解析、融合、自蒸馏、验证筛选等增强数据，也不包含任何模型输出或评测结果。

## 目录

```text
data/
├── train/                  # 原始训练集
│   ├── ANLI.json
│   ├── ARC.json
│   ├── CSQA.json
│   ├── Date.json
│   ├── GSM8K.json
│   ├── MATH.json
│   ├── SQA.json
│   └── TabMWP.json
├── test/                   # 官方测试集（原样保留）
│   ├── ANLI_test.json
│   ├── ARC_test.json
│   ├── CSQA_test.json
│   ├── Date_test.json
│   ├── GSM8K_test.json
│   ├── MATH_test.json
│   ├── SQA_test.json
│   └── TabMWP_test.json
└── README.md
```

## 各数据集规模

| 数据集 | 训练集条数 | 测试集条数 |
|---|---:|---:|
| ANLI | 883 | 1200 |
| ARC | 1405 | 1172 |
| CSQA | 6437 | 1221 |
| Date | 199 | 169 |
| GSM8K | 5948 | 1319 |
| MATH | 1268 | 5000 |
| SQA | 1678 | 229 |
| TabMWP | 15416 | 7686 |

## 字段说明

### 训练集 `train/<DS>.json`

每个文件均为 JSON 数组，每条样本只保留两个原始字段：

```json
{
  "question": "……",
  "gold_answer": "……"
}
```

原始数据加载文件中附带的推理文本、图相关字段（如 `forward_reasoning`、`positive`、`negative`、`fused_dag`、`fused_dag_reasoning` 等）属于上游生成/增强内容，已全部剔除。

### 测试集 `test/<DS>_test.json`

测试集原样保留官方字段：

- 所有数据集均包含 `question`、`gold_answer`；
- `MATH_test.json` 额外包含 `gold_explanation`、`level`、`type`；
- `SQA_test.json`、`ANLI_test.json` 额外包含 `gold_explanation`（如原文件提供）。

## 与代码默认路径对应关系

代码中各子项目默认从各自目录读取数据：

- 训练：`train/config/datasets/<DS>.yaml` 中的 `data_path` 为相对 `train/` 的 `data/input/<DS>.json`；
- 评测：`eval/src/evaluate.py` 默认从 `eval/data/<DS>_test.json` 读取测试集。

如需直接运行代码，可将本目录数据复制到对应位置：

```bash
mkdir -p train/data/input eval/data
cp data/train/*.json train/data/input/
cp data/test/*_test.json eval/data/
```

## 数据清洗与使用说明

- 训练集字段从原始数据加载文件中抽取 `question` 与 `gold_answer`，不改变样本顺序、数量或取值；
- 测试集按原始文件完整复制，未做任何增删；
- 所有数据文件均为 UTF-8 编码的 JSON 数组；
- 本目录不包含 `GSM8K_smoke`、`GSM8K_fused`、`MATH_jlight*` 等派生/调试数据集，也不包含 `eval/context_test` 的图格式测试集；这些需要在需要时由代码重新生成或另行准备。
