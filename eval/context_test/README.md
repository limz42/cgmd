
# 全量测试
python context_test/src/context_test.py --mode full --models gemma-7b-it --datasets GSM8K

# 灵活测试（指定单个场景）
python context_test/src/context_test.py --mode flexible --model gemma-7b-it --dataset GSM8K --template zero_shot

# 限制样本数量（快速测试）
python context_test/src/context_test.py --mode full --max-samples 100 --batch-size 32


# 模板组合说明
* context_test/templates/helper路径下：
    * xxx_fewshot.md 类型的文件使用对应测试数据集的fewshot文件中被选中的样本对应的字段填充
    * role.md 用来填充所有的role字段
* context_test/templates 路径下：
    * role 字段使用role.md 中的内容填充
    * examples 字段只有xxx_few_shot.md 类型的文件才拥有，使用对应的xxx_fewshot.md格式化后的内容填充
    * 其他字段使用样本的对应字段填充
