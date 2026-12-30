"""e-SNLI evaluator - e-SNLI is ANLI-format 3-class NLI with explanations."""

from src.evaluators.anli import ANLIEvaluator


class ESNLIEvaluator(ANLIEvaluator):
    """Evaluator for e-SNLI (entailment / neutral / contradiction, A-C).

    e-SNLI 与 ANLI 的任务形式和选项字母完全一致（A=entailment, B=neutral,
    C=contradiction），因此直接复用 ANLI 的抽取与判定逻辑；另加一层空白/
    大小写归一化以兼容不同来源的标注。
    """

    def evaluate_answer(self, predicted: str, gold) -> bool:
        return str(predicted).strip().upper() == str(gold).strip().upper()
