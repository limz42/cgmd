import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# 论文式 (3)：数值答案用容差匹配，离散答案用归一化精确匹配。
# 默认容差与 eval 侧 (eval/src/evaluators/gsm8k.py) 对齐（< 0.01），
# 同时给出相对容差以覆盖大数答案（如 1,250,000 vs 1250001）。
DEFAULT_ABS_TOL = 0.01
DEFAULT_REL_TOL = 1e-4

_NUMBER_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
)
_FRACTION_RE = re.compile(r"^\s*[-+]?\d+\s*/\s*\d+\s*$")

_YES_TOKENS = {"yes", "true", "correct", "y"}
_NO_TOKENS = {"no", "false", "incorrect", "n"}


def extract_answer_from_reasoning(reasoning: str, pattern: str = r"Final Answer:\s*(.+?)(?:\n|$)") -> Optional[str]:
    if not reasoning:
        return None

    patterns = [
        pattern,
        r"(?:The\s+)?answer\s+is\s+\[?([^\]\n\.]+(?:\.\d+)?)\]?\s*(?:\.|\n|$)",
        r"####\s*([^\n]+)",
    ]
    for answer_pattern in patterns:
        match = re.search(answer_pattern, reasoning, re.IGNORECASE)
        if match:
            answer = match.group(1).strip().strip("[]*` ")
            if answer:
                return answer
    return None


def extract_number(text) -> Optional[float]:
    """从答案字符串中抽取数值（支持千分位、货币符号、单位、百分号、简单分数）。

    返回 None 表示不是数值答案。像 "no solution" / "yes" 这类离散答案返回 None。
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    # 百分比："12%" -> 12（与 gold 的书写保持一致；不在这里做 /100 转换）
    s = s.replace(",", "").replace("−", "-").replace("–", "-")

    if _FRACTION_RE.match(s):
        try:
            num, den = s.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f != 0 else None
        except ValueError:
            return None

    matches = _NUMBER_RE.findall(s)
    if not matches:
        return None
    # 只接受"整串基本就是一个数字（允许前后有货币/单位）"的情况，
    # 避免把 "Step 3: 42" 之类的文本误判成数值答案。
    stripped = s
    for m in matches:
        stripped = stripped.replace(m, " ", 1)
    remainder = re.sub(r"[^A-Za-z]", "", stripped)
    # 允许的残余噪声：货币/单位/百分号/量词（如 $, dollars, miles, kg, %）
    if len(matches) > 1 and len(remainder) > 8:
        return None
    try:
        return float(matches[0])
    except ValueError:
        return None


def normalize_answer(answer) -> str:
    """离散答案归一化：小写、去标点/引号、压缩空白、统一 yes/no。"""
    if answer is None:
        return ""
    s = str(answer).strip().lower()
    # 去掉 LaTeX / 货币符号与常见包裹符
    s = s.replace("\\boxed{", "").replace("}", "")
    s = s.replace("$", "").replace("%", "")
    # 去掉首尾标点与引号（"Yes." -> "yes"，"'no'" -> "no"）
    s = s.strip(" \t\r\n\"'`.,;:!?()[]{}")
    s = re.sub(r"\s+", " ", s)
    # 去掉英文冠词（"the answer" 类噪声）；单字母答案（选项 A）不做此处理
    if len(s.split()) > 1:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
    if s in _YES_TOKENS:
        return "yes"
    if s in _NO_TOKENS:
        return "no"
    return s


def check_answer_match(
    dag_answer,
    gold_answer,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> bool:
    """论文式 (3) 的答案匹配：数值走容差，离散走归一化精确匹配。"""
    if dag_answer is None:
        return False

    # 先尝试数值容差匹配（数字型 gold / 带单位的预测）
    num_pred = extract_number(dag_answer)
    num_gold = extract_number(gold_answer)
    if num_pred is not None and num_gold is not None:
        if abs(num_pred - num_gold) <= abs_tol:
            return True
        scale = max(abs(num_pred), abs(num_gold))
        return abs(num_pred - num_gold) <= rel_tol * scale

    # 数值型 gold 但预测里没抽到数字：再试一次纯字符串比较，失败则 False
    if num_gold is not None and num_pred is None:
        return normalize_answer(dag_answer) == normalize_answer(gold_answer)

    # 离散答案：归一化精确匹配
    norm_pred = normalize_answer(dag_answer)
    norm_gold = normalize_answer(gold_answer)
    if norm_pred == norm_gold:
        return True

    # 预测是选项字母而 gold 是选项文本（或反之）时，允许包含匹配
    if len(norm_pred) == 1 and norm_pred.isalpha() and norm_gold:
        return False
    return False


def load_json(path: str) -> list:
    import json
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, path: str):
    import json, os
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
