"""MATH evaluator - Advanced Math problems."""

import re
from src.evaluators.base import BaseEvaluator, extract_final_answer

# 花括号感知的 \boxed{...}：支持嵌套（\boxed{\frac{1}{2}}）。原来的
# `\\boxed\{([^}]*)\}` 会在第一个右花括号处截断，把 \boxed{\frac{1}{2}}
# 变成 "frac{1{2"，导致正确回答被判错。
_BOXED_RE = re.compile(r"\\boxed\s*\{")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]*)\}")


def _strip_boxed(text: str) -> str:
    """移除所有 \\boxed{...}（含嵌套花括号），保留其内容。"""
    out = []
    i = 0
    while i < len(text):
        m = _BOXED_RE.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        j = m.end()
        start = j
        depth = 1
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append(text[start:j])
        i = j + 1
    return "".join(out)


def _strip_outer_wrapper(ans: str) -> str:
    """去掉**成对**的外层包裹符，例如 "(1,2)" -> "1,2"；不动 "sqrt(2)"。"""
    pairs = {"(": ")", "[": "]", "{": "}"}
    while len(ans) >= 2 and ans[0] in pairs and ans[-1] == pairs[ans[0]]:
        depth = 0
        balanced = True
        for i, ch in enumerate(ans):
            if ch == ans[0]:
                depth += 1
            elif ch == ans[-1]:
                depth -= 1
                if depth == 0 and i != len(ans) - 1:
                    balanced = False
                    break
        if not balanced:
            break
        ans = ans[1:-1]
    return ans


class MATHEvaluator(BaseEvaluator):
    """Evaluator for MATH dataset (advanced math with LaTeX)."""

    def _normalize_answer(self, ans) -> str:
        """Normalize math answers for comparison."""
        if ans is None:
            return ""
        ans = str(ans)
        # 1) 先展开嵌套的 \boxed{...}（必须早于其他 LaTeX 处理）
        ans = _strip_boxed(ans)
        # 2) 分数统一成 a/b：\frac/\dfrac/\tfrac
        ans = _FRAC_RE.sub(r"\1/\2", ans)
        # 3) \sqrt{x} -> sqrt(x)，与其他函数式写法对齐
        ans = _SQRT_RE.sub(r"sqrt(\1)", ans)
        ans = ans.replace("\\left", "").replace("\\right", "")
        ans = ans.replace("\\cdot", "*").replace("\\times", "*")
        ans = ans.replace("\\%", "%").replace("\\$", "$")
        for noise in ("\\!", "\\,", "\\;", "\\ ", "\\quad", "\\qquad"):
            ans = ans.replace(noise, "")
        # 4) 去掉剩余反斜杠但保留命令字母（sqrt, pi 等）
        ans = ans.replace("\\", "").replace("$", "")
        # 5) 去空白与包裹符（只去掉成对的外层括号，避免破坏 sqrt(2) 这类函数式）
        ans = re.sub(r"\s+", "", ans)
        ans = _strip_outer_wrapper(ans).rstrip(".")
        # 6) 数值统一：1/2 -> 0.5, 2.0 -> 2
        return self._canonical_number(ans)

    @staticmethod
    def _canonical_number(ans: str) -> str:
        m = re.fullmatch(r"(-?)(\d+)/(\d+)", ans)
        if m:
            sign = "-" if m.group(1) else ""
            num, den = int(m.group(2)), int(m.group(3))
            if den == 0:
                return ans
            if num % den == 0:
                return f"{sign}{num // den}"
            return f"{sign}{num / den:.10g}"
        if re.fullmatch(r"-?\d+\.\d+", ans):
            try:
                val = float(ans)
                return str(int(val)) if val == int(val) else f"{val:.10g}"
            except ValueError:
                return ans
        return ans

    def extract_answer(self, response: str, sample: dict) -> str:
        final_ans = extract_final_answer(response)
        return self._normalize_answer(final_ans)

    def evaluate_answer(self, predicted: str, gold) -> bool:
        pred_norm = self._normalize_answer(predicted)
        gold_norm = self._normalize_answer(gold)
        if pred_norm == gold_norm:
            return True
        # 等值但书写不同的数（0.5 vs 1/2 归一化后应已一致，这里兜底）
        try:
            return abs(float(pred_norm) - float(gold_norm)) < 1e-9
        except (TypeError, ValueError):
            return False
