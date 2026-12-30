"""DAG 文本解析与校验（无 vllm 依赖）。

从 `neg_generator.py` 抽出来，使 `sft_builder` / `dag_generator` 能在没有
vllm 的环境（如基础 .venv）里做结构校验，也避免仅为 `is_valid_dag`
就加载整个推理栈。
"""

import re
import logging
from typing import List, Tuple

import networkx as nx

logger = logging.getLogger(__name__)

DAG_CLAUSE_PATTERN = r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)'


def strip_code_fence(dag_text: str) -> str:
    text = (dag_text or "").strip()
    if text.startswith('```'):
        text = re.sub(r'^```.*?\n', '', text)
        text = re.sub(r'\n```$', '', text)
    return text


def parse_dag_text(dag_text: str) -> nx.DiGraph:
    """把 `[Causes]: c1, c2 [Effect]: e` 文本解析成有向图。"""
    G = nx.DiGraph()
    for causes_str, effect_str in re.findall(DAG_CLAUSE_PATTERN, strip_code_fence(dag_text)):
        causes = [c.strip() for c in causes_str.split(',') if c.strip()]
        effect = effect_str.strip()
        if effect and causes:
            for cause in causes:
                G.add_edge(cause, effect)
    return G


def extract_clauses(dag_text: str) -> List[Tuple[int, int, str, str]]:
    """返回每个因果对的 (start, end, causes, effect)，区间相对原文。"""
    out = []
    for m in re.finditer(DAG_CLAUSE_PATTERN, strip_code_fence(dag_text)):
        out.append((m.start(), m.end(), m.group(1), m.group(2)))
    return out


def is_valid_dag(dag_text: str) -> bool:
    """非空 + 可解析出节点 + 无环。"""
    try:
        if not dag_text or not dag_text.strip():
            return False
        G = parse_dag_text(dag_text)
        return G.number_of_nodes() > 0 and nx.is_directed_acyclic_graph(G)
    except Exception:
        return False


def check_isomorphic(dag1_text: str, dag2_text: str) -> bool:
    try:
        G1 = parse_dag_text(dag1_text)
        G2 = parse_dag_text(dag2_text)
        if G1.number_of_nodes() != G2.number_of_nodes():
            return False
        return nx.is_isomorphic(G1, G2)
    except Exception as e:
        logger.warning(f"Isomorphism check error: {e}")
        return False


def extract_dag_from_text(text: str) -> str:
    match = re.search(r'<dag>(.*?)</dag>', text or "", re.DOTALL)
    return match.group(1).strip() if match else ""
