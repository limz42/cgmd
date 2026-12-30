"""DAG structural metrics for CGMD evaluation.

Complements answer accuracy with the structural signals the paper reports
(DAG effectiveness / acyclicity / edge agreement):

    dag_parse_rate     fraction of responses containing at least one parsable
                       ``[Causes]: ... [Effect]: ...`` clause
    dag_acyclic_rate   fraction of responses whose parsed graph is a valid DAG
                       (>=1 node and no cycle) — main structural metric
    dag_avg_edges      mean number of causal edges in a parsed graph
    dag_avg_nodes      mean number of nodes
    dag_node_coverage  mean fraction of **gold** nodes mentioned by the
                       response (graph nodes + reasoning text). Requires gold.
    dag_precision / dag_recall / dag_f1
                       edge-level agreement against the gold fused DAG.

Node/edge comparison is name-insensitive: node labels are canonicalized
(lowercase, markdown/backtick noise stripped, non-alphanumerics collapsed) so
that ``Cost of 5 phones`` and ``cost_of_5_phones`` compare equal.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:  # networkx is a light dependency but not guaranteed in every venv
    import networkx as nx
except ImportError:  # pragma: no cover - exercised only without networkx
    nx = None

_CLAUSE_RE = re.compile(r"\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)")
_DAG_SECTION_RE = re.compile(
    r"(?:#\s*DAG\b|Causal Graph\s*[:：]|##\s*Causal Graph)(.*?)(?:#\s*Reasoning\b|Reasoning\s*[:：]|$)",
    re.DOTALL | re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"^```.*?\n|\n```$", re.DOTALL)


def canonical_node(label: str) -> str:
    """Normalize a node label so naming variations compare equal."""
    s = (label or "").strip().strip("\"'`* ")
    s = s.replace("`", "").replace("*", "")
    s = re.sub(r"\\[a-zA-Z]+", "", s)          # LaTeX commands
    s = s.replace("$", "")
    s = s.lower()
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "_", s)
    return s.strip("_")


def extract_dag_section(response: str) -> str:
    """Pull out the causal-graph section of a combined (DAG || reasoning) answer."""
    if not response:
        return ""
    text = _CODE_FENCE_RE.sub("", response.strip())
    m = _DAG_SECTION_RE.search(text)
    if m:
        return m.group(1)
    return text


def parse_dag_text(dag_text: str) -> "nx.DiGraph":
    """Parse ``[Causes]: c1, c2 [Effect]: e`` lines into a directed graph."""
    graph = nx.DiGraph() if nx is not None else _MiniDiGraph()
    for causes_str, effect_str in _CLAUSE_RE.findall(dag_text or ""):
        effect = effect_str.strip()
        if not effect:
            continue
        for cause in causes_str.split(","):
            cause = cause.strip()
            if cause and canonical_node(cause) != canonical_node(effect):
                graph.add_edge(canonical_node(cause), canonical_node(effect))
    return graph


class _MiniDiGraph:
    """Very small fallback used when networkx is unavailable (cycle detection only)."""

    def __init__(self) -> None:
        self._edges: List[Tuple[str, str]] = []

    def add_edge(self, u: str, v: str) -> None:
        if (u, v) not in self._edges:
            self._edges.append((u, v))

    def number_of_nodes(self) -> int:
        return len({n for e in self._edges for n in e})

    def number_of_edges(self) -> int:
        return len(self._edges)

    def nodes(self):
        return {n for e in self._edges for n in e}

    def is_dag(self) -> bool:
        succ: Dict[str, List[str]] = {}
        for u, v in self._edges:
            succ.setdefault(u, []).append(v)
        WHITE, GREY, BLACK = 0, 1, 2
        colour: Dict[str, int] = {}

        def visit(node: str) -> bool:
            colour[node] = GREY
            for nxt in succ.get(node, []):
                c = colour.get(nxt, WHITE)
                if c == GREY:
                    return False
                if c == WHITE and not visit(nxt):
                    return False
            colour[node] = BLACK
            return True

        return all(colour.get(n, WHITE) != WHITE or visit(n) for n in list(succ))


def is_valid_dag(graph) -> bool:
    """True when the graph has >=1 node and no cycle."""
    if graph.number_of_nodes() == 0:
        return False
    if nx is not None and isinstance(graph, nx.DiGraph):
        return nx.is_directed_acyclic_graph(graph)
    return graph.is_dag()


def _edge_set(graph) -> set:
    if isinstance(graph, _MiniDiGraph):
        return set(graph._edges)
    return set(graph.edges())


def _node_set(graph) -> set:
    return set(graph.nodes())


def gold_dag_for_sample(sample: Dict[str, Any]) -> str:
    """Best-effort gold DAG lookup: fused > positive dict > positive list."""
    if not isinstance(sample, dict):
        return ""
    fused = sample.get("fused_dag")
    if fused:
        return fused
    pos = sample.get("positive")
    if isinstance(pos, dict) and pos.get("dag"):
        return pos["dag"]
    if isinstance(pos, list):
        for p in pos:
            if isinstance(p, dict) and p.get("dag"):
                return p["dag"]
    if sample.get("dag"):
        return sample["dag"]
    return ""


def analyze_response(
    response: str,
    gold_dag: Optional[str] = None,
) -> Dict[str, Any]:
    """Structural metrics for a single response."""
    dag_section = extract_dag_section(response)
    has_markers = bool(_CLAUSE_RE.search(dag_section or ""))
    graph = parse_dag_text(dag_section)
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    acyclic = is_valid_dag(graph) if n_nodes > 0 else False

    out: Dict[str, Any] = {
        "dag_parsed": has_markers,
        "dag_acyclic": acyclic,
        "dag_nodes": n_nodes,
        "dag_edges": n_edges,
    }

    if gold_dag:
        gold_graph = parse_dag_text(gold_dag)
        gold_edges = _edge_set(gold_graph)
        pred_edges = _edge_set(graph)
        gold_nodes = _node_set(gold_graph)
        hit_edges = gold_edges & pred_edges

        out["dag_edge_precision"] = len(hit_edges) / len(pred_edges) if pred_edges else 0.0
        out["dag_edge_recall"] = len(hit_edges) / len(gold_edges) if gold_edges else 0.0
        p, r = out["dag_edge_precision"], out["dag_edge_recall"]
        out["dag_edge_f1"] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        mentioned = {n for e in pred_edges for n in e}
        text_norm = canonical_node(response or "")
        for node in gold_nodes:
            if node and node in text_norm:
                mentioned.add(node)
        out["dag_node_coverage"] = (
            len(gold_nodes & mentioned) / len(gold_nodes) if gold_nodes else 0.0
        )
        out["dag_gold_edges"] = len(gold_edges)

    return out


def _mean(values: Iterable[float]) -> float:
    vals = [v for v in values if v is not None]
    return float(statistics.mean(vals)) if vals else 0.0


def aggregate(samples: List[Dict[str, Any]], gold_dags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Aggregate per-sample structural metrics.

    Args:
        samples: list of dicts with a ``response`` field (evaluator results).
        gold_dags: optional parallel list of gold DAG texts; when supplied,
            edge P/R/F1 and node coverage are also reported.
    """
    n = len(samples)
    per_sample = []
    for i, s in enumerate(samples):
        gold = gold_dags[i] if gold_dags is not None and i < len(gold_dags) else None
        per_sample.append(analyze_response(s.get("response", ""), gold))

    parsed = sum(1 for m in per_sample if m["dag_parsed"])
    acyclic = sum(1 for m in per_sample if m["dag_acyclic"])
    nodes = [m["dag_nodes"] for m in per_sample if m["dag_nodes"] > 0]
    edges = [m["dag_edges"] for m in per_sample if m["dag_nodes"] > 0]

    metrics: Dict[str, Any] = {
        "responses_analyzed": n,
        "dag_parse_rate": parsed / n if n else 0.0,
        "dag_acyclic_rate": acyclic / n if n else 0.0,
        "dag_valid_rate_among_parsed": acyclic / parsed if parsed else 0.0,
        "dag_avg_edges": _mean(edges),
        "dag_avg_nodes": _mean(nodes),
        "dag_median_edges": float(statistics.median(edges)) if edges else 0.0,
        "networkx_available": nx is not None,
    }

    if gold_dags is not None:
        metrics.update({
            "dag_edge_precision": _mean(m.get("dag_edge_precision") for m in per_sample),
            "dag_edge_recall": _mean(m.get("dag_edge_recall") for m in per_sample),
            "dag_edge_f1": _mean(m.get("dag_edge_f1") for m in per_sample),
            "dag_node_coverage": _mean(m.get("dag_node_coverage") for m in per_sample),
            "samples_with_gold_dag": sum(1 for g in gold_dags if g),
        })

    return {"metrics": metrics, "per_sample": per_sample}


def write_dag_metrics(
    results_path: str,
    summary: Dict[str, Any],
    gold_dags: Optional[List[str]] = None,
) -> str:
    """Compute and persist ``dag_metrics.json`` next to ``results_path``."""
    samples = summary.get("results", summary if isinstance(summary, list) else [])
    agg = aggregate(samples, gold_dags)
    out = {
        "results_path": results_path,
        "dataset": summary.get("dataset"),
        "accuracy": summary.get("accuracy"),
        "total_samples": summary.get("total_samples"),
        **agg["metrics"],
    }
    out_path = os.path.join(os.path.dirname(results_path), "dag_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out_path


def gold_dags_from_file(data_path: str) -> Optional[List[str]]:
    """Load gold DAGs aligned with an eval dataset file, if the field exists."""
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, list):
        return None
    dags = [gold_dag_for_sample(s) for s in data]
    return dags if any(dags) else None
