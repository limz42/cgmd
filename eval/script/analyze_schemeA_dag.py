"""方案A 离线 DAG 质量指标：解析 eval 生成，计算 dag_acyclic_rate / dag_avg_edges / dag_avg_nodes / dag_parse_rate。

输入：eval/results/.../<dataset>/.../final/results.json（vLLM eval 产物，per-sample.response 为 combined 格式）
输出：打印 + 写入 <results_dir>/dag_metrics.json

用法：
  .venv/bin/python eval/script/analyze_schemeA_dag.py \
      --results eval/results/MATH_test/google/gemma-7b-it/eval_lora_template/final/results.json
"""
import argparse
import json
import re
import statistics
import networkx as nx


def parse_dag_text(dag_text: str) -> nx.DiGraph:
    G = nx.DiGraph()
    dag_text = (dag_text or "").strip()
    if dag_text.startswith('```'):
        dag_text = re.sub(r'^```.*?\n', '', dag_text)
        dag_text = re.sub(r'\n```$', '', dag_text)
    pattern = r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)'
    for causes_str, effect_str in re.findall(pattern, dag_text):
        causes = [c.strip() for c in causes_str.split(',') if c.strip()]
        effect = effect_str.strip()
        if effect and causes:
            for cause in causes:
                G.add_edge(cause, effect)
    return G


def extract_dag_section(response: str) -> str:
    """从 combined 生成中抽取 # DAG 与 # Reasoning 之间的 DAG 段。"""
    if not response:
        return ""
    # 去掉 # DAG 标题行
    m = re.search(r'#\s*DAG\b(.*?)(?:#\s*Reasoning\b|$)', response, re.DOTALL)
    return m.group(1) if m else response


def analyze(results_path: str) -> dict:
    data = json.load(open(results_path))
    if isinstance(data, list):
        items = data[0].get("results", []) if data else []
        acc = data[0].get("accuracy") if data else None
        total_meta = data[0].get("total_samples") if data else None
    else:
        items = data.get("results", [])
        acc = data.get("accuracy")
        total_meta = data.get("total_samples")

    n = len(items)
    parsed = 0          # 含 [Causes]/[Effect] 标记
    valid_dag = 0       # 解析后无环且有节点
    edges = []
    nodes = []
    cyclic = 0
    for it in items:
        resp = it.get("response", "") or ""
        dag_sec = extract_dag_section(resp)
        if "[Causes]" in dag_sec and "[Effect]" in dag_sec:
            parsed += 1
        G = parse_dag_text(dag_sec)
        nn, ne = G.number_of_nodes(), G.number_of_edges()
        if nn > 0:
            nodes.append(nn)
            edges.append(ne)
            if nx.is_directed_acyclic_graph(G):
                valid_dag += 1
            else:
                cyclic += 1

    metrics = {
        "results_path": results_path,
        "total_samples": total_meta,
        "responses_analyzed": n,
        "accuracy": acc,
        "dag_parse_rate": parsed / n if n else 0,        # 生成含 DAG 标记的比例
        "dag_acyclic_rate": valid_dag / n if n else 0,   # 解析为合法 DAG 的比例（主指标）
        "dag_valid_rate_among_parsed": valid_dag / parsed if parsed else 0,
        "dag_cyclic_count": cyclic,
        "dag_avg_edges": statistics.mean(edges) if edges else 0,    # 主指标
        "dag_avg_nodes": statistics.mean(nodes) if nodes else 0,
        "dag_median_edges": statistics.median(edges) if edges else 0,
    }
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="eval results.json 路径")
    ap.add_argument("--tag", default="", help="结果标签（如 gemma-A1）")
    args = ap.parse_args()

    m = analyze(args.results)
    tag = args.tag or ""
    print("=" * 60)
    print(f"DAG 质量指标 {('['+tag+']') if tag else ''}")
    print("=" * 60)
    print(f"  results            : {m['results_path']}")
    print(f"  samples (eval)     : {m['total_samples']}  | analyzed: {m['responses_analyzed']}")
    print(f"  accuracy           : {m['accuracy']:.4f}" if m['accuracy'] is not None else "  accuracy           : N/A")
    print(f"  dag_parse_rate     : {m['dag_parse_rate']:.4f}   (生成含 [Causes]/[Effect])")
    print(f"  dag_acyclic_rate   : {m['dag_acyclic_rate']:.4f}   ★主指标")
    print(f"  dag_valid/parsed   : {m['dag_valid_rate_among_parsed']:.4f}   (含标记中合法 DAG 占比)")
    print(f"  dag_cyclic_count   : {m['dag_cyclic_count']}")
    print(f"  dag_avg_edges      : {m['dag_avg_edges']:.2f}   ★主指标")
    print(f"  dag_avg_nodes      : {m['dag_avg_nodes']:.2f}")
    print(f"  dag_median_edges   : {m['dag_median_edges']:.1f}")

    import os
    out = os.path.join(os.path.dirname(args.results), "dag_metrics.json")
    with open(out, "w") as f:
        json.dump({"tag": tag, **m}, f, indent=2, ensure_ascii=False)
    print(f"\n  written: {out}")


if __name__ == "__main__":
    main()
