"""J-light v2 路径质量过滤：对 v1 的拒绝链做硬过滤 + 评分 + 每题选最优 1 条。

离线后处理（无需重新 vLLM 采样）。对症 v1 mistral 崩盘：
  - 自环边、算术螺旋（巨大整数/重复子式）、节点退化、缺步骤结构 → 硬 drop
  - 每题从通过的正确链中选质量分最高 1 条
"""
import json, re, argparse, os, collections
from pathlib import Path

def norm(s): return re.sub(r'\s+','',(s or '').lower())
def parse_edges(t):
    t=(t or '').strip()
    if t.startswith('```'): t=re.sub(r'^```.*?\n','',t); t=re.sub(r'\n```$','',t)
    return [(c.strip(),e.strip()) for c,e in re.findall(r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)', t) for cc in [c.strip() for c in c.split(',') if c.strip()] for e in [e.strip()] if cc and e]
def has_repeated_subexpr(text, min_len=15, times=3):
    """检测是否有 ≥min_len 字符的子串重复 ≥times 次（算术螺旋特征）。"""
    n=len(text)
    for i in range(n-min_len+1):
        sub=text[i:i+min_len]
        if text.count(sub)>=times: return True
    return False

def hard_filter(chain):
    """返回 (pass, kill_reason)。"""
    dag=chain.get("fused_dag","") or ""
    reas=chain.get("fused_dag_reasoning","") or ""
    edges=parse_edges(dag)
    if not edges: return False, "no_edges"
    # 自环边
    if any(norm(c)==norm(e) for c,e in edges): return False, "self_loop"
    # 节点多样性
    nodes=set()
    for c,e in edges: nodes.add(norm(c)); nodes.add(norm(e))
    if len(nodes)<3: return False, "low_nodes"
    # 算术螺旋：巨大整数（8 位+）
    if re.search(r'\d{8,}', reas): return False, "huge_number"
    # 算术螺旋：重复子式（只抓长方程级重复 min_len=40，避免误杀短 LaTeX 模式）
    if has_repeated_subexpr(reas, 40, 3): return False, "repeated_subexpr"
    # 步骤结构
    if len(re.findall(r'[Ss]tep\s*\d+', reas))<2: return False, "no_steps"
    return True, "ok"

def quality_score(chain):
    """偏好：短 reasoning、无冗余边、DAG 节点在 reasoning 中被提及。"""
    dag=chain.get("fused_dag","") or ""
    reas=chain.get("fused_dag_reasoning","") or ""
    edges=parse_edges(dag)
    nodes=[norm(x) for c,e in edges for x in (c,e)]
    uniq_nodes=set(nodes)
    edge_red = 1 - len(uniq_nodes)/max(1,len(nodes)) if nodes else 1   # 冗余比例
    reas_low=reas.lower()
    cov = sum(1 for nd in uniq_nodes if nd and nd[:12] in reas_low)/max(1,len(uniq_nodes))
    return -len(reas)/100 - 10*edge_red + 5*cov

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_per_q", type=int, default=1)
    args=ap.parse_args()
    chains=json.load(open(args.input))
    # 硬过滤
    passed=[]; killed=collections.Counter()
    for ch in chains:
        ok,reason=hard_filter(ch)
        if ok: passed.append(ch)
        else: killed[reason]+=1
    # 每题选最优
    byq=collections.defaultdict(list)
    for ch in passed: byq[ch["question"]].append(ch)
    best=[]
    for q,cs in byq.items():
        cs.sort(key=quality_score, reverse=True)
        best.extend(cs[:args.max_per_q])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    json.dump(best, open(args.output,"w"), ensure_ascii=False, indent=2)
    tag=Path(args.input).stem
    print("="*60)
    print(f"v2 过滤 [{tag}]: {args.input}")
    print(f"  输入链: {len(chains)}")
    print(f"  硬过滤通过: {len(passed)} ({100*len(passed)/len(chains):.1f}%)")
    print(f"  硬过滤砍除: {len(chains)-len(passed)} ({100*(len(chains)-len(passed))/len(chains):.1f}%)")
    print(f"  砍除原因: {dict(killed)}")
    print(f"  每题最优(max_per_q={args.max_per_q}): {len(best)} 链，覆盖 {len(byq)} 题")
    print(f"  输出: {args.output}")
    print("="*60)

if __name__=="__main__":
    main()
