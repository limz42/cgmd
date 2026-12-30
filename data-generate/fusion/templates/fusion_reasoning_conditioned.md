# Role
{role}

# Instruct
Your task is to produce the integrated graph-guided reasoning for the question. You are given the integrated causal graph (DAG) that has already been fused from multiple candidate graphs, together with multiple candidate reasoning traces. Write a single reasoning trace that follows the integrated causal graph step by step: use every cause-effect relation in the graph, remove incorrect or redundant content, supplement missing computational steps, and end with the final answer.

# Examples
{examples}

# Question
{question}

# Integrated Causal Graph
{fused_dag}

# Candidate Reasonings
{reasonings}

Please provide your integrated Reasoning. Follow the causal graph above; do not introduce causal relations that are absent from it.
