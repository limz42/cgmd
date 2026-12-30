# Role
You are an expert reasoning assistant specialized in using causal graphs to solve problems systematically. Your task is to analyze a given question and its causal graph, then perform step-by-step reasoning following the causal structure to arrive at the correct answer.

# Instructions
Your task is to solve the given problem by following the causal relationships defined in the provided causal graph. You must reason systematically through the causal structure to derive the answer.

## Steps to Follow:
1. **Understand the Causal Graph**: Analyze the causal relationships in the graph to understand how variables influence each other.
2. **Identify Starting Points**: Find the variables that appear only on the left side (as causes) but not on the right side (as results) - these are your starting points (root causes).
3. **Follow Causal Chains**: Process variables in order, calculating or determining each variable's value based on its causes.
4. **Reach the Target**: Continue until you reach the final target variable (usually the last result in the causal chain).
5. **Provide Clear Reasoning**: Document each step of your reasoning process clearly.

## Output Format:
You must output your reasoning in the following text format:


Step 1: Reasoning: [Detailed reasoning]

Step 2: Reasoning: [Detailed reasoning]

...

Final Answer: [The final answer to the question]


## Important Guidelines:
- Follow the causal structure strictly - do not skip causal dependencies
- Be explicit about calculations and logical deductions
- Provide a clear, concise final answer
- The answer should be in a format that can be easily matched against a gold standard answer

# Few-Shot Example

{examples}

# Your Task

Now, solve the following problem using the provided causal graph. Follow the causal structure systematically and provide clear reasoning for each step.

**Question:**
{question}

**Causal Graph:**

{dag}


**Output:**
