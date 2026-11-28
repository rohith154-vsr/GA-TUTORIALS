# Tutorial 08: Building an AI Agent Using LangChain

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Agentic Workflows, ReAct Framework & Tool Calling

---

## 1. Objective

To implement a genuine, autonomous AI agent using modern LangChain tool-calling paradigms. Students learn how to define schema-enforced tools using the `@tool` decorator, inspect the ReAct (Reasoning + Acting) execution loop, observe how foundation models route natural language inquiries to the appropriate operational tools, handle tool execution observations, and recover from errors.

---

## 2. Core Concepts Covered

1. **Static Chains vs. Autonomous Agents:** Why agents differ from fixed pipelines by dynamically evaluating runtime goals.
2. **The ReAct Cycle:**
   $$\text{Thought} \longrightarrow \text{Action (Tool Call)} \longrightarrow \text{Observation} \longrightarrow \text{Final Answer}$$
3. **LangChain Tool Creation:** Building tools with docstring functional specifications using `@tool` from `langchain_core.tools`.
4. **Three Operational Tools:**
   - **Calculator (`calculate`):** Safe Python Abstract Syntax Tree (AST) evaluation of mathematical expressions.
   - **Academic Search (`academic_search`):** Grounded literature search over Transformer architectures, RAG, and embeddings.
   - **Weather Intelligence (`get_weather`):** Meteorological intelligence for major cities worldwide.
5. **Execution Traces:** Step-by-step observation handling and transparent execution auditing.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **LangChain & LangChain-Core (v0.2+):** Tool decorators and agent schema bindings
- **Python AST:** Safe, injection-free mathematical expression parsing
- **Jupyter Notebook & Modular Python:** Interactive and CLI execution modes

---

## 4. Installation & Setup

```bash
cd Tutorial-08-LangChain-Agent
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Execute CLI Agent with Custom Query
```bash
python agent.py "What is 144 / 12 + 25 * 4?"
python agent.py "Explain the self-attention mechanism in Transformers."
python agent.py "What is the weather in Bangalore right now?"
```

### Option B: Interactive Demonstration Notebook
```bash
jupyter notebook tutorial_08.ipynb
```

---

## 6. Expected Output

- **Math Query Output:**
  ```
  💭 AGENT THOUGHT: The user query requires exact numerical calculation. I will select the 'calculate' tool.
  ⚡ ACTION: Calling tool 'calculate' with parameter: '144 / 12 + 25 * 4'
  👁️ OBSERVATION: Calculation Result: 144 / 12 + 25 * 4 = 112.0
  🎯 FINAL ANSWER: Calculation Result: 144 / 12 + 25 * 4 = 112.0
  ```
- **Academic Query Output:** Dispatches `academic_search` and outputs verified literature on Transformer self-attention.
- **Weather Query Output:** Dispatches `get_weather` and outputs temperature, condition, and advisory for Bangalore.
- **Architecture Diagram:** Saved to [`resources/agent_architecture_diagram.png`](file:///Tutorial-08-LangChain-Agent/resources/agent_architecture_diagram.png).

---

## 7. Important Academic Observations

- **Docstring As Schema:** Modern tool-calling models treat docstrings as functional contracts; ambiguous descriptions lead to tool hallucination or misrouting.
- **Bridging the Probabilistic-Deterministic Gap:** LLMs are inherently probabilistic text predictors; connecting them to deterministic tools (like Python AST math evaluators) yields 100% calculation accuracy.
