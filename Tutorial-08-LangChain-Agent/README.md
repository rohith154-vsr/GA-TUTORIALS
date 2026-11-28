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
4. **Three Specialized Operational Tools:**
   - **Calculator (`calculate`):** Safe Python Abstract Syntax Tree (AST) evaluation of mathematical expressions.
   - **Sample Academic Lookup (`academic_search`):** Educational conceptual lookup over a local demonstration knowledge base (Transformers, RAG, Attention, FAISS, Embeddings) with transparent notification for concepts not present in the demo repository.
   - **Sample Weather Data Tool (`get_weather`):** Demonstration weather data lookup for supported cities, clearly identifying all returned metrics as static sample values rather than live meteorological observations.
5. **Execution Traces:** Step-by-step observation handling and transparent execution auditing.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **LangChain & LangChain-Core (v0.2+):** Tool decorators (`@tool`), message types (`HumanMessage`, `SystemMessage`, `ToolMessage`), and agent schema bindings (`bind_tools`)
- **LangChain Google GenAI (`langchain-google-genai`):** Modern `ChatGoogleGenerativeAI` model integration with tool calling
- **Pydantic (v2):** Strict schema definition and validation for all tool arguments
- **Python AST:** Safe, injection-free mathematical expression evaluation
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

## 6. Execution Modes & Expected Output

The agent supports two operational modes:
1. **Live Autonomous LLM Tool-Calling Mode (when `GEMINI_API_KEY` is configured):**
   - Dispatches query to `ChatGoogleGenerativeAI(model="gemini-1.5-flash")`.
   - The foundation model evaluates Pydantic schemas and emits structured tool calls.
   - The tool executes, and its output is wrapped into a `ToolMessage` and returned to the LLM.
   - The LLM synthesizes a final response grounded in the tool's findings.

2. **Deterministic Heuristic Fallback Mode (when offline or no API key):**
   - Explicitly identified in console logs:
     ```
     [MODE: DETERMINISTIC HEURISTIC FALLBACK]
     NOTE: GEMINI_API_KEY not configured. Running deterministic dispatcher.
     (This mode is a verified offline fallback, NOT autonomous LLM reasoning.)
     ```
   - Matches intent via validated rule patterns and executes the tool via `tool.invoke()`.

### Example Execution Trace:
```
===========================================================================
USER GOAL: "What is 144 / 12 + 25 * 4?"
===========================================================================
⚙️  [FALLBACK DISPATCH]: Invoking tool 'calculate' with {'expression': '144 / 12 + 25 * 4'}
📊 [TOOL OBSERVATION]: Calculation Result: 144 / 12 + 25 * 4 = 112.0

💬 [FINAL OUTPUT]:
According to the calculate tool observation:
Calculation Result: 144 / 12 + 25 * 4 = 112.0
```

- **Architecture Diagram:** Saved to [`resources/agent_architecture_diagram.png`](file:///Tutorial-08-LangChain-Agent/resources/agent_architecture_diagram.png).

---

## 7. Important Academic Observations

- **Pydantic Tool Schemas:** In modern tool-calling agents, tool docstrings and Pydantic field schemas form the functional specification passed to the foundation model for intent classification and argument extraction.
- **Transparent Operational Modes:** Distinguishes genuine foundation-model tool selection from pattern-matched offline fallbacks, maintaining academic integrity.
- **Deterministic Reliability:** Connecting LLMs to deterministic execution tools (such as safe AST evaluators) eliminates symbolic hallucinations and guarantees exact mathematical precision.
