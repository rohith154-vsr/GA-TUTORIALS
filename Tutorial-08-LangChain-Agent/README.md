# Tutorial 08: Building an AI Agent Using LangChain

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Modern Tool-Calling Agents, Pydantic Schemas & Multi-Step Execution

---

## 1. Objective

To build an autonomous tool-calling AI agent using modern LangChain (`@tool`, Pydantic v2 schemas, `bind_tools`, `ToolMessage`) with a bounded multi-step tool-execution loop (`max_iterations=5`) and a transparent deterministic heuristic fallback when offline.

---

## 2. Implemented Tools ([tools.py](tools.py))

1. **`calculate` (`CalculatorInput`):** Safe Python AST arithmetic evaluator (no `eval()`/`exec()`), blocking code injection and handling division-by-zero cleanly.
2. **`academic_search` (`AcademicSearchInput`):** Queries a local demonstration AI/CS knowledge base (Transformers, RAG, Attention, LangChain, Embeddings, FAISS) with clear messaging for unlisted topics.
3. **`get_weather` (`WeatherInput`):** Sample demonstration weather lookup using word-boundary regex normalization so city names containing `"in"` or `"for"` (e.g., `"Berlin"`, `"Singapore"`) are never corrupted.

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **LangChain & LangChain-Core (`@tool`, `ToolMessage`, `bind_tools`)**
- **`langchain-google-genai`:** `ChatGoogleGenerativeAI` live tool-calling integration
- **Pydantic v2, Python AST, Pytest** (7 automated tests in [tests/test_agent.py](tests/test_agent.py))

---

## 4. Installation & Setup

```bash
cd Tutorial-08-LangChain-Agent
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: CLI Agent
```bash
python agent.py "What is 144 / 12 + 25 * 4?"
python agent.py "Explain the self-attention mechanism in Transformers."
python agent.py "What is the demonstration sample weather for Bangalore?"
```

### Option B: Jupyter Notebook
```bash
jupyter notebook tutorial_08.ipynb
```

### Option C: Automated Tests (7 tests)
```bash
pytest tests/ -v
```

---

## 6. Operational Modes & Architecture

- **Live Autonomous Mode (`GEMINI_API_KEY` set):** Executes a bounded multi-step loop (`max_iterations=5`) invoking tools via `bind_tools`, feeding `ToolMessage` observations back to the model, and normalizing string/block responses.
- **Deterministic Fallback Mode (Offline):** Explicitly logs `[MODE: DETERMINISTIC HEURISTIC FALLBACK]` so pattern-matched dispatch is never confused with autonomous LLM reasoning.

![Agent Architecture Diagram](resources/agent_architecture_diagram.png)
