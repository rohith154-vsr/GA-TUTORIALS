# Tutorial 10: Integrated Generative AI Application (Capstone Project)

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Capstone: LLM + RAG + FAISS Vector Database + Multi-Agent Orchestration

---

## 1. Project Overview & Architecture

This capstone unites document ingestion, dense FAISS vector retrieval, safe tool execution, LLM/extractive synthesis, and lexical fact-checking into an **Intelligent Knowledge Assistant** with both a **FastAPI REST backend** ([api/main.py](api/main.py)) and a **Streamlit UI** ([app.py](app.py)) sharing a common `rag/` and `agents/` engine:

```
Streamlit UI (app.py) ──[Embedded Engine OR HTTP -> FastAPI api/main.py]──┐
                                                                          ▼
CoordinatorAgent ──> RAGRetrievalAgent (PyMuPDF + MiniLM + FAISS IndexFlatIP)
                 ──> ToolExecutionAgent (Safe AST Math: *, ^, parentheses)
                 ──> Draft Synthesis (Gemini via google-genai OR Local Grounded)
                 ──> FactCheckAgent (Lexical Overlap + Tool & OOD Exemption)
```

![Capstone Architecture](resources/capstone_architecture.png)

---

## 2. Key Components

1. **PDF Ingestion & Shared Default Corpus ([rag/chunker.py](rag/chunker.py)):** Uses `pymupdf` to extract text with page provenance and raises explicit `ValueError` (HTTP `400` in API) on corrupt or empty PDFs rather than substituting dummy text.
2. **Dense FAISS Indexer ([rag/indexer.py](rag/indexer.py)):** `SentenceTransformer('all-MiniLM-L6-v2')` (384-d) + `faiss.IndexFlatIP` with `normalize_L2()`, dimension validation, and empty-index handling.
3. **Coordinator Agent ([agents/coordinator_agent.py](agents/coordinator_agent.py)):** Propagates `top_k` from API/UI requests to `RAGRetrievalAgent`, loads `.env`, and records `routing_mode` and `synthesis_mode` in the execution trace.
4. **Tool Execution Agent ([agents/tool_agent.py](agents/tool_agent.py)):** Safe AST evaluator supporting numeric `x`/`×`, exponents `^`, unary signs, and parenthesized expressions `(2 + 3) * (4 + 5)` without corrupting English text.
5. **Fact-Checking Agent ([agents/factcheck_agent.py](agents/factcheck_agent.py)):** Computes a fast lexical word-overlap grounding estimate (explicitly noted as a heuristic, not a formal NLI model) while properly validating verified `tool_output` sentences and out-of-domain negative rejections.
6. **Connected Interfaces ([app.py](app.py) & [api/main.py](api/main.py)):** Streamlit supports switching between the shared in-process engine and live HTTP calls to the FastAPI server (`/api/health`, `/api/documents/ingest`, `/api/query`).

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **`sentence-transformers` (`all-MiniLM-L6-v2`) & `faiss-cpu` (`IndexFlatIP`)**
- **FastAPI, Uvicorn, Streamlit, Requests, Pydantic v2**
- **PyMuPDF (`pymupdf`), `google-genai`, `python-dotenv`**
- **Pytest:** **10 automated integration tests** in [tests/test_integration.py](tests/test_integration.py)

---

## 4. Installation & Setup

```bash
cd Tutorial-10-Integrated-GenAI
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Launch Streamlit Frontend (Standalone or Connected to FastAPI)
```bash
streamlit run app.py
```
Open `http://localhost:8501`. Use the sidebar radio toggle to run either **Embedded Engine (In-Process)** or **FastAPI REST Service**.

### Option B: Launch FastAPI REST Server
```bash
uvicorn api.main:app --reload --port 8000
```
Explore Swagger docs at `http://localhost:8000/docs` (`GET /api/health`, `POST /api/documents/ingest`, `POST /api/query`).

### Option C: Run Automated Integration Tests (10 tests)
```bash
pytest tests/test_integration.py -v
```
