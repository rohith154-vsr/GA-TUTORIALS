# Tutorial 10: Integrated Generative AI Application (Capstone Project)

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Grand Capstone: LLM + RAG + Vector Database + Multi-Agent Orchestration

---

## 1. Project Overview & Architectural Vision

This capstone project serves as the culmination of the entire **Generative and Agentic AI** curriculum. It unites every core technology studied across Tutorials 01 through 09 into an enterprise-grade **Intelligent Knowledge Assistant**:

```
                         ┌────────────────────────────────────────┐
                         │   Client Layer (Streamlit / FastAPI)   │
                         └───────────────────┬────────────────────┘
                                             │
                                             ▼
                         ┌────────────────────────────────────────┐
                         │       Master Coordinator Agent         │
                         │    (Intent Analysis & Task Routing)    │
                         └───────────────────┬────────────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       │                                           │
                       ▼                                           ▼
         ┌───────────────────────────┐               ┌───────────────────────────┐
         │    RAG Retrieval Agent    │               │   Tool Execution Agent    │
         │  (PyMuPDF + FAISS Vector) │               │   (Safe Math Calculator)  │
         └─────────────┬─────────────┘               └─────────────┬─────────────┘
                       │                                           │
                       └─────────────────────┬─────────────────────┘
                                             │
                                             ▼
                         ┌────────────────────────────────────────┐
                         │          LLM Synthesis Engine          │
                         │   (Gemini 1.5 Flash / Grounded Mode)   │
                         └───────────────────┬────────────────────┘
                                             │
                                             ▼
                         ┌────────────────────────────────────────┐
                         │      Fact-Checking & Audit Agent       │
                         │ (Claim Decomposition & Grounded Score) │
                         └───────────────────┬────────────────────┘
                                             │
                                             ▼
                         ┌────────────────────────────────────────┐
                         │  Verified Output + Provable Citations  │
                         └────────────────────────────────────────┘
```

---

## 2. Integrated Feature Highlights

1. **PDF Document Ingestion & Chunking:** PyMuPDF (`fitz`) document parsing with 120-character sliding-window overlap to eliminate boundary proposition loss.
2. **Dense FAISS Vector Indexing:** Normalized semantic coordinate generation enabling sub-millisecond nearest neighbor retrieval.
3. **Specialized Multi-Agent Dispatch:**
   - **Coordinator Agent (`coordinator_agent.py`):** Dynamically analyzes user inquiries using LLM-assisted JSON task routing when `GEMINI_API_KEY` is present, or transparent deterministic pattern routing when offline. Directs arithmetic sub-tasks to the Tool agent and document questions to the RAG agent.
   - **RAG Retrieval Agent (`rag_agent.py`):** Queries the FAISS `IndexFlatIP` vector index, extracts top candidate chunks, and constructs grounded context with page numbers.
   - **Tool Execution Agent (`tool_agent.py`):** Safely computes mathematical and arithmetic formulas deterministically using Python AST parsing.
   - **Fact-Checking & Audit Agent (`factcheck_agent.py`):** Evaluates draft responses sentence-by-sentence using a **Lexical Grounding Estimate** heuristic. Clearly tracks supported and unsupported claim counts (note: lexical overlap is a fast token-matching heuristic, not a formal semantic NLI entailment model).
4. **Transparent Synthesis Tracking:**
   - Clearly distinguishes between **Gemini Foundation Model Synthesis** and **Local Deterministic Extractive Synthesis**.
   - If an API failure occurs, the coordinator explicitly records the error in the execution trace and falls back to local synthesis rather than silently suppressing errors.
4. **Dual Client Interfaces:**
   - **Interactive Web App (`app.py`):** Built with Streamlit, displaying live agent execution traces, answer synthesis, and source chunk expanders.
   - **REST API Server (`api/main.py`):** Built with FastAPI, exposing `/api/documents/ingest`, `/api/query`, and `/api/health`.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **Sentence-Transformers:** `all-MiniLM-L6-v2` dense embedding generation (384-dimensional coordinates)
- **FAISS-CPU & NumPy:** `faiss.IndexFlatIP` with L2 vector normalization for exact cosine similarity nearest-neighbor retrieval
- **FastAPI & Uvicorn:** Production asynchronous REST API service
- **Streamlit:** Interactive web dashboard with real-time multi-agent execution traces
- **PyMuPDF (`fitz`):** Multi-page PDF text extraction with page-level metadata
- **Google Generative AI SDK:** Gemini 1.5 Flash foundation model integration
- **Pydantic v2 & Pytest:** Data validation and automated integration tests

---

## 4. Installation & Setup

```bash
cd Tutorial-10-Integrated-GenAI
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Launch Interactive Streamlit Frontend
```bash
streamlit run app.py
```
Open `http://localhost:8501` to upload PDFs, ask complex multi-domain questions, and observe live agent execution traces.

### Option B: Launch FastAPI REST Server
```bash
uvicorn api.main:app --reload --port 8000
```
Open `http://localhost:8000/docs` to test endpoints via the interactive Swagger UI.

### Option C: Run Automated Integration Tests
```bash
pytest tests/test_integration.py -v
```
All 6 integration tests across chunking, vector indexing, individual agents, coordinator routing, and API endpoints run and pass synchronously.

---

## 6. Sample Multi-Agent Execution Trace

**User Query:**  
> *"What is the purpose of sliding-window chunk overlap, and what is 25 * 14?"*

**Execution Trace:**
```
[COORDINATOR]: Analyzing user intent and routing task graph
[RAG_AGENT]  : Querying FAISS vector index for top relevant document chunks
[TOOL_AGENT] : Dispatching ToolExecutionAgent for exact arithmetic calculation (25 * 14 = 350)
[LLM_SYNTHESIS]: Synthesizing draft response from retrieved context
[FACTCHECK_AGENT]: Verifying claim groundedness and computing faithfulness score (94.2%)
```

**Final Answer:**  
> According to **[Page 2]**, document chunking using a sliding-window overlap mechanism (e.g. 150 characters) ensures boundary continuity and prevents proposition fragmentation during vector search. Additionally, Calculated Result: 25 * 14 = 350.

---

## 7. Important Academic Observations

- **Orchestration Over Monoliths:** By isolating document retrieval, arithmetic execution, and factual verification into distinct specialized agents, the system achieves deterministic accuracy on calculation while maintaining flexible natural language synthesis.
- **Automated Verification:** The Fact-Checking Agent acts as an automated safety barrier, calculating a real-time Lexical Grounding Estimate to flag unverified parametric claims before reaching the end user.
