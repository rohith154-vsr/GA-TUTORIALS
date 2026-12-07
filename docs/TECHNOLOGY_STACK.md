# GA-TUTORIALS: Technology Stack & Architectural Specifications

This document summarizes the frameworks, models, and algorithms used across the 10 tutorials.

---

## 1. Layered Architecture

```
+-----------------------------------------------------------------------------------------+
|                                    APPLICATION LAYER                                    |
|   Streamlit UIs (Tut 04, 06, 10)   FastAPI REST + SSE (Tut 09, 10)   Jupyter Notebooks  |
+-----------------------------------------------------------------------------------------+
|                               AGENT & ORCHESTRATION LAYER                               |
|   LangChain @tool / bind_tools (Tut 08)   TripMind 6 Agents (Tut 09)   Capstone (Tut 10)|
+-----------------------------------------------------------------------------------------+
|                               RETRIEVAL & VECTOR DATABASE                               |
|   FAISS (IndexFlatIP / IndexFlatL2)       ChromaDB (Metadata-Filtered Collection)       |
+-----------------------------------------------------------------------------------------+
|                                EMBEDDING & TOKENIZATION                                 |
|   WordPiece (distilbert) & BPE (distilgpt2)    SentenceTransformers (all-MiniLM-L6-v2)  |
+-----------------------------------------------------------------------------------------+
|                                    FOUNDATION MODELS                                    |
|   Google Gemini via google-genai (Live API)    Local CPU HF Models (distilgpt2, MiniLM) |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Component Specifications

- **Transformers & Attention (Tut 01–03):** PyTorch + Hugging Face `transformers` (`distilgpt2` with `attn_implementation="eager"` for causal attention extraction and Greedy/Beam/Temperature/Top-$K$/Top-$P$ decoding; `distilbert-base-uncased` for WordPiece `##` subwords and `[CLS]`/`[SEP]`/`[PAD]` tensors).
- **Dense Embeddings & Vector Stores (Tut 02, 05, 06, 07, 10):** `sentence-transformers` (`all-MiniLM-L6-v2`, 384-d) normalized with `faiss.normalize_L2()` into `faiss.IndexFlatIP` (cosine similarity) and `faiss.IndexFlatL2` (Euclidean distance), plus `chromadb` metadata-filtered collections and `scikit-learn` `TfidfVectorizer` lexical baselines.
- **Document Processing (Tut 06, 07, 10):** `pymupdf` page-by-page extraction with whitespace normalization and sliding-window character chunking with configurable overlap.
- **Agentic Frameworks (Tut 08–10):**
  - **Tutorial 08:** `langchain` / `langchain_core` `@tool` schemas, Pydantic v2 validation, `bind_tools`, `ToolMessage` bounded multi-step loop, and safe Python AST evaluation.
  - **Tutorial 09 (TripMind AI):** Async FastAPI + SQLAlchemy (`aiosqlite` / `asyncpg`) orchestrating 6 specialized agents (`destination`, `weather`, `local_discovery`, `budget`, `itinerary`, `coordinator`) with Open-Meteo / OSM Nominatim+Overpass integrations and offline curated fallback generators.
  - **Tutorial 10 (Capstone):** Shared `rag/` and `agents/` engine serving both FastAPI REST endpoints and Streamlit UI (`Embedded` or `FastAPI REST Service` mode).
- **Evaluation Metrics (Tut 03, 05, 07):**
  - Prompting (Tut 03): Accuracy %, Format/JSON Validity %, Consistency %, Latency (ms).
  - Retrieval (Tut 05, 07): Precision@K, Recall@K, Mean Reciprocal Rank (MRR) over in-domain queries, plus separate OOD Rejection Accuracy via cosine thresholding.
  - Grounding Estimate (Tut 07, 10): Sentence-level embedding similarity ($\tau = 0.65$ in Tut 07) and lexical word-overlap heuristic (Tut 10), explicitly documented as heuristics rather than formal NLI entailment models.
