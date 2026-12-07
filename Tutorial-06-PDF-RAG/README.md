# Tutorial 06: Building a Production PDF-Based RAG System

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** PDF Ingestion, Sliding-Window Chunking, Dense FAISS Retrieval & Grounded Q&A

---

## 1. Objective

To engineer a complete, end-to-end PDF Retrieval-Augmented Generation (RAG) system upgraded from `legacy/GATUTRAG (1).ipynb`. Both [tutorial_06.ipynb](tutorial_06.ipynb) and the Streamlit application [app.py](app.py) share the unified pipeline in [rag_engine.py](rag_engine.py): **PyMuPDF** page extraction, text cleaning, sliding-window chunking with configurable overlap, **SentenceTransformer (`all-MiniLM-L6-v2`)** dense embeddings, **FAISS `IndexFlatIP`** cosine retrieval, verifiable `[Page X]` citations, and similarity-threshold out-of-domain rejection.

---

## 2. Architecture Pipeline

```
PDF Upload -> PyMuPDF Extraction -> Text Cleaning -> Sliding-Window Chunking
-> SentenceTransformer (all-MiniLM-L6-v2) -> FAISS IndexFlatIP (L2-Normalized)
-> Query Embedding -> Cosine Retrieval -> Context Construction
-> Gemini Synthesis (or Offline Extractive Fallback) -> Grounded Answer / OOD Rejection
```

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **PyMuPDF (`pymupdf`):** Multi-page PDF parsing with page provenance
- **`sentence-transformers` (`all-MiniLM-L6-v2`) & `faiss-cpu` (`IndexFlatIP`):** Dense vector retrieval
- **`google-genai` & `python-dotenv`:** Configurable Gemini models (`gemini-1.5-flash`, `gemini-2.0-flash`, `gemini-1.5-pro`)
- **Streamlit & Pytest:** Interactive UI ([app.py](app.py)) and 3 automated tests ([tests/test_pdf_rag.py](tests/test_pdf_rag.py))

---

## 4. Installation & Setup

```bash
cd Tutorial-06-PDF-RAG
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Interactive Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501`, upload any PDF (or load [sample_documents/sample_ai_overview.pdf](sample_documents/sample_ai_overview.pdf)), and adjust chunk size, overlap, `top_k`, and the OOD cosine threshold in the sidebar.

### Option B: Jupyter Notebook
```bash
jupyter notebook tutorial_06.ipynb
```

### Option C: Automated Tests (3 tests)
```bash
pytest tests/ -v
```

---

## 6. Key Improvements Over Legacy Baseline (`GATUTRAG (1).ipynb`)

| Feature | Legacy Baseline | Upgraded Tutorial 06 |
|:---|:---|:---|
| **PDF Extraction** | Colab `files.upload()` loop | Shared `pymupdf` extractor rejecting corrupt/empty PDFs |
| **Chunking** | Zero overlap (`1000` fixed) | Configurable sliding-window overlap (e.g., `350`/`80` demo, up to `1000`/`150` in UI) |
| **Vector Index** | `IndexFlatL2` in notebook only | Shared `FAISSDenseIndex` (`IndexFlatIP` + `normalize_L2`) across notebook, UI, and tests |
| **Model & Secrets** | Hardcoded invalid `gemini-3.8-flash` & `getpass` | Configurable model via `.env` + honest offline extractive fallback |
| **OOD Guardrail** | Prompt-only | Cosine threshold gating (`score < 0.32`) returning `"I could not find the answer in the uploaded document."` |
