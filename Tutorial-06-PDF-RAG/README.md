# Tutorial 06: Building a Production PDF-Based RAG System

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Unstructured Document Ingestion, Sliding Overlap & Grounded Synthesis

---

## 1. Objective

To engineer a robust, end-to-end PDF-based Retrieval-Augmented Generation (RAG) system. Upgraded and improved from the baseline `GATUTRAG (1).ipynb`, this project implements multi-page PDF text extraction with PyMuPDF (`fitz`), sliding-window chunk overlap (1000 characters with 150 overlap), FAISS vector search, configurable Google Gemini LLM integration, verifiable page citation attribution (`[Page X]`), and strict out-of-domain negative rejection to prevent hallucinations.

---

## 2. Core Concepts Covered

1. **PDF Text Extraction:** High-speed document extraction and page provenance retention with PyMuPDF.
2. **Chunk Overlap Architecture:** Eliminating proposition fragmentation at boundary splits via a 150-character sliding overlap.
3. **FAISS Dense Retrieval:** Vector similarity search ranking top-$K$ candidate chunks.
4. **Configurable Foundation Models:** Removing invalid references (such as `gemini-3.8-flash`) and establishing configurable models (`gemini-1.5-flash`, `gemini-2.0-flash`).
5. **Strict Grounding & Hallucination Suppression:** Enforcing negative rejection directives (*"I could not find the answer in the uploaded document."*) when user inquiries fall outside document boundaries (e.g. *"How is a car built?"*).
6. **Provenance Attribution:** Every answer cites source page numbers and chunk identifiers.
7. **Interactive Streamlit Web Application:** Allowing arbitrary PDF upload and questioning.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **PyMuPDF (`fitz`):** Multi-page PDF parsing
- **FAISS-CPU & Sentence-Transformers:** Dense vector embeddings and retrieval
- **Google Generative AI SDK:** Gemini 1.5 Flash foundation model
- **Streamlit:** Interactive web interface (`app.py`)
- **Jupyter Notebook:** Step-by-step pipeline demonstration (`tutorial_06.ipynb`)

---

## 4. Installation & Setup

```bash
cd Tutorial-06-PDF-RAG
pip install -r requirements.txt
cp .env.example .env
```

Set your `GEMINI_API_KEY` in `.env` (optional; local mode functions without it).

---

## 5. How to Run

### Option A: Launch Interactive Streamlit App
```bash
streamlit run app.py
```
Open `http://localhost:8501`, upload any PDF (or check the box to use the included `sample_documents/sample_ai_overview.pdf`), and query the document.

### Option B: Run Demonstration Notebook
```bash
jupyter notebook tutorial_06.ipynb
```

---

## 6. Expected Output

- **In-Domain Answers:** Queries on chunk overlap and FAISS indexing return answers citing `[Page 2]` and `[Page 3]` with $>0.97$ similarity.
- **Out-of-Domain Rejection:** Querying *"How is a car built?"* outputs strictly:  
  `"I could not find the answer in the uploaded document."`
- **Provable Grounding:** Every retrieved context chunk displays its page number, chunk ID, and similarity score.

---

## 7. Key Improvements Over Baseline `GATUTRAG (1).ipynb`

| Metric / Feature | Original Baseline (`GATUTRAG (1).ipynb`) | Upgraded Tutorial 06 Implementation |
|:---|:---|:---|
| **Chunking Overlap** | Zero overlap (boundary sentences fragmented) | 150-character sliding-window overlap |
| **Model Configuration** | Hardcoded invalid `gemini-3.8-flash` | Configurable `gemini-1.5-flash` / `gemini-2.0-flash` |
| **Credentials** | Plaintext `getpass` input | Secure environment variable configuration |
| **Provenance Tracking** | Basic page loop | Full character start/end tracking and citation badges |
| **User Interface** | Notebook cells only | Full Streamlit Web Application (`app.py`) |
