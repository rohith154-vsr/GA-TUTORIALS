# GA-TUTORIALS: Comprehensive Project Index

**Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Department:** Computer Science and Engineering  
**Repository:** [rohith154-vsr/GA-TUTORIALS](https://github.com/rohith154-vsr/GA-TUTORIALS)

---

## Academic Executive Summary

This repository comprises the complete academic portfolio of 10 mandatory laboratory and engineering tutorials for the **Generative and Agentic AI (GA & AA)** curriculum. Each module is engineered from fundamental mathematical foundations up to production-grade agentic architectures, emphasizing reproducible experiments, clean code organization, and rigorous empirical validation.

---

## Master Tutorial Index

| # | Tutorial Title | Module Directory | Implementation Types | Primary Technologies | Execution Mode | Verification Status |
|:---:|:---|:---|:---|:---|:---|:---:|
| **01** | Open-Source LLMs, Transformers & Attention Visualization | [`Tutorial-01-Open-Source-LLMs/`](file:///Tutorial-01-Open-Source-LLMs/) | Jupyter Notebook | PyTorch, Transformers, Matplotlib, Seaborn | CPU / GPU Local | **Completed** |
| **02** | Tokenization, Embeddings & Similarity Search | [`Tutorial-02-Tokenization-Embeddings/`](file:///Tutorial-02-Tokenization-Embeddings/) | Jupyter Notebook | Hugging Face Tokenizers, Sentence-Transformers, NumPy, Scikit-learn | CPU Local | **Completed** |
| **03** | Prompt Engineering & Evaluation Framework | [`Tutorial-03-Prompt-Engineering/`](file:///Tutorial-03-Prompt-Engineering/) | Jupyter Notebook | Google Gemini API, Local Fallback LLM, Pandas, Seaborn | Local / API | **Completed** |
| **04** | Building an Interactive LLM Chatbot | [`Tutorial-04-LLM-Chatbot/`](file:///Tutorial-04-LLM-Chatbot/) | Notebook + Streamlit App | Streamlit, Gemini SDK, Python-dotenv | Local Web App | **Completed** |
| **05** | Semantic Search & Vector Databases (FAISS & ChromaDB) | [`Tutorial-05-Semantic-Search-FAISS/`](file:///Tutorial-05-Semantic-Search-FAISS/) | Jupyter Notebook | FAISS-CPU, ChromaDB, Sentence-Transformers, AgriRAG KB | CPU Local | **Completed** |
| **06** | Production PDF-Based RAG System | [`Tutorial-06-PDF-RAG/`](file:///Tutorial-06-PDF-RAG/) | Notebook + Streamlit App | PyMuPDF (fitz), Sentence-Transformers, FAISS, Gemini API | Local Web App | **Completed** |
| **07** | RAG Evaluation & Hallucination Analysis | [`Tutorial-07-RAG-Evaluation/`](file:///Tutorial-07-RAG-Evaluation/) | Notebook + Python Script | Custom Eval Engine, Precision@K, MRR, Faithfulness, Matplotlib | CPU Local | **Completed** |
| **08** | Autonomous AI Agent Using LangChain | [`Tutorial-08-LangChain-Agent/`](file:///Tutorial-08-LangChain-Agent/) | Notebook + Python Modules | Modern LangChain Tool Calling, Custom Tools, Gemini / Local | Local / API | **Completed** |
| **09** | Multi-Agent Workflow & API Orchestration | [`Tutorial-09-Multi-Agent-API/`](file:///Tutorial-09-Multi-Agent-API/) | FastAPI Backend + Tests | 6 Specialized Agents, Central Coordinator, SQLite/AsyncPG | REST API Service | **Completed** |
| **10** | Integrated GenAI Application: LLM + RAG + Agents | [`Tutorial-10-Integrated-GenAI/`](file:///Tutorial-10-Integrated-GenAI/) | Streamlit + FastAPI Engine | Full Capstone: Multi-Agent Ingestion, RAG, Fact-Checking | Integrated System | **Completed** |

---

## Detailed Module Catalog

### Tutorial 01: Open-Source LLMs & Attention Visualization
- **Path:** [`Tutorial-01-Open-Source-LLMs/`](file:///Tutorial-01-Open-Source-LLMs/)
- **Core Files:** `tutorial_01.ipynb`, `requirements.txt`, `README.md`, `resources/`
- **Focus:** Mathematical formulation of Scaled Dot-Product Attention:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- Multi-head projections, encoder vs. decoder topologies, and heatmap visualization of attention weights across heads and layers.

### Tutorial 02: Tokenization, Embeddings & Similarity Search
- **Path:** [`Tutorial-02-Tokenization-Embeddings/`](file:///Tutorial-02-Tokenization-Embeddings/)
- **Core Files:** `tutorial_02.ipynb`, `requirements.txt`, `README.md`, `resources/`
- **Focus:** BPE, WordPiece, and SentencePiece tokenization mechanics. Word2Vec vs. contextual Transformer embeddings. Cosine similarity vs. Euclidean ($L_2$) distance. Dense semantic search ranking.

### Tutorial 03: Prompt Engineering & Prompt Evaluation
- **Path:** [`Tutorial-03-Prompt-Engineering/`](file:///Tutorial-03-Prompt-Engineering/)
- **Core Files:** `tutorial_03.ipynb`, `requirements.txt`, `README.md`, `resources/`
- **Focus:** Zero-shot, few-shot, role-based, instruction, structured JSON schemas, and chain-of-thought prompting. Quantitative evaluation matrix across QA, Summarization, Extraction, and Classification.

### Tutorial 04: Building an Interactive LLM Chatbot
- **Path:** [`Tutorial-04-LLM-Chatbot/`](file:///Tutorial-04-LLM-Chatbot/)
- **Core Files:** `app.py`, `chatbot.ipynb`, `requirements.txt`, `README.md`, `.env.example`, `resources/`
- **Focus:** State management, sliding window context truncation, multi-turn conversation memory, graceful error handling, and reactive Streamlit web interface.

### Tutorial 05: Semantic Search and Vector Databases (FAISS & ChromaDB)
- **Path:** [`Tutorial-05-Semantic-Search-FAISS/`](file:///Tutorial-05-Semantic-Search-FAISS/)
- **Core Files:** `tutorial_05.ipynb`, `requirements.txt`, `README.md`, `resources/`
- **Focus:** Enterprise vector indexing with FAISS (FlatL2, FlatIP, IVFFlat) and ChromaDB persistent storage. Real-world benchmark comparing traditional BM25/TF-IDF lexical search against dense semantic vector retrieval on the AgriRAG agricultural knowledge base.

### Tutorial 06: Building a PDF-Based RAG System
- **Path:** [`Tutorial-06-PDF-RAG/`](file:///Tutorial-06-PDF-RAG/)
- **Core Files:** `tutorial_06.ipynb`, `app.py`, `requirements.txt`, `sample_documents/`, `README.md`, `.env.example`
- **Focus:** Ingestion of multi-page PDFs using PyMuPDF (`fitz`), recursive chunking with controlled sliding-window overlap, FAISS vector indexing, grounded prompt injection, source page metadata attribution, and out-of-domain rejection.

### Tutorial 07: RAG Evaluation and Hallucination Analysis
- **Path:** [`Tutorial-07-RAG-Evaluation/`](file:///Tutorial-07-RAG-Evaluation/)
- **Core Files:** `tutorial_07.ipynb`, `evaluation.py`, `sample_dataset/rag_eval_dataset.json`, `requirements.txt`, `README.md`, `resources/`
- **Focus:** Quantitative RAG audit pipeline computing Precision@K, Recall@K, Mean Reciprocal Rank (MRR), Faithfulness %, Semantic Hallucination Index %, and empirical chunk-size comparison (250 vs 500 vs 1000 tokens).

### Tutorial 08: Building an AI Agent Using LangChain
- **Path:** [`Tutorial-08-LangChain-Agent/`](file:///Tutorial-08-LangChain-Agent/)
- **Core Files:** `tutorial_08.ipynb`, `agent.py`, `tools.py`, `requirements.txt`, `README.md`, `.env.example`, `resources/`
- **Focus:** Modern LangChain tool-calling agents (`create_tool_calling_agent`, `AgentExecutor`). Multi-tool dispatch with Calculator, Academic Knowledge Search, and Weather Intelligence tools with step-by-step reasoning traces.

### Tutorial 09: Multi-Agent Workflow and API Integration
- **Path:** [`Tutorial-09-Multi-Agent-API/`](file:///Tutorial-09-Multi-Agent-API/)
- **Core Files:** `main.py`, `agents/`, `api/`, `models/`, `schemas/`, `services/`, `tests/`, `requirements.txt`, `README.md`, `.env.example`, `resources/`
- **Focus:** Production multi-agent travel intelligence system (TripMind AI). Decentralized multi-agent architecture featuring Destination Research, Weather Intelligence, Local Discovery, Budget Management, and Itinerary Planning orchestrated by a Central Coordinator over FastAPI REST endpoints.

### Tutorial 10: Integrated Generative AI Application (Capstone)
- **Path:** [`Tutorial-10-Integrated-GenAI/`](file:///Tutorial-10-Integrated-GenAI/)
- **Core Files:** `app.py`, `api/main.py`, `agents/`, `rag/`, `tests/`, `requirements.txt`, `README.md`, `.env.example`, `resources/`
- **Focus:** End-to-end intelligent knowledge assistant combining document upload, semantic chunking, FAISS vector search, multi-agent dispatch (Coordinator, Retrieval, Fact-Checker, Calculator), verifiable source citations, and Streamlit + FastAPI interfaces.
