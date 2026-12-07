# Generative and Agentic AI (GA & AA) — Master Tutorial Repository

[![Curriculum](https://img.shields.io/badge/Course-Generative%20%26%20Agentic%20AI-blue.svg)](https://github.com/rohith154-vsr/GA-TUTORIALS)
[![Specialization](<https://img.shields.io/badge/Degree-B.Tech%20CSE%20(AI%20%26%20ML)-indigo.svg>)](https://github.com/rohith154-vsr/GA-TUTORIALS)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Welcome to the academic and engineering portfolio for **Generative and Agentic AI (GA & AA)**. This repository houses all **10 laboratory and engineering tutorials**, spanning foundational Transformer attention and subword tokenization through vector databases, production PDF RAG, empirical RAG evaluation, LangChain tool-calling agents, async multi-agent orchestration (TripMind AI), and an integrated capstone application.

Every notebook executes cleanly end-to-end on CPU, all empirical metrics and visualizations are computed from real code execution, and automated test suites verify core pipelines across Tutorials 06–10 (**79 passing pytest tests**).

---

## Master Tutorial Index

|   #    | Tutorial Title                                                                                      | Implementation Artifacts                              | Core Technologies                          | Tests |
| :----: | :-------------------------------------------------------------------------------------------------- | :---------------------------------------------------- | :----------------------------------------- | :---: |
| **01** | [Open-Source LLMs, Transformers & Attention Visualization](Tutorial-01-Open-Source-LLMs/)           | `tutorial_01.ipynb`, Real Attention Heatmaps          | PyTorch, `distilgpt2`, NumPy, Seaborn      |   —   |
| **02** | [Tokenization, Embeddings & Similarity Search](Tutorial-02-Tokenization-Embeddings/)                | `tutorial_02.ipynb`, Similarity Matrix                | BPE, WordPiece, `all-MiniLM-L6-v2`, TF-IDF |   —   |
| **03** | [Prompt Engineering & Quantitative Evaluation](Tutorial-03-Prompt-Engineering/)                     | `tutorial_03.ipynb`, Measured Benchmark               | `distilgpt2`, `google-genai`, Pandas       |   —   |
| **04** | [Interactive LLM Chatbot with Context Management](Tutorial-04-LLM-Chatbot/)                         | `app.py` (Streamlit), `chatbot.ipynb`                 | Streamlit, `google-genai`, Sliding Window  |   —   |
| **05** | [Semantic Search & Vector Databases (FAISS & ChromaDB)](Tutorial-05-Semantic-Search-FAISS/)         | `tutorial_05.ipynb`, AgriRAG Benchmark                | `faiss-cpu`, `chromadb`, MiniLM, TF-IDF    |   —   |
| **06** | [Production PDF-Based RAG System](Tutorial-06-PDF-RAG/)                                             | `rag_engine.py`, `app.py`, `tutorial_06.ipynb`, Tests | PyMuPDF, `faiss-cpu`, MiniLM, `google-genai` |  3   |
| **07** | [RAG Evaluation & Hallucination Analysis](Tutorial-07-RAG-Evaluation/)                              | `evaluation.py`, `tutorial_07.ipynb`, Tests           | Precision@K, MRR, Grounding Est., FAISS    |   4   |
| **08** | [Autonomous AI Agent Using LangChain](Tutorial-08-LangChain-Agent/)                                 | `agent.py`, `tools.py`, `tutorial_08.ipynb`, Tests    | LangChain `@tool`, AST Math, Gemini/Fallback |  7   |
| **09** | [Multi-Agent Workflow & API Integration (TripMind AI)](Tutorial-09-Multi-Agent-API/)                | FastAPI Service, 6 Agents, Pytest Suite               | FastAPI, SQLAlchemy, Asyncio, 6 Agents     |  55   |
| **10** | [Integrated GenAI Application (Capstone Project)](Tutorial-10-Integrated-GenAI/)                    | `app.py`, FastAPI `api/main.py`, Agents, RAG, Tests   | Streamlit + FastAPI + FAISS + Multi-Agent  |  10   |

---

## Repository Architectural Layout

```
GA-TUTORIALS/
├── LICENSE                             <- MIT License
├── README.md                           <- Master repository documentation
├── requirements.txt                    <- Unified dependencies across all 10 tutorials
├── .gitignore                          <- Git hygiene rules (caches, venvs, .env, DBs)
├── .env.example                        <- Template environment configuration
│
├── Tutorial-01-Open-Source-LLMs/       <- Module 01: Transformers, Attention & Decoding
│   ├── README.md
│   ├── tutorial_01.ipynb
│   ├── requirements.txt
│   └── resources/attention_heads_visualization.png
│
├── Tutorial-02-Tokenization-Embeddings/ <- Module 02: BPE, WordPiece & Similarity Search
│   ├── README.md
│   ├── tutorial_02.ipynb
│   ├── requirements.txt
│   └── resources/semantic_similarity_matrix.png
│
├── Tutorial-03-Prompt-Engineering/     <- Module 03: Prompt Topologies & Measured Benchmark
│   ├── README.md
│   ├── tutorial_03.ipynb
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/prompt_evaluation_comparison.png
│
├── Tutorial-04-LLM-Chatbot/            <- Module 04: Stateful Sliding-Window Chatbot
│   ├── README.md
│   ├── app.py                         <- Interactive Streamlit chatbot
│   ├── chatbot.ipynb                  <- Multi-turn state & eviction notebook
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/chatbot_architecture.png
│
├── Tutorial-05-Semantic-Search-FAISS/  <- Module 05: FAISS, ChromaDB & AgriRAG Benchmark
│   ├── README.md
│   ├── tutorial_05.ipynb
│   ├── requirements.txt
│   └── resources/keyword_vs_semantic_comparison.png
│
├── Tutorial-06-PDF-RAG/                <- Module 06: Production PDF Question-Answering
│   ├── README.md
│   ├── rag_engine.py                  <- Shared PyMuPDF + MiniLM + FAISS pipeline
│   ├── app.py                         <- Interactive Streamlit RAG application
│   ├── tutorial_06.ipynb              <- End-to-end PDF RAG walkthrough
│   ├── requirements.txt
│   ├── .env.example
│   ├── sample_documents/sample_ai_overview.pdf
│   └── tests/test_pdf_rag.py          <- Automated PDF & retrieval tests (3 tests)
│
├── Tutorial-07-RAG-Evaluation/         <- Module 07: Empirical RAG Evaluation
│   ├── README.md
│   ├── evaluation.py                  <- Automated benchmark engine
│   ├── tutorial_07.ipynb              <- Evaluation walkthrough notebook
│   ├── requirements.txt
│   ├── sample_dataset/rag_eval_dataset.json
│   ├── tests/test_empty_retrieval.py  <- Unit tests (4 tests)
│   └── resources/rag_evaluation_metrics.png
│
├── Tutorial-08-LangChain-Agent/        <- Module 08: LangChain Tool-Calling AI Agent
│   ├── README.md
│   ├── agent.py                       <- Bounded multi-step tool-calling agent + fallback
│   ├── tools.py                       <- AST Calculator, Sample Academic KB, Sample Weather
│   ├── tutorial_08.ipynb              <- LangChain execution walkthrough
│   ├── requirements.txt
│   ├── .env.example
│   ├── tests/test_agent.py            <- Agent & tool unit tests (7 tests)
│   └── resources/agent_architecture_diagram.png
│
├── Tutorial-09-Multi-Agent-API/        <- Module 09: TripMind AI Multi-Agent Service
│   ├── README.md
│   ├── main.py                        <- FastAPI entry point
│   ├── config.py / database.py        <- Pydantic settings & async SQLAlchemy setup
│   ├── agents/                        <- 6 specialized micro-agent modules
│   ├── api/                           <- REST & SSE route definitions
│   ├── models/ & schemas/             <- SQLAlchemy models & Pydantic schemas
│   ├── services/                      <- Open-Meteo, OSM Maps, Currency, LLM & Fallback
│   ├── tests/                         <- Pytest suite (55 tests)
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── Tutorial-10-Integrated-GenAI/       <- Module 10: Integrated Capstone Assistant
│   ├── README.md
│   ├── app.py                         <- Streamlit UI (Embedded or FastAPI REST mode)
│   ├── api/main.py                    <- FastAPI backend (/api/health, /ingest, /query)
│   ├── agents/                        <- Coordinator, RAG, Tool, Fact-Check agents
│   ├── rag/                           <- PyMuPDF chunker & FAISS IndexFlatIP indexer
│   ├── tests/test_integration.py      <- Integration test suite (10 tests)
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/capstone_architecture.png
│
├── docs/                               <- Academic Documentation & PDF Record Builders
│   ├── PROJECT_INDEX.md
│   ├── INSTALLATION.md
│   ├── TECHNOLOGY_STACK.md
│   ├── TUTORIAL_COMPLETION_REPORT.md
│   ├── build.py / cover.py / styles.py / conclusion.py / tut01_to_05.py / tut06_to_10.py
│   └── *.pdf
│
└── legacy/                             <- Preserved Original Repository Work
    ├── GATUT5_10.ipynb                <- Original AgriRAG baseline
    ├── GATUTRAG (1).ipynb             <- Original PyMuPDF RAG baseline
    ├── server.js / package.json / package-lock.json
    └── public/
```

---

## Module Highlights

- **[Tutorial 01](Tutorial-01-Open-Source-LLMs/):** First-principles Scaled Dot-Product Attention verification, genuine `distilgpt2` causal attention extraction across 4 `(Layer, Head)` heatmaps, and real Greedy, Beam Search (`num_beams=3`), Temperature, Top-$K$, and Top-$P$ decoding.
- **[Tutorial 02](Tutorial-02-Tokenization-Embeddings/):** Abbreviation-safe segmentation, from-scratch BPE merges, pretrained WordPiece (`distilbert-base-uncased`) vs. BPE (`distilgpt2`) subwords, `all-MiniLM-L6-v2` embeddings proving $\|u-v\|_2 = \sqrt{2 - 2\cos(\theta)}$, and query-encoded TF-IDF vs. dense semantic search.
- **[Tutorial 03](Tutorial-03-Prompt-Engineering/):** Zero-Shot, Few-Shot, Role-Based, Structured JSON, Chain-of-Thought, 3-stage `PromptChain`, and a measured 9-query benchmark (`distilgpt2` offline / Gemini live + `[BASELINE] Rule-Based`) computing actual Accuracy, Format/JSON Validity, Consistency, and Latency.
- **[Tutorial 04](Tutorial-04-LLM-Chatbot/):** Stateful chatbot ([app.py](Tutorial-04-LLM-Chatbot/app.py) & [chatbot.ipynb](Tutorial-04-LLM-Chatbot/chatbot.ipynb)) forwarding chronological sliding-window history (`2 * max_history_turns` messages) to Gemini via `google-genai` or transparent offline demonstration mode.
- **[Tutorial 05](Tutorial-05-Semantic-Search-FAISS/):** Real `SentenceTransformer` + `faiss.IndexFlatIP` / `IndexFlatL2` + `chromadb.Client()` metadata-filtered queries (`where={"category": "Irrigation"}`) and a measured 10-query AgriRAG benchmark (`100.0%` Dense FAISS Precision@1 vs. `90.0%` TF-IDF).
- **[Tutorial 06](Tutorial-06-PDF-RAG/):** Shared PyMuPDF + `SentenceTransformer` + `faiss.IndexFlatIP` pipeline ([rag_engine.py](Tutorial-06-PDF-RAG/rag_engine.py)) powering both [app.py](Tutorial-06-PDF-RAG/app.py) and [tutorial_06.ipynb](Tutorial-06-PDF-RAG/tutorial_06.ipynb) with threshold-based OOD rejection and 3 unit tests.
- **[Tutorial 07](Tutorial-07-RAG-Evaluation/):** Quantitative RAG evaluator ([evaluation.py](Tutorial-07-RAG-Evaluation/evaluation.py)) reporting in-domain `MRR = 0.8000` ($N=5$), `Recall@4 = 100.0%`, `OOD Rejection = 100.0%` (`top_sim = 0.218 < 0.30`), sentence-level Semantic Grounding Estimate ($\tau = 0.65$), and real chunk-size sensitivity (`250`/`500`/`1000` chars).
- **[Tutorial 08](Tutorial-08-LangChain-Agent/):** Modern LangChain `@tool` agent with Pydantic v2 schemas, bounded multi-step tool loop (`max_iterations=5`), safe AST math, word-boundary weather city parsing, transparent offline fallback, and 7 pytest tests.
- **[Tutorial 09](Tutorial-09-Multi-Agent-API/):** Ported TripMind AI async FastAPI service orchestrating 6 specialized agents with SQLite/AsyncPG persistence, Open-Meteo/OSM integrations, offline fallback generators, and 55 passing pytest tests.
- **[Tutorial 10](Tutorial-10-Integrated-GenAI/):** Capstone Intelligent Knowledge Assistant uniting PyMuPDF, FAISS `IndexFlatIP`, `CoordinatorAgent` (`top_k` propagation + `.env` loading), `RAGRetrievalAgent`, `ToolExecutionAgent` (AST math), `FactCheckAgent`, FastAPI, and Streamlit with 10 integration tests.

---

## Quick Start Installation Guide

### Prerequisites

- Python 3.10, 3.11, or 3.12 (**Python 3.11 recommended**)
- Git 2.30+
- CPU-only compatible (first run of Tutorials 01–03 caches `distilgpt2` ~330 MB and `distilbert-base-uncased` ~260 MB; Tutorials 02, 05–07, 10 use cached `all-MiniLM-L6-v2` ~90 MB).

### Setup Commands (Windows PowerShell)

```powershell
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
Copy-Item .env.example .env
```

---

## Verification & Automated Testing (79 Tests Total)

```bash
# Tutorial 06: PDF RAG tests (3 tests)
pytest Tutorial-06-PDF-RAG/tests -v

# Tutorial 07: RAG Evaluation empty-retrieval & threshold tests (4 tests)
pytest Tutorial-07-RAG-Evaluation/tests -v

# Tutorial 08: LangChain Agent & tool tests (7 tests)
pytest Tutorial-08-LangChain-Agent/tests -v

# Tutorial 09: TripMind AI Multi-Agent suite (55 tests)
pytest Tutorial-09-Multi-Agent-API/tests -v

# Tutorial 10: Capstone integration suite (10 tests)
pytest Tutorial-10-Integrated-GenAI/tests -v
```

---

## Academic Author & Course Credentials

- **Student:** V S Rohith ([@rohith154-vsr](https://github.com/rohith154-vsr))
- **Degree:** B.Tech in Computer Science & Engineering (Artificial Intelligence & Machine Learning)
- **Subject:** Generative and Agentic AI (GA & AA)
- **License:** [MIT License](LICENSE)
