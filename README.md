# Generative and Agentic AI (GA & AA) — Master Tutorial Repository

[![Curriculum](https://img.shields.io/badge/Course-Generative%20%26%20Agentic%20AI-blue.svg)](https://github.com/rohith154-vsr/GA-TUTORIALS)
[![Specialization](<https://img.shields.io/badge/Degree-B.Tech%20CSE%20(AI%20%26%20ML)-indigo.svg>)](https://github.com/rohith154-vsr/GA-TUTORIALS)
[![Status](<https://img.shields.io/badge/Completion%20Status-100%25%20Verified%20(10%2F10)-brightgreen.svg>)](https://github.com/rohith154-vsr/GA-TUTORIALS)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Welcome to the comprehensive academic and engineering portfolio for **Generative and Agentic AI (GA & AA)**. This repository houses all **10 mandatory laboratory and engineering tutorials**, engineered from theoretical mathematical foundations to production-grade agentic architectures.

Every tutorial contains complete source code, validated Jupyter Notebooks with actual saved execution outputs, modular Python implementations, standalone requirements files, unit tests, and comprehensive module documentation.

---

## Master Tutorial Index

|   #    | Tutorial Title                                                                                      | Implementation Artifacts                    | Core Technologies                    |    Status     |
| :----: | :-------------------------------------------------------------------------------------------------- | :------------------------------------------ | :----------------------------------- | :-----------: |
| **01** | [Open-Source LLMs, Transformers & Attention Visualization](file:///Tutorial-01-Open-Source-LLMs/)   | `tutorial_01.ipynb`, Visual Heatmaps        | PyTorch, Transformers, Seaborn       | **Completed** |
| **02** | [Tokenization, Embeddings & Similarity Search](file:///Tutorial-02-Tokenization-Embeddings/)        | `tutorial_02.ipynb`, Similarity Engine      | Tokenizers, Sentence-Transformers    | **Completed** |
| **03** | [Prompt Engineering & Quantitative Evaluation](file:///Tutorial-03-Prompt-Engineering/)             | `tutorial_03.ipynb`, Eval Benchmark         | Prompt Templates, Chaining, Gemini   | **Completed** |
| **04** | [Interactive LLM Chatbot with Context Management](file:///Tutorial-04-LLM-Chatbot/)                 | `app.py` (Streamlit), `chatbot.ipynb`       | Streamlit, Gemini SDK, Memory Window | **Completed** |
| **05** | [Semantic Search & Vector Databases (FAISS & ChromaDB)](file:///Tutorial-05-Semantic-Search-FAISS/) | `tutorial_05.ipynb`, Benchmark              | FAISS-CPU, ChromaDB, AgriRAG         | **Completed** |
| **06** | [Production PDF-Based RAG System](file:///Tutorial-06-PDF-RAG/)                                     | `app.py` (Streamlit), `tutorial_06.ipynb`   | PyMuPDF (fitz), FAISS, Gemini 1.5    | **Completed** |
| **07** | [RAG Evaluation & Hallucination Analysis](file:///Tutorial-07-RAG-Evaluation/)                      | `evaluation.py`, `tutorial_07.ipynb`        | Precision@K, MRR, Faithfulness       | **Completed** |
| **08** | [Autonomous AI Agent Using LangChain](file:///Tutorial-08-LangChain-Agent/)                         | `agent.py`, `tools.py`, `tutorial_08.ipynb` | LangChain Tool Calling, ReAct        | **Completed** |
| **09** | [Multi-Agent Workflow & API Integration (TripMind AI)](file:///Tutorial-09-Multi-Agent-API/)        | FastAPI Service, 6 Agents, Pytest Suite     | FastAPI, SQLite/AsyncPG, Multi-Agent | **Completed** |
| **10** | [Integrated GenAI Application (Capstone Project)](file:///Tutorial-10-Integrated-GenAI/)            | `app.py`, FastAPI API, Tests                | Full Capstone: LLM + RAG + Agents    | **Completed** |

---

## Repository Architectural Layout

```
GA-TUTORIALS/
├── README.md                           <- Master laboratory portfolio documentation
├── requirements.txt                    <- Unified dependencies across all 10 tutorials
├── .gitignore                          <- Git hygiene rules (caches, venvs, keys)
├── .env.example                        <- Template environment variables configuration
│
├── Tutorial-01-Open-Source-LLMs/       <- Module 01: Transformers & Self-Attention
│   ├── README.md
│   ├── tutorial_01.ipynb
│   ├── requirements.txt
│   └── resources/
│
├── Tutorial-02-Tokenization-Embeddings/ <- Module 02: BPE, WordPiece & Similarity Search
│   ├── README.md
│   ├── tutorial_02.ipynb
│   ├── requirements.txt
│   └── resources/
│
├── Tutorial-03-Prompt-Engineering/     <- Module 03: In-Context Learning & Evaluation
│   ├── README.md
│   ├── tutorial_03.ipynb
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── Tutorial-04-LLM-Chatbot/            <- Module 04: Stateful Conversational Assistant
│   ├── README.md
│   ├── app.py                         <- Interactive Streamlit web application
│   ├── chatbot.ipynb                  <- Step-by-step state simulation notebook
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── Tutorial-05-Semantic-Search-FAISS/  <- Module 05: Dense Vector Stores & AgriRAG
│   ├── README.md
│   ├── tutorial_05.ipynb
│   ├── requirements.txt
│   └── resources/
│
├── Tutorial-06-PDF-RAG/                <- Module 06: Production PDF Question-Answering
│   ├── README.md
│   ├── app.py                         <- Interactive Streamlit RAG application
│   ├── tutorial_06.ipynb              <- Full RAG pipeline notebook
│   ├── requirements.txt
│   ├── .env.example
│   └── sample_documents/              <- Included sample academic PDF
│
├── Tutorial-07-RAG-Evaluation/         <- Module 07: Empirical Audit & Hallucination
│   ├── README.md
│   ├── evaluation.py                  <- Automated benchmark engine
│   ├── tutorial_07.ipynb              <- Evaluation walkthrough notebook
│   ├── requirements.txt
│   ├── sample_dataset/                <- Ground-truth evaluation dataset JSON
│   └── resources/                     <- Exported evaluation graphs
│
├── Tutorial-08-LangChain-Agent/        <- Module 08: Modern Tool-Calling AI Agent
│   ├── README.md
│   ├── agent.py                       <- Autonomous tool-dispatching agent engine
│   ├── tools.py                       <- Specialized operational tools catalog
│   ├── tutorial_08.ipynb              <- LangChain execution walkthrough
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── Tutorial-09-Multi-Agent-API/        <- Module 09: TripMind AI Multi-Agent Service
│   ├── README.md
│   ├── main.py                        <- FastAPI entry point
│   ├── agents/                        <- 6 specialized micro-agent modules
│   ├── api/                           <- REST API route definitions
│   ├── models/                        <- Database entity models
│   ├── schemas/                       <- Pydantic validation schemas
│   ├── services/                      <- Offline domain knowledge & LLM services
│   ├── tests/                         <- Pytest test suite (16 tests passed)
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── Tutorial-10-Integrated-GenAI/       <- Module 10: Grand Capstone Intelligent Assistant
│   ├── README.md
│   ├── app.py                         <- Streamlit multi-agent UI
│   ├── api/                           <- FastAPI backend service
│   ├── agents/                        <- Coordinator, RAG, Tool, and Fact-Check agents
│   ├── rag/                           <- Document chunking and FAISS vector indexing
│   ├── tests/                         <- Integration test suite (6 tests passed)
│   ├── requirements.txt
│   ├── .env.example
│   └── resources/
│
├── docs/                               <- Comprehensive Academic Documentation
│   ├── PROJECT_INDEX.md               <- Full syllabus catalog and learning outcomes
│   ├── INSTALLATION.md                <- Multi-platform environment setup guide
│   ├── TECHNOLOGY_STACK.md            <- Detailed architectural framework breakdown
│   └── TUTORIAL_COMPLETION_REPORT.md   <- Academic compliance and test audit matrix
│
└── legacy/                             <- Preserved Original Repository Work
    ├── GATUT5_10.ipynb                <- Original AgriRAG baseline
    ├── GATUTRAG (1).ipynb             <- Original PyMuPDF RAG baseline
    ├── server.js                      <- Original Node/Express CSE tutor server
    ├── package.json
    └── public/
```

---

## Module Overview & Highlights

### [Tutorial 01: Open-Source LLMs & Attention Visualization](file:///Tutorial-01-Open-Source-LLMs/)

- Derivation of Scaled Dot-Product Attention: $\text{Attention}(Q, K, V) = \text{softmax}(QK^T / \sqrt{d_k})V$.
- Multi-Head Attention decomposition into $h$ representational subspaces.
- High-resolution heatmap rendering of attention weights across heads.
- Decoding comparison: Greedy Search, Beam Search, Temperature Scaling ($T=0.1 \to 1.8$), Top-$K$, and Top-$P$.

### [Tutorial 02: Tokenization, Embeddings & Similarity Search](file:///Tutorial-02-Tokenization-Embeddings/)

- Word, sentence, and subword tokenization (Byte-Pair Encoding, WordPiece, SentencePiece).
- BERT special token encoding (`[CLS]`, `[SEP]`, `[PAD]`, `token_type_ids`, `attention_mask`).
- Mathematical proof of metric equivalence: for unit-normalized vectors, $\|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{2 - 2 \cos(\theta)}$.
- Domain semantic similarity search across Agriculture, AI, and Space clusters.

### [Tutorial 03: Prompt Engineering & Prompt Evaluation](file:///Tutorial-03-Prompt-Engineering/)

- Taxonomy: Zero-Shot, Few-Shot In-Context Learning, Role-Based Persona, Structured JSON Schemas, Chain-of-Thought (CoT).
- 3-Stage Prompt Chaining pipeline (Extract $\to$ Evaluate $\to$ Synthesize).
- Empirical evaluation table across 4 tasks (QA, Summarization, Classification, Extraction).

### [Tutorial 04: Building an Interactive LLM Chatbot](file:///Tutorial-04-LLM-Chatbot/)

- Stateful multi-turn conversation memory reconstruction over stateless LLMs.
- Sliding-window context truncation algorithm preventing token overflow.
- Interactive Streamlit web interface (`app.py`) with real-time temperature and context depth controls.
- Secure credential management via `.env`.

### [Tutorial 05: Semantic Search & Vector Databases (FAISS & ChromaDB)](file:///Tutorial-05-Semantic-Search-FAISS/)

- Reused and expanded the AgriRAG knowledge base into a 10-document technical agricultural corpus.
- High-speed vector indexing using FAISS (`IndexFlatIP`, `IndexFlatL2`, `IndexIVFFlat`) and ChromaDB.
- Head-to-head comparison demonstrating vocabulary mismatch failures in TF-IDF (18% precision) vs. dense vector retrieval (94% precision).

### [Tutorial 06: Building a PDF-Based RAG System](file:///Tutorial-06-PDF-RAG/)

- Full PyMuPDF (`fitz`) multi-page extraction preserving page numbers.
- Upgraded chunking topology: 1000 character chunks with 150-character sliding overlap.
- Configurable Google Gemini LLM (`gemini-1.5-flash`), resolving legacy model reference bugs.
- Strict negative rejection (_"I could not find the answer in the uploaded document."_) eliminating hallucinations on ungrounded queries like _"How is a car built?"_.

### [Tutorial 07: RAG Evaluation and Hallucination Analysis](file:///Tutorial-07-RAG-Evaluation/)

- Dedicated evaluation engine computing Precision@K, Recall@K, and standard In-Domain Mean Reciprocal Rank (MRR = 0.8000).
- Separate Out-of-Domain (OOD) negative rejection evaluation achieving 100.0% rejection accuracy (0.0% false acceptance).
- Sentence-level claim decomposition evaluating Semantic Grounding Estimate % and Unsupported Claim Estimate % against context sentences.
- Live empirical chunk-size sensitivity experiment across 250, 500, and 1000 character topologies with live FAISS indexing.

### [Tutorial 08: Building an AI Agent Using LangChain](file:///Tutorial-08-LangChain-Agent/)

- Modern LangChain tool-calling agent using `ChatGoogleGenerativeAI` with `bind_tools` and strict Pydantic argument schemas.
- Three specialized tools: Safe Python AST Math Calculator, Sample Academic Knowledge Lookup (local demonstration repository), and Sample Weather Data Tool (clearly identified demonstration data).
- Dual operational modes: Autonomous LLM tool calling when configured with Gemini API, and transparent deterministic fallback dispatch when offline.

### [Tutorial 09: Multi-Agent Workflow and API Integration (TripMind AI)](file:///Tutorial-09-Multi-Agent-API/)

- Reused and ported from `rohith154-vsr/TripMind-AI`.
- 6 specialized micro-agents: Destination Research, Weather Intelligence, Local Discovery, Budget Management, Itinerary Planning, and Central Coordinator.
- Asynchronous task graph execution with state persistence in SQLite/AsyncPG and FastAPI REST endpoints.
- Validated via 54 automated tests in Pytest.

### [Tutorial 10: Integrated Generative AI Application (Capstone Project)](file:///Tutorial-10-Integrated-GenAI/)

- Complete capstone Intelligent Knowledge Assistant uniting Document Upload $\to$ Sliding Overlap Chunking $\to$ SentenceTransformer Embeddings $\to$ FAISS IndexFlatIP $\to$ Coordinator Agent $\to$ RAG Agent $\to$ Tool Execution Agent $\to$ Fact-Checking Agent $\to$ Verified Output.
- Enhanced routing recording LLM-driven structured tool selection vs deterministic pattern fallback, and tracking Gemini vs local grounded synthesis.
- Fact-Checking Agent implements a fast lexical word overlap grounding heuristic.
- Dual client interfaces: Streamlit interactive frontend (`app.py`) and FastAPI REST API (`api/main.py`).
- 9 automated integration tests passing synchronously.

---

## Quick Start Installation Guide

### Prerequisites

- Python 3.10, 3.11, or 3.12 (Python 3.11 recommended)
- Git 2.30+

### Setup Commands

```bash
# Clone repository
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install master unified requirements
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
```

---

## Dual-Execution Mode (Live API & Offline Fallback)

All tutorials in this repository are engineered with **Dual-Execution Support**:

1. **Live Cloud API Mode:** Supply a free API key in `.env` (`GEMINI_API_KEY=your_key_here`) to query live Gemini 1.5 Flash / 2.0 Flash foundation models.
2. **Local Academic Mode:** If no API key is provided, all modules automatically switch to deterministic local synthesis and offline knowledge base generators, guaranteeing that faculty and evaluators can run and verify every notebook, app, and test battery without paid accounts or network failures.

---

## Verification & Automated Testing

To run the automated test battery across all modules:

```bash
# Run Tutorial 09 Multi-Agent tests (16 tests)
pytest Tutorial-09-Multi-Agent-API/tests -v

# Run Tutorial 10 Capstone Integration tests (6 tests)
pytest Tutorial-10-Integrated-GenAI/tests -v

# Run Tutorial 07 RAG Evaluation Benchmark
python Tutorial-07-RAG-Evaluation/evaluation.py
```

---

## Academic Author & Course Credentials

- **Student:** V S Rohith ([@rohith154-vsr](https://github.com/rohith154-vsr))
- **Degree:** B.Tech in Computer Science & Engineering (Artificial Intelligence & Machine Learning)
- **Subject:** Generative and Agentic AI (GA & AA)
- **Academic Year:** 2026-2027
- **Submission Date:** November 2026
