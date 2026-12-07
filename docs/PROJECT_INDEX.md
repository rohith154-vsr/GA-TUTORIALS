# GA-TUTORIALS: Comprehensive Project Index

**Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Department:** Computer Science and Engineering  
**Repository:** [rohith154-vsr/GA-TUTORIALS](https://github.com/rohith154-vsr/GA-TUTORIALS)

---

## Master Tutorial Index

| # | Tutorial Title | Module Directory | Deliverables | Primary Technologies | Tests |
|:---:|:---|:---|:---|:---|:---:|
| **01** | Open-Source LLMs, Transformers & Attention | [Tutorial-01-Open-Source-LLMs/](../Tutorial-01-Open-Source-LLMs/) | `tutorial_01.ipynb`, Heatmaps | PyTorch, `distilgpt2`, NumPy, Seaborn | — |
| **02** | Tokenization, Embeddings & Similarity Search | [Tutorial-02-Tokenization-Embeddings/](../Tutorial-02-Tokenization-Embeddings/) | `tutorial_02.ipynb`, Heatmap | WordPiece, BPE, `all-MiniLM-L6-v2`, TF-IDF | — |
| **03** | Prompt Engineering & Quantitative Evaluation | [Tutorial-03-Prompt-Engineering/](../Tutorial-03-Prompt-Engineering/) | `tutorial_03.ipynb`, Benchmark Chart | `distilgpt2`, `google-genai`, Pandas | — |
| **04** | Interactive LLM Chatbot with Context Management | [Tutorial-04-LLM-Chatbot/](../Tutorial-04-LLM-Chatbot/) | `app.py`, `chatbot.ipynb` | Streamlit, `google-genai`, Sliding Window | — |
| **05** | Semantic Search & Vector Databases | [Tutorial-05-Semantic-Search-FAISS/](../Tutorial-05-Semantic-Search-FAISS/) | `tutorial_05.ipynb`, AgriRAG Chart | `faiss-cpu`, `chromadb`, MiniLM, TF-IDF | — |
| **06** | Production PDF-Based RAG System | [Tutorial-06-PDF-RAG/](../Tutorial-06-PDF-RAG/) | `rag_engine.py`, `app.py`, `tutorial_06.ipynb` | PyMuPDF, FAISS `IndexFlatIP`, MiniLM | 3 |
| **07** | RAG Evaluation & Hallucination Analysis | [Tutorial-07-RAG-Evaluation/](../Tutorial-07-RAG-Evaluation/) | `evaluation.py`, `tutorial_07.ipynb` | Precision@K, MRR, Grounding Est., FAISS | 4 |
| **08** | Autonomous AI Agent Using LangChain | [Tutorial-08-LangChain-Agent/](../Tutorial-08-LangChain-Agent/) | `agent.py`, `tools.py`, `tutorial_08.ipynb` | LangChain `@tool`, AST Math, Gemini | 7 |
| **09** | Multi-Agent Workflow & API (TripMind AI) | [Tutorial-09-Multi-Agent-API/](../Tutorial-09-Multi-Agent-API/) | FastAPI Service, 6 Agents, DB | FastAPI, SQLAlchemy, Asyncio, 6 Agents | 55 |
| **10** | Integrated GenAI Application (Capstone) | [Tutorial-10-Integrated-GenAI/](../Tutorial-10-Integrated-GenAI/) | `app.py`, `api/main.py`, Agents, RAG | Streamlit + FastAPI + FAISS + 4 Agents | 10 |

---

## Detailed Module Summary

- **Tutorial 01 ([README](../Tutorial-01-Open-Source-LLMs/README.md)):** Mathematical derivation of Scaled Dot-Product Attention, real causal attention extraction from `distilgpt2`, and Greedy, Beam (`num_beams=3`), Temperature, Top-$K$, and Top-$P$ decoding.
- **Tutorial 02 ([README](../Tutorial-02-Tokenization-Embeddings/README.md)):** Abbreviation-safe segmentation, from-scratch BPE, pretrained WordPiece (`distilbert-base-uncased`) and BPE (`distilgpt2`), metric equivalence proof ($\|u-v\|_2 = \sqrt{2 - 2\cos(\theta)}$), and query-encoded TF-IDF vs. `all-MiniLM-L6-v2` search.
- **Tutorial 03 ([README](../Tutorial-03-Prompt-Engineering/README.md)):** Parameterized prompt templates, 3-stage `PromptChain`, and live/offline benchmark measuring Accuracy, Format/JSON Validity, Consistency, and Latency on $N=9$ queries.
- **Tutorial 04 ([README](../Tutorial-04-LLM-Chatbot/README.md)):** Turn-based sliding-window chatbot forwarding chronological `user`/`model` turns via `google-genai` or transparent offline demonstration mode.
- **Tutorial 05 ([README](../Tutorial-05-Semantic-Search-FAISS/README.md)):** Real `faiss.IndexFlatIP` / `IndexFlatL2`, `chromadb.Client()` metadata filtering, and 10-query AgriRAG benchmark (`100.0%` Dense FAISS vs. `90.0%` TF-IDF Precision@1).
- **Tutorial 06 ([README](../Tutorial-06-PDF-RAG/README.md)):** Unified `rag_engine.py` for PyMuPDF extraction of `sample_ai_overview.pdf`, overlapping chunking, FAISS indexing, threshold-based OOD rejection, and Streamlit Q&A.
- **Tutorial 07 ([README](../Tutorial-07-RAG-Evaluation/README.md)):** Quantitative evaluation reporting `MRR = 0.8000` ($N=5$), `Recall@4 = 100.0%`, `OOD Rejection = 100.0%`, Semantic Grounding Estimate ($\tau = 0.65$), and real chunk-size sensitivity (`250`/`500`/`1000` chars).
- **Tutorial 08 ([README](../Tutorial-08-LangChain-Agent/README.md)):** LangChain `@tool` + Pydantic schemas, bounded multi-step loop (`max_iterations=5`), safe AST math, word-boundary weather lookup, and offline fallback.
- **Tutorial 09 ([README](../Tutorial-09-Multi-Agent-API/README.md)):** TripMind AI 6-agent async FastAPI platform with SQLite/AsyncPG persistence and 55 automated pytest tests.
- **Tutorial 10 ([README](../Tutorial-10-Integrated-GenAI/README.md)):** Capstone Intelligent Knowledge Assistant connecting Streamlit UI (Embedded or FastAPI REST mode), PyMuPDF ingestion, FAISS `IndexFlatIP`, `top_k`-aware `CoordinatorAgent`, AST `ToolExecutionAgent`, and `FactCheckAgent`.
