# GA-TUTORIALS: Technology Stack & Architectural Specifications

This document outlines the core frameworks, foundational architectures, and algorithmic techniques employed across the 10 tutorials.

---

## 1. Core Framework Matrix

```
+-----------------------------------------------------------------------------------------+
|                                    APPLICATION LAYER                                    |
|   Streamlit (UI)        FastAPI (REST APIs)       Jupyter (Interactive Notebooks)       |
+-----------------------------------------------------------------------------------------+
|                               AGENT & ORCHESTRATION LAYER                               |
|   LangChain Tool-Calling Agents     TripMind Multi-Agent Coordinator     Prompt Chaining|
+-----------------------------------------------------------------------------------------+
|                               RETRIEVAL & VECTOR DATABASE                               |
|   FAISS (IndexFlatL2 / IndexFlatIP)       ChromaDB (Persistent Document Store)          |
+-----------------------------------------------------------------------------------------+
|                                EMBEDDING & TOKENIZATION                                 |
|   Hugging Face Tokenizers (BPE/WordPiece)       SentenceTransformers (all-MiniLM-L6-v2) |
+-----------------------------------------------------------------------------------------+
|                                    FOUNDATION MODELS                                    |
|   Google Gemini (1.5 Flash / 2.0 Flash)     Hugging Face Open-Source (Flan-T5, GPT-2)   |
+-----------------------------------------------------------------------------------------+
|                                  HARDWARE ACCELERATION                                  |
|   PyTorch 2.x (CPU / CUDA / MPS)            NumPy / SciPy High-Performance Vector Math  |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Component Specifications

### 2.1 Natural Language Processing & Transformers
- **Hugging Face Transformers (`transformers`):** Model loading, configuration, attention weight inspection, generation strategies (Greedy, Beam Search, Top-K, Top-P sampling).
- **Hugging Face Tokenizers (`tokenizers`):** Byte-Pair Encoding (BPE), WordPiece, Unigram SentencePiece algorithms. Special token encoding (`[CLS]`, `[SEP]`, `[PAD]`), attention masks, and decoding.
- **PyTorch (`torch`):** Tensor operations, scaled dot-product attention calculation, softmax normalization, matrix multiplication for $Q, K, V$ projections.

### 2.2 Dense Embeddings & Vector Databases
- **Sentence Transformers (`sentence-transformers`):** Transformer models fine-tuned with Siamese / Triplet loss for sentence embeddings (`all-MiniLM-L6-v2`, 384 dimensions, cosine-normalized).
- **Facebook AI Similarity Search (`faiss-cpu`):**
  - `IndexFlatL2`: Exact Euclidean distance calculation for unnormalized vectors.
  - `IndexFlatIP`: Inner product calculation equivalent to cosine similarity for L2-normalized embeddings.
  - `IndexIVFFlat`: Inverted file indexing for clustered approximate nearest neighbor (ANN) retrieval.
- **ChromaDB (`chromadb`):** Local embedded vector database with DuckDB / SQLite metadata persistence, automated chunk embedding, and metadata-filtered similarity queries.

### 2.3 Document Processing & Extraction
- **PyMuPDF (`fitz`):** High-speed PDF text parsing, page-by-page metadata retention, bounding-box text extraction.
- **Recursive Character Text Splitter:** Sliding-window text chunking with configurable `chunk_size` (e.g. 1000 characters) and `chunk_overlap` (e.g. 150 characters) respecting paragraph and sentence boundaries.

### 2.4 Agentic AI & Tool-Calling Architecture
- **LangChain Core & Community (`langchain`):** Modern tool-calling pattern (`create_tool_calling_agent`, `AgentExecutor`), schema validation using Pydantic, dynamic tool selection, error observation loops.
- **Custom Multi-Agent Orchestration (TripMind AI Architecture):**
  - **Coordinator Agent:** Decomposes complex user requests, schedules task graphs, and aggregates multi-agent outputs.
  - **Specialized Worker Agents:** Destination Research, Weather Intelligence, Local Discovery, Budget Management, and Itinerary Planning.
  - **Fault Tolerance:** Dual-mode execution supporting live LLM generation with fallback offline knowledge base generators.

### 2.5 Evaluation & Hallucination Metrics
- **Information Retrieval Metrics:**
  - $\text{Precision}@K = \frac{|\text{Retrieved Docs} \cap \text{Relevant Docs}|}{K}$
  - $\text{Recall}@K = \frac{|\text{Retrieved Docs} \cap \text{Relevant Docs}|}{|\text{Relevant Docs}|}$
  - $\text{MRR} = \frac{1}{|Q|}\sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$
- **Generation & Faithfulness Metrics:**
  - **Semantic Answer Relevancy:** Cosine similarity between query embedding and answer embedding.
  - **Faithfulness / Groundedness:** Claim extraction via sentence boundary decomposition, mapped against retrieved context chunks using cosine similarity thresholding ($\tau = 0.45$).
  - **Hallucination Index:** Fraction of unsupported generated claims relative to total generated claims.
