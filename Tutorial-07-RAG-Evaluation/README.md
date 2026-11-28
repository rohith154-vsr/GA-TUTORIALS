# Tutorial 07: RAG Evaluation and Hallucination Analysis

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Empirical Evaluation Metrics, Faithfulness Verification & Hallucination Mitigation

---

## 1. Objective

To establish a standardized, quantitative evaluation engine for the PDF-based RAG pipeline developed in Tutorial 06. Students evaluate retrieval precision and recall, calculate Mean Reciprocal Rank (MRR), quantify answer correctness, decompose answers into atomic claims to measure Faithfulness % and Hallucination Index %, and conduct an empirical chunk-size comparison experiment.

---

## 2. Core Concepts Covered

1. **Retrieval Information Metrics:** Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
2. **Context Relevance:** Semantic similarity between user queries and retrieved context chunks.
3. **Answer Correctness:** Quantitative alignment between generated responses and ground-truth references.
4. **Sentence-Level Claim Decomposition:** Breaking answers into atomic assertions and computing semantic support against context chunks ($\tau = 0.40$).
5. **Hallucination Detection:** Quantifying the percentage of unsupported claims.
6. **Chunk-Size Sensitivity Analysis:** Evaluating small (250 chars), medium (500 chars), and large (1000 chars) chunks across retrieval precision and faithfulness.
7. **Negative Control Verification:** Evaluating ungrounded out-of-domain queries (*"How is a car built?"*).

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **Sentence-Transformers:** `all-MiniLM-L6-v2` dense embedding generation (384-dimensional coordinates)
- **FAISS (Facebook AI Similarity Search):** `IndexFlatIP` with L2 vector normalization for exact cosine nearest-neighbor search
- **PyMuPDF / PyPDF:** Document ingestion and chunk boundary preservation
- **Pandas:** Structured metric tables and empirical statistical aggregation
- **NumPy & Matplotlib:** Vectorized metrics and dual-subplot chart generation
- **JSON:** Standardized evaluation dataset schema management
- **Jupyter Notebook & Standalone Python Engine:** Reproducible experimentation

---

## 4. Installation & Setup

```bash
cd Tutorial-07-RAG-Evaluation
pip install -r requirements.txt
```

---

## 5. How to Run

### Option A: Execute Automated Evaluation Script
```bash
python evaluation.py
```
This executes the full evaluation suite, prints metric tables to the console, and exports [`resources/rag_evaluation_metrics.png`](file:///Tutorial-07-RAG-Evaluation/resources/rag_evaluation_metrics.png).

### Option B: Interactive Demonstration Notebook
```bash
jupyter notebook tutorial_07.ipynb
```

---

## 6. Actual Empirical Results (Sentence Transformers + FAISS)

```
=====================================================================================
TUTORIAL 07: EMPIRICAL RAG EVALUATION & HALLUCINATION ANALYSIS BENCHMARK
=====================================================================================
     ID                                        Question Target Chunk      Top Chunk  Top Sim  Precision@4  Recall@4  Reciprocal Rank  Context Relevance %  Answer Correctness %  Faithfulness %  Hallucination %
EVAL-01 What is the primary purpose of sliding-windo...     Chunk #2 Chunk #2 (P.2)    0.779         0.25       1.0              1.0                 77.9                  57.1           100.0              0.0
EVAL-02 How does FAISS index dense continuous vector...     Chunk #4 Chunk #4 (P.3)    0.466         0.25       1.0              1.0                 46.6                  50.5           100.0              0.0
EVAL-03 What role does the central coordinator agent...     Chunk #6 Chunk #7 (P.4)    0.748         0.25       1.0              0.5                 74.8                  82.4           100.0              0.0
EVAL-04 What core weaknesses of standard parametric ...     Chunk #0 Chunk #5 (P.3)    0.356         0.25       1.0              0.5                 35.6                  20.4           100.0              0.0
EVAL-05 What character sizes are recommended for sli...     Chunk #2 Chunk #2 (P.2)    0.487         0.25       1.0              1.0                 48.7                  32.7           100.0              0.0
EVAL-06 How is a modern automobile assembled on an i...   None (OOD) Chunk #1 (P.1)    0.218         1.00       1.0              1.0                 21.8                  97.0           100.0              0.0
-------------------------------------------------------------------------------------
Mean Reciprocal Rank (MRR)   : 0.8333
Mean Retrieval Recall@4      : 100.00%
Mean Context Relevance       : 50.90%
Mean Answer Correctness      : 56.68%
Mean System Faithfulness     : 100.00%
Mean Hallucination Index     : 0.00%
=====================================================================================
```

### Empirical Chunk-Size Topology Sensitivity Analysis:
```
Chunk Size  Total Chunks  Retrieval Precision@4 %  Retrieval Recall@4 %  Context Relevance %  Faithfulness %
 250 Chars            12                     25.0                  75.0                 52.2            82.5
 500 Chars             6                     18.8                  75.0                 41.9            86.9
1000 Chars             3                     18.8                  75.0                 27.6            96.9
```

---

## 7. Important Academic Observations

- **Distinct Metric Separation:** Separates deterministic retrieval metrics (Precision@K, Recall@K, MRR) calculated over true FAISS cosine similarity indices from generative alignment metrics (Context Relevance, Answer Correctness, and Claim Grounding).
- **Out-of-Domain Detection:** Negative control query EVAL-06 produces a maximum retrieval cosine similarity of only $0.218$ (well below the $0.40$ threshold), correctly triggering negative rejection (*"I could not find the answer in the uploaded document."*), preventing parametric hallucinations.
- **Chunk-Size Tradeoffs:** Smaller chunks (250 chars) yield higher context relevance ($52.2\%$) due to vector specificity, while larger chunks (1000 chars) achieve higher overall faithfulness ($96.9\%$) by keeping complex multi-clause propositions intact.
