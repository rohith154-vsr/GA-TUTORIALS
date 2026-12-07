# Tutorial 07: RAG Evaluation and Hallucination Analysis

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Empirical Retrieval Metrics, Grounding Estimates & Chunk-Size Sensitivity

---

## 1. Objective

To establish a quantitative evaluation suite for the Tutorial 06 RAG pipeline using [evaluation.py](evaluation.py) and [tutorial_07.ipynb](tutorial_07.ipynb). Computes standard in-domain retrieval metrics (**Precision@K**, **Recall@K**, **MRR**), independent **Out-of-Domain (OOD) Rejection Accuracy**, sentence-level **Semantic Grounding Estimate** ($\tau = 0.65$), and a live **Chunk-Size Sensitivity Experiment** across `250`, `500`, and `1000` character windows.

---

## 2. Core Metrics & Methodology

1. **In-Domain Retrieval ($N_{\text{in}} = 5$):** Precision@4, Recall@4, and Mean Reciprocal Rank ($\text{MRR} = \frac{1}{|Q_{\text{in}}|}\sum \frac{1}{\text{rank}_i}$).
2. **Out-of-Domain Negative Control ($N_{\text{ood}} = 1$):** Excluded from MRR denominator and gated via cosine similarity threshold (`top_sim < 0.30`).
3. **Context Relevance & Answer Correctness:** Embedding cosine similarity combined with lexical token F1.
4. **Semantic Grounding Estimate ($\tau = 0.65$):** Sentence-level claim decomposition scored by max cosine similarity against retrieved context sentences. Explicitly labeled as an embedding-similarity heuristic rather than a formal Natural Language Inference (NLI) entailment model.

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **`sentence-transformers` (`all-MiniLM-L6-v2`) & `faiss-cpu` (`IndexFlatIP`)**
- **Pandas, NumPy, Matplotlib, PyMuPDF**
- **Pytest / Unittest:** 4 automated tests in [tests/test_empty_retrieval.py](tests/test_empty_retrieval.py)

---

## 4. Installation & Setup

```bash
cd Tutorial-07-RAG-Evaluation
pip install -r requirements.txt
```

---

## 5. How to Run

### Option A: Automated Evaluation Script
```bash
python evaluation.py
```
Exports [resources/rag_evaluation_metrics.png](resources/rag_evaluation_metrics.png).

### Option B: Interactive Notebook
```bash
jupyter notebook tutorial_07.ipynb
```

### Option C: Unit Tests (4 tests)
```bash
pytest tests/ -v
```

---

## 6. Observed Empirical Results (`sample_dataset/rag_eval_dataset.json`)

- **Mean Reciprocal Rank (MRR):** `0.8000` ($N_{\text{in}} = 5$)
- **Mean Retrieval Recall@4:** `100.00%` | **Mean Precision@4:** `25.00%`
- **OOD Rejection Accuracy:** `100.00%` (`EVAL-06` top similarity `0.218 < 0.30`)
- **Mean Context Relevance:** `50.90%` | **In-Domain Answer Correctness:** `48.62%` ($N=5$; Overall incl. OOD: `56.68%`)
- **Semantic Grounding Estimate:** `100.00%` ($\tau = 0.65$)
- **Chunk-Size Sensitivity:** `250 Chars` (12 chunks) achieved `25.0%` Precision@4 and `52.2%` Context Relevance vs. `18.8%` Precision@4 and `27.6%` Context Relevance at `1000 Chars` (3 chunks).

![RAG Evaluation Metrics](resources/rag_evaluation_metrics.png)
