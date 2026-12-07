# Tutorial 05: Semantic Search and Vector Databases (FAISS & ChromaDB)

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Dense Vector Indexing, ChromaDB Filtering & Empirical Retrieval Benchmarking

---

## 1. Objective

To implement and benchmark a genuine dense semantic search engine over the expanded **AgriRAG** 10-document agricultural knowledge base (building on `legacy/GATUT5_10.ipynb`) using **SentenceTransformers** (`all-MiniLM-L6-v2`), **FAISS** (`IndexFlatIP` and `IndexFlatL2`), and **ChromaDB** with metadata filtering, contrasted against a real **Scikit-Learn TF-IDF** lexical baseline.

---

## 2. Core Concepts Covered

1. **Real Dense Embeddings (`all-MiniLM-L6-v2`):** 384-dimensional vectors normalized via `faiss.normalize_L2()`.
2. **FAISS Exact Indexing (`IndexFlatIP` & `IndexFlatL2`):** Verifying identical top-$K$ rankings for unit-normalized vectors.
3. **ChromaDB Metadata Filtering:** Creating a real `chromadb.Client()` collection and executing `where={"category": "Irrigation"}` queries.
4. **Genuine Query Encoding & Benchmark ($N=10$):** Encoding raw queries directly (no category shortcuts) across exact-keyword, synonym, and conceptual paraphrase queries.

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **`sentence-transformers`:** `all-MiniLM-L6-v2` encoder
- **`faiss-cpu` & `chromadb`:** Vector indices and metadata-filtered vector store
- **Scikit-Learn, NumPy, Pandas, Matplotlib:** `TfidfVectorizer` baseline and empirical charts
- **Jupyter Notebook:** [tutorial_05.ipynb](tutorial_05.ipynb)

---

## 4. Installation & Setup

```bash
cd Tutorial-05-Semantic-Search-FAISS
pip install -r requirements.txt
```

---

## 5. How to Run

```bash
jupyter notebook tutorial_05.ipynb
```

Execute cells sequentially (`Shift + Enter`).

---

## 6. Observed Empirical Results ($N=10$ AgriRAG Queries)

| Metric | Lexical TF-IDF | Dense FAISS (`all-MiniLM-L6-v2`) |
|:---|:---:|:---:|
| **Precision@1 (%)** | 90.0% | **100.0%** |
| **Recall@3 (%)** | 100.0% | **100.0%** |
| **MRR (%)** | 95.0% | **100.0%** |

- On the paraphrase query *"How do cultivators conserve moisture in arid fields?"*, TF-IDF failed at Top-1 (selecting `DOC-06`), whereas FAISS correctly retrieved `DOC-02` (*Micro-Irrigation & Drip Technology*).
- Generated chart saved to [resources/keyword_vs_semantic_comparison.png](resources/keyword_vs_semantic_comparison.png).

![TF-IDF vs Dense FAISS Comparison](resources/keyword_vs_semantic_comparison.png)
