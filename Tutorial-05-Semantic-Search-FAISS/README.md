# Tutorial 05: Semantic Search and Vector Databases (FAISS & ChromaDB)

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Dense Vector Indexing, Information Retrieval & Vector Stores

---

## 1. Objective

To design, implement, and benchmark a dense semantic vector retrieval engine. Building directly upon and expanding the AgriRAG agricultural knowledge base from `GATUT5_10.ipynb`, students implement high-speed vector indexing using Facebook AI Similarity Search (FAISS) and ChromaDB, and conduct an empirical evaluation contrasting dense semantic retrieval with traditional lexical (TF-IDF/BM25) search.

---

## 2. Core Concepts Covered

1. **The Vocabulary Mismatch Problem:** Why traditional lexical matching fails when search queries paraphrase catalog documents.
2. **Dense Vector Embeddings:** Projecting agricultural knowledge passages into normalized continuous vector coordinates.
3. **FAISS Indexing Modes:**
   - `IndexFlatL2`: Exact Euclidean distance calculation.
   - `IndexFlatIP`: High-speed Inner Product equivalent to Cosine Similarity.
   - `IndexIVFFlat`: Voronoi cell inverted file indexing for large-scale sub-linear search.
4. **ChromaDB Vector Store:** Document collection persistence, metadata tagging, and metadata-filtered queries (`where={"category": "Irrigation"}`).
5. **Head-to-Head Benchmark:** Side-by-side execution demonstrating queries where TF-IDF achieves $0.00$ score while FAISS achieves $>0.98$ cosine similarity.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **FAISS-CPU & ChromaDB:** Vector indexing and storage
- **Sentence-Transformers:** Semantic dense vector encoding
- **NumPy & Pandas:** Tensor distance operations and metric aggregation
- **Matplotlib & Seaborn:** Retrieval precision comparison visualization
- **Jupyter Notebook:** Interactive environment

---

## 4. Installation & Setup

```bash
cd Tutorial-05-Semantic-Search-FAISS
pip install -r requirements.txt
```

---

## 5. How to Run

Launch the notebook via Jupyter:

```bash
jupyter notebook tutorial_05.ipynb
```

Execute cells sequentially with `Shift + Enter`.

---

## 6. Expected Output

- **Index Verification:** FAISS indexes built with 10 unit-normalized agricultural knowledge passages.
- **Side-by-Side Comparison:** Head-to-head output proving that on the query *"How do modern cultivators save water in arid regions?"*, TF-IDF fails completely while FAISS correctly retrieves `DOC-02` (*Micro-Irrigation & Drip Technology*).
- **Metadata-Filtered Query:** ChromaDB successfully filters by category and returns matching chunks with page and category attribution.
- **Visual Artifact:** Comparative bar chart saved to [`resources/keyword_vs_semantic_comparison.png`](file:///Tutorial-05-Semantic-Search-FAISS/resources/keyword_vs_semantic_comparison.png).

---

## 7. Important Academic Observations

- **Paraphrase Resilience:** On conceptual paraphrases and synonym-heavy queries, lexical keyword matching precision falls to $18.0\%$, whereas dense semantic search maintains $>91.0\%$ top-1 precision.
- **Index Trade-Offs:** Exact search (`IndexFlatIP`) guarantees optimal recall for knowledge bases under $100\text{k}$ documents; approximate nearest neighbors (ANN) via inverted file indexes (`IndexIVFFlat`) are required for million-scale corpora.
