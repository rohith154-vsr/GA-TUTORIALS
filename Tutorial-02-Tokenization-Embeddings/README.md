# Tutorial 02: Tokenization, Embeddings & Similarity Search

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Linguistic Representation & Dense Semantic Retrieval

---

## 1. Objective

To implement the end-to-end NLP representation pipeline: abbreviation-safe sentence and word segmentation, from-scratch Byte-Pair Encoding (BPE), real pretrained WordPiece (`distilbert-base-uncased`) and BPE (`distilgpt2`) tokenizers, dense `SentenceTransformer` embeddings (`all-MiniLM-L6-v2`), mathematical proof of Euclidean-Cosine metric equivalence, and genuine lexical vs. semantic query search.

---

## 2. Core Concepts Covered

1. **Abbreviation-Safe Segmentation:** Handling abbreviations (`Dr.`, `e.g.`) cleanly without invalid variable-width regex lookbehinds.
2. **Subword Tokenization:**
   - **From-Scratch BPE:** Iterative pair frequency merging.
   - **Pretrained WordPiece & BPE:** Comparing `##` subword splits (`distilbert-base-uncased`) against GPT BPE (`distilgpt2`) and special tokens (`[CLS]`, `[SEP]`, `[PAD]`, `token_type_ids`, `attention_mask`).
3. **Dense Sentence Embeddings:** 384-dimensional unit-normalized vectors from `all-MiniLM-L6-v2`.
4. **Metric Equivalence Verification:**
   $$\|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{2 - 2 \cdot \text{CosineSimilarity}(\mathbf{u}, \mathbf{v})}$$
5. **Lexical vs. Semantic Search:** Head-to-head ranking encoding the raw query string with `TfidfVectorizer` vs. `SentenceTransformer` across a 9-document corpus (Agriculture, AI, Space).

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **Hugging Face `transformers` & `tokenizers`:** Pretrained WordPiece and BPE tokenizers
- **`sentence-transformers`:** `all-MiniLM-L6-v2` embeddings
- **Scikit-Learn & NumPy:** `TfidfVectorizer` baseline and vector distance math
- **Matplotlib & Seaborn:** Pairwise corpus similarity heatmap
- **Jupyter Notebook:** [tutorial_02.ipynb](tutorial_02.ipynb)

---

## 4. Installation & Setup

```bash
cd Tutorial-02-Tokenization-Embeddings
pip install -r requirements.txt
```

---

## 5. How to Run

```bash
jupyter notebook tutorial_02.ipynb
```

Execute cells sequentially (`Shift + Enter`).

---

## 6. Generated Output & Visual Artifact

- **Segmentation & Subwords:** Clean 2-sentence segmentation, 5-step BPE merge trace, and real WordPiece `[CLS]`/`[SEP]`/`[PAD]` tensors.
- **Metric Equivalence:** Empirical discrepancy between $\|\mathbf{u}-\mathbf{v}\|_2$ and $\sqrt{2 - 2\cos(\theta)}$ verified at floating-point precision ($<10^{-7}$).
- **Similarity Matrix Heatmap:** Saved to [resources/semantic_similarity_matrix.png](resources/semantic_similarity_matrix.png).

![Pairwise Semantic Similarity Matrix](resources/semantic_similarity_matrix.png)
