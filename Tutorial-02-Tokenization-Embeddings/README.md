# Tutorial 02: Tokenization, Embeddings & Similarity Search

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Linguistic Representation & Dense Semantic Retrieval

---

## 1. Objective

To understand and implement the complete text representation pipeline of modern NLP and Generative AI: from character, word, and subword tokenization (BPE, WordPiece, SentencePiece) through dense contextual vector embeddings, mathematical distance metrics (Cosine vs. Euclidean), and semantic similarity search ranking.

---

## 2. Core Concepts Covered

1. **Word & Sentence Segmentation:** Overcoming punctuation boundary ambiguity.
2. **Subword Tokenization Algorithms:**
   - **Byte-Pair Encoding (BPE):** Iterative pair frequency merging (GPT, Llama).
   - **WordPiece:** Likelihood maximization and `##` continuation prefixes (BERT).
   - **SentencePiece / Unigram:** Language-agnostic raw byte stream tokenization.
3. **BERT Special Tokens:** `[CLS]`, `[SEP]`, `[PAD]`, `token_type_ids`, and `attention_mask`.
4. **Embedding Topologies:** Sparse one-hot encodings vs. static dense vectors (Word2Vec) vs. dynamic contextual Transformer representations.
5. **Sentence Aggregation:** Mean pooling over token embeddings vs. `[CLS]` representation.
6. **Distance Metric Equivalence:** Mathematical proof that for $L_2$-normalized unit vectors:
   $$\|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{2 - 2 \cdot \text{CosineSimilarity}(\mathbf{u}, \mathbf{v})}$$
7. **Semantic Search Engine:** Query ranking, top-$K$ retrieval, and pairwise corpus similarity heatmap visualization.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **NumPy:** Matrix algebra, unit-vector normalization, cosine similarity
- **Matplotlib & Seaborn:** Semantic similarity matrix heatmap
- **Regex (`re`):** Rule-based sentence segmentation and BPE pair merging
- **Jupyter Notebook:** Interactive environment

---

## 4. Installation & Setup

```bash
cd Tutorial-02-Tokenization-Embeddings
pip install -r requirements.txt
```

---

## 5. How to Run

Launch the notebook via Jupyter:

```bash
jupyter notebook tutorial_02.ipynb
```

Execute cells sequentially with `Shift + Enter`.

---

## 6. Expected Output

- **Sentence and Word Tokenization:** Correct segmentation of multi-sentence paragraphs handling abbreviations (`"Dr."`, `"e.g."`).
- **BPE Iterative Merges:** Step-by-step trace showing pair frequency counts and vocabulary expansion.
- **Metric Verification:** Empirical confirmation that Euclidean distance and $\sqrt{2 - 2 \cdot \cos(\theta)}$ match with $0.0\times 10^0$ error discrepancy.
- **Visual Artifact:** High-resolution semantic similarity heatmap saved to [`resources/semantic_similarity_matrix.png`](file:///Tutorial-02-Tokenization-Embeddings/resources/semantic_similarity_matrix.png).
- **Semantic Search Results:** Queries retrieving matching passages across Agriculture, AI, and Space domains with $>0.97$ cosine similarity.

---

## 7. Important Academic Observations

- **Out-of-Vocabulary Resilience:** Subword algorithms solve the fixed-vocabulary dilemma by falling back to constituent characters for unseen words while maintaining compact IDs for frequent words.
- **Why Cosine Similarity Dominates NLP:** Sentence length variations alter embedding vector magnitudes; cosine similarity normalizes by vector length, focusing purely on semantic angular orientation.
