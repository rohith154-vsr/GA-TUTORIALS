# Tutorial 01: Open-Source LLMs, Hugging Face Ecosystem, Transformers & Attention Visualization

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Foundation Models and Attention Mechanics

---

## 1. Objective

To provide students with a foundational, hands-on, and mathematically rigorous understanding of Large Language Models (LLMs), contrasting open-source (open-weight) models with proprietary APIs, mastering the Hugging Face ecosystem, understanding the core Transformer encoder-decoder mechanics, deriving Scaled Dot-Product Attention from scratch, and visualizing multi-head attention patterns.

---

## 2. Core Concepts Covered

1. **Evolution of LLMs:** Autoregressive language modeling objective ($\max \sum \log P(x_t \mid x_{<t})$).
2. **Open-Source vs. Proprietary LLMs:** Detailed comparative trade-offs in weights availability, data governance, cost predictability, and fine-tuning control.
3. **Hugging Face Ecosystem:** `transformers`, `tokenizers`, `datasets`, and Model Hub navigation.
4. **Transformer Architectural Topologies:** Encoder-only (BERT), Decoder-only (GPT, LLaMA), and Encoder-Decoder (T5).
5. **Self-Attention Mathematical Derivation:**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
6. **Multi-Head Attention:** Projecting into $h$ representational subspaces and analyzing computational complexity.
7. **Attention Visualization:** Heatmap rendering showing syntactic binding and coreference resolution.
8. **Autoregressive Decoding Algorithms:** Greedy Search, Beam Search, Temperature Scaling, Top-$K$, and Top-$P$ (Nucleus) sampling.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **NumPy:** Vectorized tensor algebra and matrix projections
- **Matplotlib & Seaborn:** Attention heatmap visualization
- **Hugging Face Transformers & Tokenizers:** Architecture inspection
- **Jupyter Notebook:** Interactive reproducible environment

---

## 4. Installation & Setup

Navigate to this tutorial folder and install requirements:

```bash
cd Tutorial-01-Open-Source-LLMs
pip install -r requirements.txt
```

---

## 5. How to Run

Launch the notebook via Jupyter:

```bash
jupyter notebook tutorial_01.ipynb
```

Execute cells sequentially using `Shift + Enter`. All cells are self-contained and pre-configured to run efficiently on standard CPU or GPU hardware without requiring large disk downloads.

---

## 6. Expected Output

- **Attention Tensor Dimensions:** Verification of $(Q, K, V)$ shapes and row-normalized softmax sums equal to $1.0000$.
- **Attention Heatmaps:** 4 distinct $6 \times 6$ attention matrix heatmaps saved to [`resources/attention_heads_visualization.png`](file:///Tutorial-01-Open-Source-LLMs/resources/attention_heads_visualization.png).
- **Decoding Comparison Table:** Probability distributions for candidate tokens across Greedy, Standard ($T=1.0$), Creative ($T=1.8$), Top-$K$ ($K=3$), and Top-$P$ ($P=0.85$).

---

## 7. Important Academic Observations

- **The Role of $\sqrt{d_k}$:** Without variance stabilization by $\sqrt{d_k}$, large vector dimensions push dot-products into high absolute magnitudes, driving softmax gradients to zero and stalling training.
- **Subspace Specialization:** Individual attention heads do not replicate work; one head tracks subject-verb agreement while another tracks pronoun coreference.
- **Decoding Selection:** Deterministic greedy decoding minimizes hallucinations in structured/factual tasks, whereas nucleus sampling ($p \approx 0.90$) balances coherence with human-like linguistic variety.
