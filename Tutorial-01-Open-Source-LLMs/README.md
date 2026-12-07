# Tutorial 01: Open-Source LLMs, Transformers & Attention Visualization

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Foundation Models, Self-Attention & Autoregressive Decoding

---

## 1. Objective

To build a rigorous mathematical and practical understanding of Large Language Models (LLMs): contrasting open-weight models with proprietary APIs, running real tokenization and inference with Hugging Face `distilgpt2` on CPU, deriving Scaled Dot-Product Attention from first principles, extracting and visualizing **actual** causal attention weights, and comparing autoregressive decoding strategies.

---

## 2. Core Concepts Covered

1. **Autoregressive Language Modeling:** Conditional log-likelihood objective ($\mathcal{L}(\theta) = \sum_{t=1}^T \log P_\theta(x_t \mid \mathbf{x}_{<t})$) and temperature-scaled softmax.
2. **Open-Weight vs. Commercial APIs:** Trade-offs across inspectability, data governance, fine-tuning, and cost.
3. **Real Hugging Face Inference (`distilgpt2`):** Tokenization, model architecture inspection (6 layers, 12 heads, $d_{\text{model}} = 768$), and `output_attentions=True` extraction using `attn_implementation="eager"`.
4. **Scaled Dot-Product Attention:** NumPy implementation verifying row-wise softmax normalization and causal masking.
5. **Multi-Head Attention Visualization:** Heatmaps of four `(Layer, Head)` attention matrices extracted directly from `distilgpt2`.
6. **Autoregressive Decoding Algorithms:** Greedy Search, Beam Search (`num_beams=3`), Temperature Scaling ($T = 0.2, 1.0, 1.8$), Top-$K$ ($K=3, 20$), and Top-$P$ Nucleus Sampling ($P=0.50, 0.90$).

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **PyTorch & Hugging Face `transformers` / `tokenizers`:** Pretrained `distilgpt2` inference and attention extraction
- **NumPy:** First-principles $Q, K, V$ attention and probability filtering
- **Matplotlib & Seaborn:** Attention heatmap rendering
- **Jupyter Notebook:** [tutorial_01.ipynb](tutorial_01.ipynb)

---

## 4. Installation & Setup

```bash
cd Tutorial-01-Open-Source-LLMs
pip install -r requirements.txt
```

> **Model Download Note:** On first execution, `distilgpt2` (~330 MB) is downloaded from Hugging Face Hub and cached locally for subsequent offline CPU runs.

---

## 5. How to Run

```bash
jupyter notebook tutorial_01.ipynb
```

Execute cells sequentially from top to bottom (`Shift + Enter`).

---

## 6. Generated Output & Visual Artifact

- **Attention Verification:** Confirms causal attention row sums equal `1.0` and upper-triangular future-token weights equal `0.0`.
- **Actual Attention Heatmaps:** Saved to [resources/attention_heads_visualization.png](resources/attention_heads_visualization.png).
- **Decoding Table & Continuations:** Displays next-token probability distributions and generated text across Greedy, Beam, Temperature, Top-$K$, and Top-$P$ strategies.

![Multi-Head Attention Visualization](resources/attention_heads_visualization.png)
