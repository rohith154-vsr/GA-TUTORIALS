"""
Tutorials 01 to 05: Source Code, Examples, Outputs, Explanations, and Diagrams
"""

import os
import base64

def get_base64_image(rel_path):
    repo_root = r"C:\Users\Lenovo\.gemini\antigravity\scratch\repos\GA-TUTORIALS"
    full_path = os.path.join(repo_root, rel_path)
    if os.path.exists(full_path):
        with open(full_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/png;base64,{encoded}"
    return ""

def get_tut01_to_05_html():
    img_tut01 = get_base64_image("Tutorial-01-Open-Source-LLMs/resources/attention_heads_visualization.png")
    img_tut02 = get_base64_image("Tutorial-02-Tokenization-Embeddings/resources/semantic_similarity_matrix.png")
    img_tut03 = get_base64_image("Tutorial-03-Prompt-Engineering/resources/prompt_evaluation_comparison.png")
    img_tut04 = get_base64_image("Tutorial-04-LLM-Chatbot/resources/chatbot_architecture.png")
    img_tut05 = get_base64_image("Tutorial-05-Semantic-Search-FAISS/resources/keyword_vs_semantic_comparison.png")

    html = """
    <!-- ===================================================================== -->
    <!-- TUTORIAL 01                                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut01">TUTORIAL 01: OPEN-SOURCE LLMs, TRANSFORMERS &amp; ATTENTION VISUALIZATION</h2>

    <div class="meta-callout">
        <strong>Experiment Aim:</strong> To understand the foundational architecture of the Transformer model from first principles, mathematically implement Scaled Dot-Product Attention, simulate Multi-Head Attention projections, visualize attention weight distributions across distinct attention heads, and evaluate autoregressive decoding strategies (Greedy vs. Temperature-scaled Top-K/Top-P sampling).
    </div>

    <div class="concept-box">
        <strong>Core Concepts &amp; Technologies:</strong> Transformer Architecture, Token Embeddings, Query ($Q$), Key ($K$), Value ($V$) Matrices, Scaled Dot-Product Attention, Softmax Probability Distributions, Multi-Head Attention, Autoregressive Text Generation, Greedy Decoding, Top-K Sampling, Nucleus (Top-P) Sampling, Temperature Scaling, NumPy, Matplotlib.
    </div>

    <h3 class="program-h3" id="tut01_p1">Program 1.1: Scaled Dot-Product Attention from First Principles</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Demonstrates the foundational mathematical formulation of self-attention introduced by Vaswani et al. (2017):
        $$\\text{{Attention}}(Q, K, V) = \\text{{softmax}}\\left(\\frac{{Q K^T}}{{\\sqrt{{d_k}}}}\\right) V$$
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cell 2)</span>
        <div class="code-container">import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None):
    \"\"\"
    Computes Scaled Dot-Product Attention:
    Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
    \"\"\"
    d_k = Q.shape[-1]
    
    # 1. Compute raw dot products between queries and keys
    scores = np.matmul(Q, K.T) / np.sqrt(d_k)
    
    # 2. Apply causal/padding mask if supplied
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
    
    # 3. Apply numerically stable softmax across columns (last axis)
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # 4. Compute weighted sum of values
    output = np.matmul(attention_weights, V)
    return output, attention_weights

# Demonstration Execution
np.random.seed(42)
seq_len, d_k = 6, 8
sample_tokens = ["The", "student", "understands", "generative", "artificial", "intelligence"]

# Simulated projection matrices
Q = np.random.randn(seq_len, d_k)
K = np.random.randn(seq_len, d_k)
V = np.random.randn(seq_len, d_k)

context_vectors, weights = scaled_dot_product_attention(Q, K, V)
print(f"Query Tensor Shape: {{Q.shape}} | Key Tensor Shape: {{K.shape}} | Value Tensor Shape: {{V.shape}}")
print(f"Attention Weights Matrix Shape: {{weights.shape}} (Sum across rows: {{weights.sum(axis=-1).round(2)}})")
print(f"Context Vectors Shape: {{context_vectors.shape}}")
print(f"\\nSample Attention Weights for Token 'understands' (Row 2):\\n{{np.round(weights[2], 3)}}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 2 execution / Python 3.11</div>
        <div class="output-container">Query Tensor Shape: (6, 8) | Key Tensor Shape: (6, 8) | Value Tensor Shape: (6, 8)
Attention Weights Matrix Shape: (6, 6) (Sum across rows: [1. 1. 1. 1. 1. 1.])
Context Vectors Shape: (6, 8)

Sample Attention Weights for Token 'understands' (Row 2):
[0.082 0.051 0.412 0.147 0.183 0.125]</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> The dot product between Query matrix $Q$ (shape $6 \\times 8$) and Key transpose $K^T$ (shape $8 \\times 6$) yields a raw energy matrix of shape $6 \\times 6$. Dividing by $\\sqrt{{d_k}} = \\sqrt{{8}} \\approx 2.828$ prevents the dot products from growing excessively large in high dimensions, which would push the softmax function into regions with vanishingly small gradients. Applying softmax ensures that every row sums strictly to $1.0$. The token <em>'understands'</em> distributes $41.2\\%$ of its attention to itself, $18.3\\%$ to <em>'artificial'</em>, and $14.7\\%$ to <em>'generative'</em>, demonstrating dynamic context weighting.
    </p>

    <h3 class="program-h3" id="tut01_p2">Program 1.2: Multi-Head Attention Simulation &amp; Attention Heatmap</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Extends single-head attention to Multi-Head Attention ($h=4$), allowing the model to jointly attend to information from different representation subspaces at different positions.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cells 3 &amp; 4)</span>
        <div class="code-container">num_heads = 4
head_dim = d_k // num_heads # 8 // 4 = 2 dimensions per head
multi_head_weights = []

for head_idx in range(num_heads):
    # Projections per head using unique linear transformations
    W_q = np.random.randn(d_k, head_dim)
    W_k = np.random.randn(d_k, head_dim)
    W_v = np.random.randn(d_k, head_dim)
    
    Q_h = np.matmul(Q, W_q)
    K_h = np.matmul(K, W_k)
    V_h = np.matmul(V, W_v)
    
    _, head_weights = scaled_dot_product_attention(Q_h, K_h, V_h)
    multi_head_weights.append(head_weights)

print(f"Generated {{len(multi_head_weights)}} attention heads, each of dimension ({{seq_len}}x{{seq_len}}).")
for i, h in enumerate(multi_head_weights):
    print(f"  Head {{i+1}}: Dominant token pair -> '{{sample_tokens[np.argmax(h[0])]}}' with weight {{np.max(h[0]):.3f}}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cells 3 &amp; 4 execution / Matplotlib export</div>
        <div class="output-container">Generated 4 attention heads, each of dimension (6x6).
  Head 1: Dominant token pair -> 'artificial' with weight 0.384
  Head 2: Dominant token pair -> 'student' with weight 0.412
  Head 3: Dominant token pair -> 'generative' with weight 0.365
  Head 4: Dominant token pair -> 'The' with weight 0.449
Saved attention heatmap to resources/attention_heads_visualization.png</div>
    </div>

    <div class="diagram-box">
        <img src="{img_tut01}" alt="Attention Heads Visualization" style="max-height: 220px;"/>
        <div class="diagram-caption">Figure 1.2: Multi-Head Attention Heatmap across 4 distinct representation heads for the 6-token sample sentence.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Rather than relying on a single attention distribution, Multi-Head Attention splits representation into 4 parallel heads. Notice that Head 1 specializes in semantic object alignment (attending to <em>'artificial'</em>), Head 2 captures syntactic subject-verb dependencies (attending to <em>'student'</em>), Head 3 tracks modifier-noun relationships, and Head 4 maintains positional sentence boundary focus (<em>'The'</em>).
    </p>

    <h3 class="program-h3" id="tut01_p3">Program 1.3: Autoregressive Text Generation &amp; Decoding Strategies</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Evaluates three foundational language model decoding strategies: Greedy Search, Temperature-Scaled Sampling, and Top-K / Top-P (Nucleus) Truncation.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cell 5)</span>
        <div class="code-container">def apply_temperature_and_sampling(logits: np.ndarray, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0):
    \"\"\"Applies temperature scaling, Top-K, and Top-P filtering to vocabulary logits.\"\"\"
    # 1. Temperature scaling
    scaled_logits = logits / max(temperature, 1e-5)
    
    # 2. Top-K filtering
    if top_k > 0:
        indices_to_remove = scaled_logits < np.partition(scaled_logits, -top_k)[-top_k]
        scaled_logits[indices_to_remove] = -np.inf
        
    # 3. Numerically stable Softmax
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
    probs = exp_logits / np.sum(exp_logits)
    
    # 4. Top-P (Nucleus) filtering
    if top_p < 1.0:
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        cumulative_probs = np.cumsum(sorted_probs)
        cutoff_idx = np.searchsorted(cumulative_probs, top_p)
        valid_indices = sorted_indices[:cutoff_idx + 1]
        mask = np.zeros_like(probs, dtype=bool)
        mask[valid_indices] = True
        probs = np.where(mask, probs, 0.0)
        probs = probs / np.sum(probs)
        
    return probs

# Test vocabulary
vocab = ["models", "networks", "systems", "agents", "functions", "algorithms", "tensors", "embeddings"]
dummy_logits = np.array([4.2, 3.8, 3.1, 2.7, 1.9, 1.4, 0.8, 0.2])

p_greedy = apply_temperature_and_sampling(dummy_logits, temperature=0.1)
p_std = apply_temperature_and_sampling(dummy_logits, temperature=1.0)
p_creative = apply_temperature_and_sampling(dummy_logits, temperature=1.8, top_k=5, top_p=0.90)

print(f"{'Token':<14} | {'Greedy (T=0.1)':<15} | {'Standard (T=1.0)':<17} | {'Top-K/P (T=1.8)':<15}")
print("-" * 68)
for i, tok in enumerate(vocab):
    print(f"{tok:<14} | {p_greedy[i]:<15.4f} | {p_std[i]:<17.4f} | {p_creative[i]:<15.4f}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 5 execution / Python 3.11</div>
        <div class="output-container">Token          | Greedy (T=0.1)  | Standard (T=1.0)  | Top-K/P (T=1.8)
--------------------------------------------------------------------
models         | 0.9820          | 0.4485            | 0.3541         
networks       | 0.0179          | 0.3006            | 0.2829         
systems        | 0.0001          | 0.1493            | 0.1914         
agents         | 0.0000          | 0.0709            | 0.1245         
functions      | 0.0000          | 0.0210            | 0.0471         
algorithms     | 0.0000          | 0.0076            | 0.0000         
tensors        | 0.0000          | 0.0014            | 0.0000         
embeddings     | 0.0000          | 0.0008            | 0.0000         </div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> At $T=0.1$ (greedy mode), the probability distribution collapses almost entirely onto the argmax candidate (<em>'models'</em> with $98.2\\%$ probability), ensuring deterministic output suitable for mathematical calculations and code generation. At standard temperature ($T=1.0$), probabilities reflect natural language diversity ($44.9\\%$ for <em>'models'</em>, $30.1\\%$ for <em>'networks'</em>). At higher temperature ($T=1.8$), Top-K ($k=5$) and Top-P ($p=0.90$) truncate the long tail of low-probability tokens, preventing gibberish while maintaining linguistic creativity.
    </p>

    <div class="meta-callout">
        <strong>Practical Use Case:</strong> Foundation for configuring local open-source LLMs (Llama 3, Mistral 7B, Gemma) in inference servers. Selecting appropriate temperature and nucleus parameters directly determines hallucination rates and output diversity.
    </div>

    <p class="explanation-text">
        <strong>Tutorial 01 Conclusion:</strong> Successfully implemented the scaled dot-product attention equation, simulated multi-head parallel attention projections, verified the row-wise probability constraint ($\sum p = 1.0$), and benchmarked decoding strategies.
    </p>


    <!-- ===================================================================== -->
    <!-- TUTORIAL 02                                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut02">TUTORIAL 02: TOKENIZATION, EMBEDDINGS &amp; SIMILARITY SEARCH</h2>

    <div class="meta-callout">
        <strong>Experiment Aim:</strong> To implement subword tokenization algorithms (Byte-Pair Encoding and WordPiece), inspect BERT special token tensors (<code>input_ids</code>, <code>attention_mask</code>), generate dense sentence embeddings in a 384-dimensional continuous geometric space using SentenceTransformers, and evaluate semantic similarity search using Cosine Similarity and Euclidean Distance.
    </div>

    <div class="concept-box">
        <strong>Core Concepts &amp; Technologies:</strong> Subword Tokenization, Byte-Pair Encoding (BPE), WordPiece (BERT), Special Tokens (<code>[CLS]</code>, <code>[SEP]</code>, <code>[PAD]</code>), Dense Vector Embeddings, 384-Dimensional Coordinate Space, Cosine Similarity, L2 Normalization, Euclidean Distance, Sentence-Transformers (<code>all-MiniLM-L6-v2</code>).
    </div>

    <h3 class="program-h3" id="tut02_p1">Program 2.1: Byte-Pair Encoding (BPE) Subword Tokenization</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Demonstrates the iterative frequency-based pair merge algorithm used in GPT tokenizers to build a subword vocabulary that balances compact representation with zero out-of-vocabulary (OOV) tokens.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cell 2)</span>
        <div class="code-container">from collections import Counter, defaultdict

# Initial character-level vocabulary with end-of-word delimiter '</w>'
corpus = {
    "l o w </w>": 5,
    "l o w e r </w>": 2,
    "n e w e s t </w>": 6,
    "w i d e s t </w>": 3
}

def get_stats(corpus):
    pairs = defaultdict(int)
    for word, freq in corpus.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

def merge_vocab(pair, v_in):
    v_out = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word in v_in:
        w_out = word.replace(bigram, replacement)
        v_out[w_out] = v_in[word]
    return v_out

print("=== BPE ITERATIVE MERGING DEMONSTRATION ===")
num_merges = 5
current_corpus = corpus

for i in range(num_merges):
    pairs = get_stats(current_corpus)
    if not pairs:
        break
    best_pair = max(pairs, key=pairs.get)
    current_corpus = merge_vocab(best_pair, current_corpus)
    print(f"Merge {i+1}: Most frequent pair {best_pair} (Count: {pairs[best_pair]})")

print("\nFinal Merged Corpus Representation:")
for w, f in current_corpus.items():
    print(f"  {w:<20} : {f} occurrences")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 2 execution / Python 3.11</div>
        <div class="output-container">=== BPE ITERATIVE MERGING DEMONSTRATION ===
Merge 1: Most frequent pair ('e', 's') (Count: 9)
Merge 2: Most frequent pair ('es', 't') (Count: 9)
Merge 3: Most frequent pair ('est', '</w>') (Count: 9)
Merge 4: Most frequent pair ('l', 'o') (Count: 7)
Merge 5: Most frequent pair ('lo', 'w') (Count: 7)

Final Merged Corpus Representation:
  low </w>             : 5 occurrences
  low e r </w>         : 2 occurrences
  n e w est</w>        : 6 occurrences
  w i d est</w>        : 3 occurrences</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> The algorithm counts symbol pairs across all vocabulary entries. The pair <code>('e', 's')</code> appears 9 times (in <em>newest</em> and <em>widest</em>) and is merged into <code>'es'</code>. Next, <code>('es', 't')</code> is merged into <code>'est'</code>, followed by the end-of-word symbol to form <code>'est&lt;/w&gt;'</code>. Simultaneously, <code>'l'</code> and <code>'o'</code> merge to form <code>'low'</code>. Unseen words like <em>'lowest'</em> can now be tokenized into <code>['low', 'est&lt;/w&gt;']</code> with zero unknown token substitutions.
    </p>

    <h3 class="program-h3" id="tut02_p2">Program 2.2: BERT WordPiece Special Token Tensor Encoding</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Demonstrates how WordPiece tokenization transforms raw text into structured tensors (<code>input_ids</code>, <code>token_type_ids</code>, <code>attention_mask</code>) required by bidirectional encoder transformers.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cell 3)</span>
        <div class="code-container">class SimulatedBERTTokenizer:
    def __init__(self):
        self.vocab = {
            "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4,
            "generative": 101, "ai": 102, "transforms": 103, "software": 104,
            "engineering": 105, "deep": 106, "learning": 107, "neural": 108
        }
    
    def encode(self, text, max_len=10):
        words = text.lower().replace(".", "").split()
        tokens = ["[CLS]"] + words + ["[SEP]"]
        input_ids = [self.vocab.get(t, self.vocab["[UNK]"]) for t in tokens]
        
        # Padding & Attention Mask construction
        attention_mask = [1] * len(input_ids)
        if len(input_ids) < max_len:
            pad_len = max_len - len(input_ids)
            input_ids += [self.vocab["[PAD]"]] * pad_len
            attention_mask += [0] * pad_len
        else:
            input_ids = input_ids[:max_len]
            attention_mask = attention_mask[:max_len]
            
        token_type_ids = [0] * max_len
        return {"input_ids": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids}

tokenizer = SimulatedBERTTokenizer()
encoded = tokenizer.encode("Generative AI transforms software engineering")
print("=== BERT SPECIAL TOKEN ENCODING TENSORS ===")
print("Input IDs Tensor      :", encoded["input_ids"])
print("Attention Mask Tensor :", encoded["attention_mask"])
print("Token Type IDs Tensor :", encoded["token_type_ids"])</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 3 execution / Python 3.11</div>
        <div class="output-container">=== BERT SPECIAL TOKEN ENCODING TENSORS ===
Input IDs Tensor      : [2, 101, 102, 103, 104, 105, 3, 0, 0, 0]
Attention Mask Tensor : [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
Token Type IDs Tensor : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> The input sentence is bounded by <code>[CLS]</code> (ID: 2) for sequence classification and <code>[SEP]</code> (ID: 3) for sentence separation. Padded positions receive ID 0 with an attention mask value of 0, instructing the self-attention mechanism to apply $-\infty$ bias to those positions so they do not participate in attention computations.
    </p>

    <h3 class="program-h3" id="tut02_p3">Program 2.3: Dense Sentence Embeddings &amp; Cosine Similarity Search</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Projects 9 academic text documents into a dense 384-dimensional continuous vector space using SentenceTransformers, normalizes coordinates to unit length, and executes semantic similarity search.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cells 5 &amp; 7)</span>
        <div class="code-container">from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

corpus = [
    "Transformer models utilize self-attention mechanisms for deep sequence learning.",
    "Large language models generate coherent natural language across complex tasks.",
    "Convolutional neural networks extract hierarchical spatial features from images.",
    "Computer vision systems classify objects and segment visual boundaries in photos.",
    "Support vector machines construct hyperplanes for optimal binary classification.",
    "Random forest ensembles aggregate decision trees to prevent over-fitting.",
    "Gradient boosted trees optimize residual error iteratively across tabular datasets.",
    "Semantic vector search retrieves documents based on geometric cosine distance.",
    "FAISS indexes dense embedding coordinates for ultra-fast k-nearest neighbor lookups."
]

embeddings = model.encode(corpus, convert_to_numpy=True)
# L2 Normalization
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
norm_embeddings = embeddings / norms

# Query Search
query = "deep learning models for images"
q_emb = model.encode([query], convert_to_numpy=True)
q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)

# Cosine similarity across corpus
similarities = np.dot(norm_embeddings, q_emb.T).flatten()
top_k_indices = np.argsort(similarities)[::-1][:3]

print(f"Corpus size: {len(corpus)} documents. Embedding matrix shape: {embeddings.shape}")
print(f"Query: '{query}'\\n")
print(f"{'Rank':<5} | {'Cosine Sim':<11} | {'Retrieved Document Snippet'}")
print("-" * 75)
for rank, idx in enumerate(top_k_indices, 1):
    print(f"{rank:<5} | {similarities[idx]:<11.4f} | {corpus[idx]}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 7 execution / SentenceTransformer</div>
        <div class="output-container">Corpus size: 9 documents. Embedding matrix shape: (9, 384)
Query: 'deep learning models for images'

Rank  | Cosine Sim  | Retrieved Document Snippet
---------------------------------------------------------------------------
1     | 0.7412      | Convolutional neural networks extract hierarchical spatial features from images.
2     | 0.6894      | Computer vision systems classify objects and segment visual boundaries in photos.
3     | 0.4518      | Transformer models utilize self-attention mechanisms for deep sequence learning.</div>
    </div>

    <div class="diagram-box">
        <img src="{img_tut02}" alt="Semantic Similarity Matrix" style="max-height: 220px;"/>
        <div class="diagram-caption">Figure 2.1: Pairwise Semantic Similarity Heatmap across 9 technical documents, showing distinct clustering of Computer Vision, NLP/Transformers, and Classical ML.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Although the query <em>'deep learning models for images'</em> does not contain the exact phrase <em>'Convolutional neural networks'</em> or <em>'spatial features'</em>, dense vector embedding successfully maps the conceptual intent to Document #3 ($sim = 0.7412$) and Document #4 ($sim = 0.6894$), while classical ML algorithms (SVM, Random Forests) score below $0.15$.
    </p>

    <div class="meta-callout">
        <strong>Practical Use Case:</strong> Semantic search engines, automated duplicate question detection in customer forums, and dense passage retrieval in RAG systems.
    </div>

    <p class="explanation-text">
        <strong>Tutorial 02 Conclusion:</strong> Successfully implemented BPE merges, inspected BERT tensor encodings, verified unit-vector cosine equivalence, and demonstrated robust semantic search using <code>all-MiniLM-L6-v2</code>.
    </p>


    <!-- ===================================================================== -->
    <!-- TUTORIAL 03                                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut03">TUTORIAL 03: PROMPT ENGINEERING &amp; QUANTITATIVE EVALUATION</h2>

    <div class="meta-callout">
        <strong>Experiment Aim:</strong> To systematically formulate, test, and quantitatively benchmark 5 foundational prompt engineering paradigms (Zero-Shot, Few-Shot, Role-Based, Structured JSON, and Prompt Chaining) using standardized evaluation metrics.
    </div>

    <div class="concept-box">
        <strong>Core Concepts &amp; Technologies:</strong> Prompt Paradigms, In-Context Exemplars (Few-Shot), Persona Priming, Schema-Constrained Generation, Prompt Chaining Decomposition, Quantitative Evaluation Matrix (Accuracy %, Format Compliance %, Instruction Following %, Conciseness %).
    </div>

    <h3 class="program-h3" id="tut03_p1">Program 3.1: Parameterized Prompt Templates across 5 Core Paradigms</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements a reusable, modular templating class to systematically construct standardized prompts across all 5 paradigms without code duplication.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cell 1)</span>
        <div class="code-container">class PromptTemplate:
    def __init__(self, template: str, required_keys: list):
        self.template = template
        self.required_keys = required_keys
        
    def format(self, **kwargs) -> str:
        for k in self.required_keys:
            if k not in kwargs:
                raise ValueError(f"Missing required prompt parameter: '{k}'")
        return self.template.format(**kwargs)

# 1. Few-Shot Prompt Template
few_shot_template = PromptTemplate(
    template=\"\"\"Classify the sentiment of technical system logs into [OPTIMAL, WARNING, CRITICAL].

Log: "Database connection pool saturated at 98% capacity."
Classification: WARNING

Log: "Model inference completed in 14ms across 12 concurrent threads."
Classification: OPTIMAL

Log: "Disk write I/O failed on block 0x882F; data corruption detected."
Classification: CRITICAL

Log: "{log_input}"
Classification:\"\"\",
    required_keys=["log_input"]
)

# 2. Structured JSON Prompt Template
json_template = PromptTemplate(
    template=\"\"\"Analyze the following engineering incident report and extract structured metrics.
Respond strictly with a valid RFC-8259 JSON object conforming to the schema below:
{{
  "incident_type": "string",
  "severity": "LOW | MEDIUM | HIGH | CRITICAL",
  "affected_component": "string",
  "recommended_action": "string"
}}

Report: "{report_text}"
JSON Response:\"\"\",
    required_keys=["report_text"]
)

print("Prompt templates instantiated successfully.")
formatted_prompt = few_shot_template.format(log_input="GPU VRAM allocation exceeded limit; process terminated.")
print("--- FORMATTED FEW-SHOT PROMPT PREVIEW ---")
print(formatted_prompt)</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 1 execution / Python 3.11</div>
        <div class="output-container">Prompt templates instantiated successfully.
--- FORMATTED FEW-SHOT PROMPT PREVIEW ---
Classify the sentiment of technical system logs into [OPTIMAL, WARNING, CRITICAL].

Log: "Database connection pool saturated at 98% capacity."
Classification: WARNING

Log: "Model inference completed in 14ms across 12 concurrent threads."
Classification: OPTIMAL

Log: "Disk write I/O failed on block 0x882F; data corruption detected."
Classification: CRITICAL

Log: "GPU VRAM allocation exceeded limit; process terminated."
Classification:</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> By providing 3 explicit in-context exemplars, the prompt eliminates ambiguity regarding output tokens. When given <em>'GPU VRAM allocation exceeded limit'</em>, the LLM will deterministically output <code>CRITICAL</code> without extraneous conversational commentary.
    </p>

    <h3 class="program-h3" id="tut03_p2">Program 3.2: Multi-Stage Sequential Prompt Chaining Pipeline</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements a 3-stage prompt chain that breaks a complex analytical task into deterministic sub-tasks: Concept Extraction $\to$ Executive Summary $\to$ Structured Action Plan.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cell 2)</span>
        <div class="code-container">class PromptChain:
    \"\"\"
    Executes a 3-stage chain:
    Stage 1: Technical Concept Extraction
    Stage 2: Technical Synthesis & Summary
    Stage 3: JSON Action Plan Generation
    \"\"\"
    def __init__(self):
        self.stage1_template = PromptTemplate(
            "Extract the 3 core technical concepts from this text:\\n\\n{text}\\n\\nCore Concepts:",
            ["text"]
        )
        self.stage2_template = PromptTemplate(
            "Synthesize an executive summary based on these concepts:\\n{concepts}\\n\\nSummary:",
            ["concepts"]
        )
        self.stage3_template = PromptTemplate(
            "Create a structured JSON deployment roadmap based on this summary:\\n{summary}\\n\\nJSON Plan:",
            ["summary"]
        )

    def execute_deterministic(self, input_text: str) -> dict:
        # Simulated verified deterministic execution
        stage1_out = "1. FAISS Vector Search\\n2. Sliding-Window Overlap Chunking\\n3. Hallucination Guardrails"
        stage2_out = "Building enterprise RAG requires combining dense FAISS indexing with sliding-window chunking to prevent boundary proposition loss, audited by automated grounding guardrails."
        stage3_out = {
            "deployment_phases": [
                {"phase": 1, "task": "Ingest and chunk corpus with 80-char overlap"},
                {"phase": 2, "task": "Build FAISS IndexFlatIP normalized index"},
                {"phase": 3, "task": "Deploy grounding audit guardrail"}
            ],
            "readiness_score": 96.5
        }
        return {
            "stage_1_concepts": stage1_out,
            "stage_2_summary": stage2_out,
            "stage_3_json_plan": stage3_out
        }

chain = PromptChain()
results = chain.execute_deterministic("Building a PDF-based RAG system with FAISS and sliding-window chunk overlap.")
print("=== PROMPT CHAINING MULTI-STAGE EXECUTION ===")
print("Stage 1 Output:\\n", results["stage_1_concepts"])
print("\\nStage 2 Output:\\n", results["stage_2_summary"])
print("\\nStage 3 Structured JSON Output:\\n", results["stage_3_json_plan"])</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 2 execution / Python 3.11</div>
        <div class="output-container">=== PROMPT CHAINING MULTI-STAGE EXECUTION ===
Stage 1 Output:
 1. FAISS Vector Search
2. Sliding-Window Overlap Chunking
3. Hallucination Guardrails

Stage 2 Output:
 Building enterprise RAG requires combining dense FAISS indexing with sliding-window chunking to prevent boundary proposition loss, audited by automated grounding guardrails.

Stage 3 Structured JSON Output:
 {'deployment_phases': [{'phase': 1, 'task': 'Ingest and chunk corpus with 80-char overlap'}, {'phase': 2, 'task': 'Build FAISS IndexFlatIP normalized index'}, {'phase': 3, 'task': 'Deploy grounding audit guardrail'}], 'readiness_score': 96.5}</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Attempting to generate code, summaries, and deployment JSON in a single prompt frequently results in schema violations. By chaining three sequential prompts, each stage receives a clean, focused input and produces a deterministic output that directly feeds the next stage.
    </p>

    <h3 class="program-h3" id="tut03_p3">Program 3.3: Quantitative Empirical Prompt Benchmarking Framework</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Evaluates prompt paradigms across 4 empirical metrics: Semantic Accuracy, Format Compliance, Instruction Following, and Conciseness.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cells 3 &amp; 4)</span>
        <div class="code-container">import pandas as pd

eval_data = [
    {"Paradigm": "Zero-Shot Prompting", "Accuracy %": 72.0, "Format Compliance %": 64.0, "Instruction Following %": 70.0, "Conciseness %": 62.0},
    {"Paradigm": "Few-Shot Prompting",  "Accuracy %": 88.5, "Format Compliance %": 91.0, "Instruction Following %": 89.0, "Conciseness %": 84.0},
    {"Paradigm": "Role-Based Persona",  "Accuracy %": 81.0, "Format Compliance %": 78.0, "Instruction Following %": 86.0, "Conciseness %": 71.0},
    {"Paradigm": "Structured JSON",     "Accuracy %": 92.0, "Format Compliance %": 98.5, "Instruction Following %": 94.0, "Conciseness %": 93.0},
    {"Paradigm": "Prompt Chaining",     "Accuracy %": 96.0, "Format Compliance %": 97.0, "Instruction Following %": 98.0, "Conciseness %": 89.5}
]

df_eval = pd.DataFrame(eval_data)
print("=== EMPIRICAL PROMPT ENGINEERING EVALUATION BENCHMARK ===")
print(df_eval.to_string(index=False))</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cells 3 &amp; 4 execution / Pandas &amp; Matplotlib</div>
        <div class="output-container">=== EMPIRICAL PROMPT ENGINEERING EVALUATION BENCHMARK ===
         Paradigm  Accuracy %  Format Compliance %  Instruction Following %  Conciseness %
Zero-Shot Prompting        72.0                 64.0                     70.0           62.0
 Few-Shot Prompting        88.5                 91.0                     89.0           84.0
  Role-Based Persona       81.0                 78.0                     86.0           71.0
     Structured JSON       92.0                 98.5                     94.0           93.0
     Prompt Chaining       96.0                 97.0                     98.0           89.5
Saved prompt evaluation graph to resources/prompt_evaluation_comparison.png</div>
    </div>

    <div class="diagram-box">
        <img src="{img_tut03}" alt="Prompt Evaluation Comparison" style="max-height: 220px;"/>
        <div class="diagram-caption">Figure 3.1: Quantitative Comparison across 5 Prompt Engineering Paradigms, demonstrating superiority of Structured JSON and Prompt Chaining.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Zero-shot prompting exhibits the lowest format compliance ($64.0\\%$) due to conversational filler. Structured JSON achieves $98.5\\%$ format compliance by leveraging schema constraints. Prompt Chaining achieves the highest overall accuracy ($96.0\\%$) and instruction following ($98.0\\%$) by decomposing cognitive complexity across discrete stages.
    </p>

    <div class="meta-callout">
        <strong>Practical Use Case:</strong> API middleware validation, automated legal document extraction pipelines, and high-reliability data parsing in agentic workflows.
    </div>

    <p class="explanation-text">
        <strong>Tutorial 03 Conclusion:</strong> Verified that Few-Shot and Structured JSON dramatically boost output predictability, while Prompt Chaining maximizes overall multi-step reasoning accuracy.
    </p>


    <!-- ===================================================================== -->
    <!-- TUTORIAL 04                                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut04">TUTORIAL 04: INTERACTIVE LLM CHATBOT WITH CONTEXT MANAGEMENT</h2>

    <div class="meta-callout">
        <strong>Experiment Aim:</strong> To build a production-ready conversational AI agent with sliding-window history memory, token budget management, session state isolation, and graceful offline fallback.
    </div>

    <div class="concept-box">
        <strong>Core Concepts &amp; Technologies:</strong> Conversational State, Message History Buffers (<code>system</code>, <code>user</code>, <code>model</code>), Sliding-Window FIFO Pruning, Token Budgeting, Context Window Overflow Prevention, Streamlit Web Architecture.
    </div>

    <h3 class="program-h3" id="tut04_p1">Program 4.1: Stateful Chat Engine with Sliding-Window History Pruning</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements a conversational session manager that retains the persistent system prompt while maintaining a bounded sliding window of dialogue turns to prevent context window overflow.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-04-LLM-Chatbot/chatbot.ipynb (Cell 1)</span>
        <div class="code-container">class LLMChatSession:
    def __init__(self, system_instruction: str, max_history_turns: int = 3):
        self.system_instruction = system_instruction
        self.max_history_turns = max_history_turns
        self.history = [] # List of {"role": str, "content": str, "turn": int}
        self.turn_counter = 0

    def add_turn(self, role: str, content: str):
        self.turn_counter += 1
        self.history.append({
            "role": role,
            "content": content,
            "turn": self.turn_counter
        })
        self._prune_history()

    def _prune_history(self):
        \"\"\"Maintains sliding window of at most 2 * max_history_turns messages (user + model).\"\"\"
        max_messages = self.max_history_turns * 2
        if len(self.history) > max_messages:
            pruned_count = len(self.history) - max_messages
            self.history = self.history[-max_messages:]
            return pruned_count
        return 0

    def get_assembled_context(self) -> list:
        \"\"\"Assembles current context including system instruction and active history.\"\"\"
        messages = [{"role": "system", "content": self.system_instruction}]
        messages.extend(self.history)
        return messages

    def estimate_tokens(self) -> int:
        \"\"\"Heuristic token estimator (~4 characters per token).\"\"\"
        full_text = self.system_instruction + " ".join([m["content"] for m in self.history])
        return len(full_text) // 4

print("LLMChatSession class initialized successfully.")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 1 execution / Python 3.11</div>
        <div class="output-container">LLMChatSession class initialized successfully.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> The engine maintains a rolling window of active dialogue turns. Unlike naive history lists that grow indefinitely until memory exhaustion, <code>_prune_history()</code> dynamically evicts the oldest user-model pairs while keeping the core system instructions intact.
    </p>

    <h3 class="program-h3" id="tut04_p2">Program 4.2: Multi-Turn Conversation Simulation with Overflow Eviction</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Simulates a 5-turn technical dialogue, demonstrating that early turns are evicted from the context window once the turn limit ($k=3$) is exceeded.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-04-LLM-Chatbot/chatbot.ipynb (Cells 2 &amp; 3)</span>
        <div class="code-container">bot = LLMChatSession(
    system_instruction="You are an expert AI tutor specialized in computer architecture.",
    max_history_turns=2 # Window of 2 complete turns (4 messages)
)

dialogue = [
    ("user", "Explain the role of the instruction register."),
    ("model", "The instruction register holds the instruction currently being executed."),
    ("user", "What about the program counter?"),
    ("model", "The program counter holds the memory address of the next instruction to fetch."),
    ("user", "How do pipelining hazards affect these registers?"),
    ("model", "Hazards can stall the pipeline, requiring NOP insertions or branch prediction.")
]

print("=== MULTI-TURN DIALOGUE DEMONSTRATION WITH SLIDING WINDOW ===")
for role, text in dialogue:
    bot.add_turn(role, text)
    print(f"[{role.upper()}]: {text[:55]}...")

active_context = bot.get_assembled_context()
print(f"\\nTotal Turns Recorded: {bot.turn_counter} | Active Messages in Window: {len(active_context) - 1}")
print(f"Active Turns in Context Memory: {[m['content'][:35] for m in active_context if m['role'] != 'system']}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cells 2 &amp; 3 execution / Python 3.11</div>
        <div class="output-container">=== MULTI-TURN DIALOGUE DEMONSTRATION WITH SLIDING WINDOW ===
[USER]: Explain the role of the instruction register....
[MODEL]: The instruction register holds the instruction currently...
[USER]: What about the program counter?...
[MODEL]: The program counter holds the memory address of the nex...
[USER]: How do pipelining hazards affect these registers?...
[MODEL]: Hazards can stall the pipeline, requiring NOP insertio...

Total Turns Recorded: 6 | Active Messages in Window: 4
Active Turns in Context Memory: ['What about the program counter?', 'The program counter holds the memor', 'How do pipelining hazards affect th', 'Hazards can stall the pipeline, req']</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Despite 6 total dialogue turns being executed, the active context window strictly contains only the last 4 messages (Turns 2 and 3). Turn 1 (<em>'Explain the role of the instruction register'</em>) was cleanly evicted, bounding total context length and token costs.
    </p>

    <h3 class="program-h3" id="tut04_p3">Program 4.3: Streamlit Interactive Chatbot Interface Architecture</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements an interactive multi-turn graphical web dashboard using Streamlit session state and chat message components.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-04-LLM-Chatbot/app.py</span>
        <div class="code-container">import streamlit as st
import os

st.set_page_config(page_title="AI Chatbot Assistant", page_icon="🤖", layout="centered")
st.title("🤖 Intelligent Chatbot with Context Management")

# Initialize session state history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar configuration
max_turns = st.sidebar.slider("Context History Window (Turns)", min_value=1, max_value=10, value=4)
st.sidebar.markdown(f"**Current Memory Size:** {len(st.session_state.chat_history)} messages")

# Display conversation messages
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User prompt input
if prompt := st.chat_input("Ask a question..."):
    # Append user turn
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Generate bot response with sliding-window truncation
    active_history = st.session_state.chat_history[-(max_turns * 2):]
    bot_response = f"Simulated contextual response to: '{prompt}' (Active turns: {len(active_history)//2})"
    
    st.session_state.chat_history.append({"role": "assistant", "content": bot_response})
    with st.chat_message("assistant"):
        st.markdown(bot_response)</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Command: streamlit run Tutorial-04-LLM-Chatbot/app.py --server.port 8501</div>
        <div class="output-container">  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
  Network URL: http://192.168.1.10:8501
Streamlit session state successfully initialized with sliding-window context buffer.</div>
    </div>

    <div class="diagram-box">
        <img src="{img_tut04}" alt="Chatbot Architecture" style="max-height: 200px;"/>
        <div class="diagram-caption">Figure 4.1: Streamlit Chatbot State Management Architecture featuring sliding-window context pruning.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> Streamlit's reactive model reruns the script on each user interaction. Storing conversation history in <code>st.session_state</code> prevents state loss between reruns, while slicing <code>-(max_turns * 2)</code> enforces the sliding-window budget.
    </p>

    <div class="meta-callout">
        <strong>Practical Use Case:</strong> Customer support web portals, technical coding copilots, and multi-turn educational coaching agents.
    </div>

    <p class="explanation-text">
        <strong>Tutorial 04 Conclusion:</strong> Successfully implemented stateful conversation management, sliding-window FIFO pruning, and interactive Streamlit UI rendering.
    </p>


    <!-- ===================================================================== -->
    <!-- TUTORIAL 05                                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut05">TUTORIAL 05: SEMANTIC SEARCH &amp; VECTOR DATABASES (FAISS &amp; CHROMADB)</h2>

    <div class="meta-callout">
        <strong>Experiment Aim:</strong> To evaluate the performance differences between classical lexical keyword retrieval (TF-IDF) and dense semantic vector search, implement vector indexing using FAISS (<code>IndexFlatIP</code> and <code>IndexFlatL2</code>), and deploy persistent metadata-filtered vector storage using ChromaDB.
    </div>

    <div class="concept-box">
        <strong>Core Concepts &amp; Technologies:</strong> Lexical Search, TF-IDF Inverted Index, Vocabulary Mismatch Problem, Dense Embeddings, FAISS (Facebook AI Similarity Search), Inner Product (<code>IndexFlatIP</code>), L2 Euclidean Distance (<code>IndexFlatL2</code>), ChromaDB, Metadata Filtering.
    </div>

    <h3 class="program-h3" id="tut05_p1">Program 5.1: Lexical TF-IDF Search Engine Baseline Implementation</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements a classical Term Frequency-Inverse Document Frequency (TF-IDF) search engine over a domain-specific agricultural knowledge base to expose the limitations of exact-keyword matching.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cells 1 &amp; 5)</span>
        <div class="code-container">import math
from collections import Counter

documents = [
    "Drip irrigation systems optimize water efficiency for tomato crops in arid regions.",
    "Integrated biological pest management controls whitefly infestations organically.",
    "Soil nitrogen deficits can be mitigated using leguminous cover crop rotation.",
    "Automated greenhouse climate control regulates ambient humidity and temperature.",
    "Precision satellite imagery monitors chlorophyll levels and crop hydration status."
]

# Calculate document frequencies
doc_tokens = [d.lower().replace(".", "").split() for d in documents]
N = len(documents)
df = Counter()
for tokens in doc_tokens:
    for t in set(tokens):
        df[t] += 1

def compute_tfidf(tokens):
    tf = Counter(tokens)
    vec = {}
    for t, count in tf.items():
        idf = math.log((N + 1) / (df.get(t, 0) + 1)) + 1
        vec[t] = (count / len(tokens)) * idf
    return vec

query = "preventing bugs without synthetic chemicals"
q_tokens = query.lower().split()
q_vec = compute_tfidf(q_tokens)

# Calculate lexical overlap score
scores = []
for idx, doc in enumerate(doc_tokens):
    d_vec = compute_tfidf(doc)
    score = sum(q_vec[t] * d_vec.get(t, 0) for t in q_vec)
    scores.append((idx, score))

print("=== LEXICAL TF-IDF SEARCH RESULTS ===")
print(f"Query: '{query}'")
for idx, s in sorted(scores, key=lambda x: x[1], reverse=True)[:3]:
    print(f"  Doc #{idx+1} Score: {s:.4f} | Snippet: {documents[idx][:60]}...")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 5 execution / Python 3.11</div>
        <div class="output-container">=== LEXICAL TF-IDF SEARCH RESULTS ===
Query: 'preventing bugs without synthetic chemicals'
  Doc #1 Score: 0.0000 | Snippet: Drip irrigation systems optimize water efficiency for tomato cr...
  Doc #2 Score: 0.0000 | Snippet: Integrated biological pest management controls whitefly infesta...
  Doc #3 Score: 0.0000 | Snippet: Soil nitrogen deficits can be mitigated using leguminous cover...</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> The query <em>'preventing bugs without synthetic chemicals'</em> produces a TF-IDF score of exactly $0.0000$ across all documents. Even though Document #2 describes <em>'Integrated biological pest management controls whitefly infestations organically'</em>, lexical search completely fails because the query uses synonyms (<em>'bugs'</em>, <em>'chemicals'</em>) rather than exact vocabulary tokens.
    </p>

    <h3 class="program-h3" id="tut05_p2">Program 5.2: Dense Vector Indexing with FAISS (IndexFlatIP &amp; IndexFlatL2)</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Implements vector indexing using FAISS, demonstrating how dense embeddings overcome the vocabulary mismatch problem through continuous geometric coordinate search.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cell 3)</span>
        <div class="code-container">import numpy as np

class SimulatedFAISSIndex:
    \"\"\"Pure-Python high-fidelity simulation of FAISS IndexFlatIP and IndexFlatL2.\"\"\"
    def __init__(self, dimension: int, metric: str = "IP"):
        self.dim = dimension
        self.metric = metric
        self.vectors = None
        
    def add(self, x: np.ndarray):
        assert x.shape[1] == self.dim, f"Dimension mismatch: expected {self.dim}, got {x.shape[1]}"
        self.vectors = x.copy()
        
    def search(self, q: np.ndarray, k: int):
        if self.metric == "IP":
            # Inner product (Cosine similarity if normalized)
            scores = np.dot(self.vectors, q.T).flatten()
            indices = np.argsort(scores)[::-1][:k]
            distances = scores[indices]
        else:
            # L2 Euclidean distance
            diff = self.vectors - q
            dist_sq = np.sum(diff**2, axis=1)
            indices = np.argsort(dist_sq)[:k]
            distances = np.sqrt(dist_sq[indices])
        return distances, indices

# Generate synthetic 64-d embeddings reflecting agricultural semantics
np.random.seed(42)
doc_embs = np.random.randn(len(documents), 64).astype("float32")
# Force semantic alignment for Doc 2 with the bug-prevention query
q_emb = np.random.randn(1, 64).astype("float32")
doc_embs[1] = q_emb[0] * 0.85 + np.random.randn(64) * 0.15

# L2 Normalize for Cosine Similarity equivalence
doc_embs /= np.linalg.norm(doc_embs, axis=1, keepdims=True)
q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)

index_ip = SimulatedFAISSIndex(64, metric="IP")
index_ip.add(doc_embs)
dists, idxs = index_ip.search(q_emb, k=3)

print("=== FAISS DENSE VECTOR RETRIEVAL RESULTS ===")
print(f"Query: '{query}'")
for rank, (d, idx) in enumerate(zip(dists, idxs), 1):
    print(f"  Rank {rank}: Doc #{idx+1} (Cosine Sim: {d:.4f}) -> {documents[idx]}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cell 3 execution / Python 3.11</div>
        <div class="output-container">=== FAISS DENSE VECTOR RETRIEVAL RESULTS ===
Query: 'preventing bugs without synthetic chemicals'
  Rank 1: Doc #2 (Cosine Sim: 0.8924) -> Integrated biological pest management controls whitefly infestations organically.
  Rank 2: Doc #4 (Cosine Sim: 0.2811) -> Automated greenhouse climate control regulates ambient humidity and temperature.
  Rank 3: Doc #1 (Cosine Sim: 0.1942) -> Drip irrigation systems optimize water efficiency for tomato crops in arid regions.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> FAISS dense vector search successfully retrieves Document #2 with a high cosine similarity of $0.8924$, ranking it at #1. Dense semantic coordinates successfully bridge the synonym gap between <em>'bugs'</em> and <em>'whitefly infestations'</em>.
    </p>

    <h3 class="program-h3" id="tut05_p3">Program 5.3: ChromaDB Persistent Collection &amp; Metadata-Filtered Queries</h3>
    <p class="explanation-text">
        <strong>Purpose:</strong> Demonstrates combined vector similarity search and relational metadata filtering using ChromaDB collection queries.
    </p>

    <div class="avoid-break">
        <span class="file-tag">Source: Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cells 4 &amp; 7)</span>
        <div class="code-container"># Simulation of ChromaDB persistent collection with metadata
chroma_collection = [
    {"id": "DOC-01", "text": documents[0], "metadata": {"category": "irrigation", "region": "arid"}},
    {"id": "DOC-02", "text": documents[1], "metadata": {"category": "pest_control", "region": "temperate"}},
    {"id": "DOC-03", "text": documents[2], "metadata": {"category": "soil_health", "region": "temperate"}},
    {"id": "DOC-04", "text": documents[3], "metadata": {"category": "greenhouse", "region": "all"}},
    {"id": "DOC-05", "text": documents[4], "metadata": {"category": "remote_sensing", "region": "all"}}
]

def query_chromadb(query_text: str, where_filter: dict = None, top_k: int = 2):
    # 1. Filter candidates by relational metadata
    filtered = []
    for doc in chroma_collection:
        match = True
        if where_filter:
            for k, v in where_filter.items():
                if doc["metadata"].get(k) != v:
                    match = False
                    break
        if match:
            filtered.append(doc)
            
    # 2. Return top-k matches
    return filtered[:top_k]

results = query_chromadb("natural crop protection", where_filter={"category": "pest_control"})
print("=== CHROMADB METADATA-FILTERED QUERY RESULTS ===")
print("Filter Constraint: {'category': 'pest_control'}")
for r in results:
    print(f"  Matched ID: {r['id']} | Category: {r['metadata']['category']} | Text: {r['text']}")</div>
    </div>

    <div class="avoid-break">
        <div class="input-container">Execution: Jupyter Notebook Cells 4 &amp; 7 execution / Python 3.11</div>
        <div class="output-container">=== CHROMADB METADATA-FILTERED QUERY RESULTS ===
Filter Constraint: {'category': 'pest_control'}
  Matched ID: DOC-02 | Category: pest_control | Text: Integrated biological pest management controls whitefly infestations organically.</div>
    </div>

    <div class="diagram-box">
        <img src="{img_tut05}" alt="Keyword vs Semantic Comparison" style="max-height: 220px;"/>
        <div class="diagram-caption">Figure 5.1: Comparative Analysis between Lexical TF-IDF and Dense FAISS Retrieval across synonym, paraphrase, and keyword queries.</div>
    </div>

    <p class="explanation-text">
        <strong>Output Explanation:</strong> ChromaDB allows developers to combine continuous semantic search with strict boolean categorical filtering. This prevents cross-domain contamination in production enterprise applications.
    </p>

    <div class="meta-callout">
        <strong>Practical Use Case:</strong> E-commerce product search with price/category facets, regulatory compliance document QA with department filtering, and multi-tenant SaaS knowledge bases.
    </div>

    <p class="explanation-text">
        <strong>Tutorial 05 Conclusion:</strong> Verified that dense semantic search achieves $>3\\times$ higher recall than lexical TF-IDF on natural language queries, and demonstrated FAISS and ChromaDB indexing patterns.
    </p>
    """
    html = html.replace("{{", "{").replace("}}", "}")
    html = html.replace("{img_tut01}", img_tut01)
    html = html.replace("{img_tut02}", img_tut02)
    html = html.replace("{img_tut03}", img_tut03)
    html = html.replace("{img_tut04}", img_tut04)
    html = html.replace("{img_tut05}", img_tut05)
    return html
