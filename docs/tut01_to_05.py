import os
import base64


def get_base64_image(rel_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base_dir, rel_path)
    if os.path.exists(full_path):
        with open(full_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return ""


def get_tut01_to_05_html():
    img_t1 = get_base64_image("Tutorial-01-Open-Source-LLMs/resources/attention_heads_visualization.png")
    img_t2 = get_base64_image("Tutorial-02-Tokenization-Embeddings/resources/semantic_similarity_matrix.png")
    img_t3 = get_base64_image("Tutorial-03-Prompt-Engineering/resources/prompt_evaluation_comparison.png")
    img_t4 = get_base64_image("Tutorial-04-LLM-Chatbot/resources/chatbot_architecture.png")
    img_t5 = get_base64_image("Tutorial-05-Semantic-Search-FAISS/resources/keyword_vs_semantic_comparison.png")

    html = []

    # =========================================================================
    # TUTORIAL 01: OPEN-SOURCE LLMs, TRANSFORMERS & ATTENTION VISUALIZATION
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut01">TUTORIAL 01: OPEN-SOURCE LLMs, TRANSFORMERS &amp; ATTENTION VISUALIZATION</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-01-Open-Source-LLMs/</code> &nbsp;|&nbsp;
        <strong>Primary Artifact:</strong> <code>tutorial_01.ipynb</code> &nbsp;|&nbsp;
        <strong>Models:</strong> Pretrained Hugging Face <code>distilgpt2</code> (Causal LM) + First-Principles NumPy
    </div>

    <div class="concept-box">
        <strong>Theoretical Principle:</strong> Autoregressive causal decoders compute multi-head self-attention via
        <code>Attention(Q, K, V) = softmax((Q K<sup>T</sup>) / &radic;d<sub>k</sub> + M<sub>causal</sub>) V</code>,
        where the upper-triangular mask <code>M<sub>causal</sub> = -&infin;</code> (approximated as <code>-10<sup>9</sup></code>)
        prevents future token leakage and preserves causal probability row sums equal to <code>1.0</code>.
    </div>

    <h3 class="program-h3" id="tut01_p1">Program 1.1: Pretrained Transformer Inference (distilgpt2)</h3>
    <p class="explanation-text">Loads the open-source 6-layer, 12-head <code>distilgpt2</code> causal Transformer with <code>attn_implementation="eager"</code>, tokenizes an input sentence into BPE tokens, and captures both logits and attention weight tensors from a real PyTorch forward pass.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cell 5)</span>
        <div class="code-container">MODEL_ID = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager")
model.eval()

sample_text = "The animal didn't cross the street because it was tired"
inputs = tokenizer(sample_text, return_tensors="pt")
input_tokens = [tokenizer.decode([tid]).strip() or repr(tokenizer.decode([tid])) for tid in inputs["input_ids"][0]]

with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)</div>
        <div class="input-container">Input Sequence: "The animal didn't cross the street because it was tired"</div>
        <div class="output-container">Model Loaded        : distilgpt2
Architecture        : gpt2 | Layers: 6 | Heads/Layer: 12
Hidden Size (d_mod) : 768 | Vocab Size: 50257
Input Text          : "The animal didn't cross the street because it was tired"
Tokenized (11 tokens): ['The', 'animal', 'didn', "'t", 'cross', 'the', 'street', 'because', 'it', 'was', 'tired']
Logits Tensor Shape : (1, 11, 50257)
Attention Layers    : 6 tensors of shape (1, 12, 11, 11)</div>
    </div>

    <h3 class="program-h3" id="tut01_p2">Program 1.2: Scaled Dot-Product Attention &amp; Causal Heatmap Visualization</h3>
    <p class="explanation-text">Verifies scaled dot-product attention from first principles in NumPy (checking softmax row sums and strict upper-triangle zeroing) and extracts genuine Layer 5 head-averaged attention weights from <code>distilgpt2</code>.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cells 7 &amp; 9)</span>
        <div class="code-container">def scaled_dot_product_attention(Q, K, V, causal_mask=False):
    d_k = Q.shape[-1]
    scores = np.matmul(Q, np.swapaxes(K, -2, -1)) / math.sqrt(d_k)
    if causal_mask:
        seq_len = scores.shape[-1]
        mask = np.tril(np.ones((seq_len, seq_len)))
        scores = np.where(mask == 0, -1e9, scores)
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    output = np.matmul(attention_weights, V)
    return output, attention_weights</div>
        <div class="output-container">=== FIRST-PRINCIPLES ATTENTION VERIFICATION ===
Output Tensor Shape           : (5, 8)
Attention Matrix Shape        : (5, 5)
Row Sums (Softmax Invariant)  : [1. 1. 1. 1. 1.]
Upper-Triangle Sum (Causal)   : 0.000000 (must be 0.0)

Layer 5 mean-head attention from query token 'it':
  -&gt; 'The'     : 0.6350
  -&gt; 'because' : 0.1057
  -&gt; "'t"      : 0.0615
  -&gt; 'it'      : 0.0562</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t1}" alt="Tutorial 01 Attention Heatmap" />
        <div class="diagram-caption">Figure 1.1: Pretrained distilgpt2 Causal Attention Weight Heatmaps saved to <code>resources/attention_heads_visualization.png</code>.</div>
    </div>

    <h3 class="program-h3" id="tut01_p3">Program 1.3: Autoregressive Decoding Strategies (Greedy, Beam, Top-K, Top-P)</h3>
    <p class="explanation-text">Examines how temperature scaling (T=0.2, 1.0, 1.8) and truncation filters (Top-K=3, Top-P=0.50) redistribute next-token probabilities on genuine <code>distilgpt2</code> logits, then executes real 18-token continuations across 5 decoding regimes.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb (Cell 11)</span>
        <div class="input-container">Prompt: "Large language models use self-attention to" (max_new_tokens=18)</div>
        <div class="output-container">Token          | T=0.2    | T=1.0    | T=1.8    | Top-K=3  | Top-P=0.50
------------------------------------------------------------------------
communicate    | 0.5121   | 0.0381   | 0.0065   | 0.3881   | 0.0766
express        | 0.2604   | 0.0333   | 0.0060   | 0.3390   | 0.0670
describe       | 0.0880   | 0.0268   | 0.0053   | 0.2729   | 0.0539

=== REAL AUTOREGRESSIVE GENERATION COMPARISON (distilgpt2) ===
[Greedy Search          ] -&gt; Large language models use self-attention to communicate with others.
[Beam Search (B=3)      ] -&gt; Large language models use self-attention to communicate with others.
[Temp Sampling (T=0.7)  ] -&gt; Large language models use self-attention to avoid them.
[Top-K Sampling (K=20)  ] -&gt; Large language models use self-attention to create new features and features...
[Top-P Nucleus (P=0.90) ] -&gt; Large language models use self-attention to provide a reliable source for information.</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 02: TOKENIZATION, EMBEDDINGS & SIMILARITY SEARCH
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut02">TUTORIAL 02: TOKENIZATION, EMBEDDINGS &amp; SIMILARITY SEARCH</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-02-Tokenization-Embeddings/</code> &nbsp;|&nbsp;
        <strong>Primary Artifact:</strong> <code>tutorial_02.ipynb</code> &nbsp;|&nbsp;
        <strong>Encoders:</strong> <code>distilbert-base-uncased</code>, <code>distilgpt2</code>, <code>all-MiniLM-L6-v2</code>
    </div>

    <div class="concept-box">
        <strong>Theoretical Principle:</strong> On L2-normalized embedding vectors (||u||<sub>2</sub> = ||v||<sub>2</sub> = 1),
        Euclidean L2 distance maps monotonically to Cosine similarity via
        <code>d<sub>euc</sub>(u, v) = &radic;(2 - 2 &middot; cos(u, v))</code>, verified below to numerical float precision (discrepancy <code>1.15e-07</code>).
    </div>

    <h3 class="program-h3" id="tut02_p1">Program 2.1: Abbreviation-Safe Segmentation &amp; BPE Merging</h3>
    <p class="explanation-text">Protects abbreviations such as <code>Dr.</code> and <code>e.g.,</code> during sentence boundary detection before running a 5-step Byte-Pair Encoding (BPE) bigram merge trace over subword character sequences.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cells 3 &amp; 5)</span>
        <div class="code-container">def get_stats(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs

for i in range(5):
    pairs = get_stats(current_vocab)
    best_pair = max(pairs, key=pairs.get)
    current_vocab = merge_vocab(best_pair, current_vocab)</div>
        <div class="output-container">--- SENTENCE TOKENIZATION (2 sentences found) ---
[1] Generative AI enables autonomous agents to reason.
[2] Dr. Rohith stated that subword tokenization, e.g., BPE, solves the out-of-vocabulary (OOV) problem efficiently!

=== FROM-SCRATCH BPE MERGE TRACE ===
Merge 1: ('e', 's') (freq=9) -&gt; ['l o w &lt;/w&gt;', 'l o w e r &lt;/w&gt;', 'n e w es t &lt;/w&gt;', 'w i d es t &lt;/w&gt;']
Merge 2: ('es', 't') (freq=9) -&gt; ['l o w &lt;/w&gt;', 'l o w e r &lt;/w&gt;', 'n e w est &lt;/w&gt;', 'w i d est &lt;/w&gt;']
Merge 3: ('est', '&lt;/w&gt;') (freq=9) -&gt; ['l o w &lt;/w&gt;', 'l o w e r &lt;/w&gt;', 'n e w est&lt;/w&gt;', 'w i d est&lt;/w&gt;']
Merge 4: ('l', 'o') (freq=7) -&gt; ['lo w &lt;/w&gt;', 'lo w e r &lt;/w&gt;', 'n e w est&lt;/w&gt;', 'w i d est&lt;/w&gt;']
Merge 5: ('lo', 'w') (freq=7) -&gt; ['low &lt;/w&gt;', 'low e r &lt;/w&gt;', 'n e w est&lt;/w&gt;', 'w i d est&lt;/w&gt;']</div>
    </div>

    <h3 class="program-h3" id="tut02_p2">Program 2.2: Pretrained WordPiece (DistilBERT) &amp; Special Tokens</h3>
    <p class="explanation-text">Compares pretrained WordPiece subwords (<code>##</code> continuation prefixes) from <code>distilbert-base-uncased</code> against byte-level BPE from <code>distilgpt2</code>, and inspects padded dual-sequence BERT special tokens.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cell 6)</span>
        <div class="output-container">=== PRETRAINED WORDPIECE vs. BPE SUBWORD SPLITTING ===
unhappiness        | WordPiece: ['un', '##ha', '##pp', '##iness'] | BPE: ['un', 'h', 'appiness']
tokenization       | WordPiece: ['token', '##ization'] | BPE: ['token', 'ization']
micro-irrigation   | WordPiece: ['micro', '-', 'irrigation'] | BPE: ['micro', '-', 'ir', 'rig', 'ation']
antigravity        | WordPiece: ['anti', '##gra', '##vity'] | BPE: ['ant', 'ig', 'ravity']

=== SPECIAL TOKEN ENCODING ([CLS], [SEP], [PAD]) ===
Tokens        : ['[CLS]', 'how', 'does', 'crop', 'rotation', 'improve', 'soil', '[SEP]', 'it', 'breaks', 'pest', 'cycles', 'and', 'enhance', '##s', 'nutrients', '[SEP]', '[PAD]', '[PAD]', '[PAD]']
input_ids     : [101, 2129, 2515, 10416, 9963, 5335, 5800, 102, 2009, 7807, 20739, 12709, 1998, 11598, 2015, 20435, 102, 0, 0, 0]
token_type_ids: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
attention_mask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]</div>
    </div>

    <h3 class="program-h3" id="tut02_p3">Program 2.3: SentenceTransformer Embeddings, Metric Proof &amp; Search</h3>
    <p class="explanation-text">Encodes a 9-document cross-domain corpus (Agriculture, AI, Space) into normalized 384-d vectors via <code>all-MiniLM-L6-v2</code>, verifies <code>d<sub>euc</sub> = &radic;(2 - 2&middot;cos)</code>, and compares lexical TF-IDF against genuine query-encoded semantic search.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb (Cells 8 &amp; 10)</span>
        <div class="output-container">Embedding Matrix Shape       : (9, 384)
Unit Norms Verification      : [1. 1. 1. 1. 1. 1. 1. 1. 1.]
Cosine Similarity (doc 0, 1) : 0.399304
Euclidean Distance (doc 0, 1): 1.096080
Derived sqrt(2 - 2*cos)      : 1.096080
Absolute Discrepancy         : 1.15e-07

QUERY: 'How do farmers conserve moisture in dry soil?'
[Lexical TF-IDF Top Matches]
  1. Agri: Crop Rotation      | TF-IDF Sim: 0.3209
[Dense Semantic Top Matches (all-MiniLM-L6-v2)]
  1. Agri: Drip Irrigation    | Cos Sim: 0.4674 | L2: 1.0321
  2. Agri: Crop Rotation      | Cos Sim: 0.4115 | L2: 1.0849
  3. Agri: Organic Farming    | Cos Sim: 0.3520 | L2: 1.1384</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t2}" alt="Tutorial 02 Similarity Matrix" />
        <div class="diagram-caption">Figure 2.1: 9x9 Pairwise Cosine Similarity Matrix from <code>all-MiniLM-L6-v2</code> showing block-diagonal domain clustering.</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 03: PROMPT ENGINEERING & QUANTITATIVE EVALUATION
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut03">TUTORIAL 03: PROMPT ENGINEERING &amp; QUANTITATIVE EVALUATION</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-03-Prompt-Engineering/</code> &nbsp;|&nbsp;
        <strong>Primary Artifact:</strong> <code>tutorial_03.ipynb</code> &nbsp;|&nbsp;
        <strong>Backends:</strong> Live <code>gemini-2.0-flash</code> / Local <code>distilgpt2</code> + Rule Baseline
    </div>

    <div class="concept-box">
        <strong>Methodological Rigor:</strong> Zero hardcoded scores are used. When <code>GEMINI_API_KEY</code> is absent, prompts are genuinely executed through local <code>distilgpt2</code>, illustrating small-model vs. structured-baseline tradeoffs transparently.
    </div>

    <h3 class="program-h3" id="tut03_p1">Program 3.1: Parameterized Prompt Templates</h3>
    <p class="explanation-text">Defines 5 reusable <code>PromptTemplate</code> schemas (Zero-Shot, Few-Shot 3-Shot, Role-Based Persona, Structured JSON, and Chain-of-Thought) with strict input variable validation.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cell 3)</span>
        <div class="code-container">class PromptTemplate:
    def __init__(self, name: str, template: str, input_variables: list):
        self.name = name
        self.template = template
        self.input_variables = input_variables

    def format(self, **kwargs) -&gt; str:
        for var in self.input_variables:
            if var not in kwargs:
                raise ValueError(f"Missing required variable '{{var}}' for template '{{self.name}}'")
        return self.template.format(**kwargs)</div>
        <div class="output-container">Instantiated 5 parameterized PromptTemplate objects.
--- FEW-SHOT PREVIEW ---
Classify the sentiment as Positive, Negative, or Neutral.
Review: "The lab sessions were clear, practical, and helped me build an agent." -&gt; Sentiment: Positive
Review: "The server crashed and lost all my work." -&gt; Sentiment: Negative
Review: "The lecture covered chapter four from the syllabus." -&gt; Sentiment: Neutral
Review: "The RAG tutorial was insightful and well organized!" -&gt; Sentiment:</div>
    </div>

    <h3 class="program-h3" id="tut03_p2">Program 3.2: 3-Stage Prompt Chaining (Extract &rarr; Critique &rarr; Synthesize)</h3>
    <p class="explanation-text">Chains 3 sequential LLM calls where each stage passes concise state forward and applies decoding controls (<code>temperature=0.3</code>, <code>repetition_penalty=1.3</code>, <code>no_repeat_ngram_size=3</code>) to prevent repetitive small-LM token loops.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cell 5)</span>
        <div class="code-container">s1_out, backend, t1 = run_prompt_backend(
    s1_prompt, max_new_tokens=32, temperature=0.3, repetition_penalty=1.3, no_repeat_ngram_size=3
)
s2_out, _, t2 = run_prompt_backend(
    s2_prompt, max_new_tokens=32, temperature=0.3, repetition_penalty=1.3, no_repeat_ngram_size=3
)
s3_out, _, t3 = run_prompt_backend(
    s3_prompt, max_new_tokens=35, temperature=0.3, repetition_penalty=1.3, no_repeat_ngram_size=3
)</div>
        <div class="output-container">=== 3-STAGE PROMPT CHAIN OUTPUT (Backend: local:distilgpt2) ===
Stage 1 (Extract)   : The main component of a Python module (or any other application) that is used to extract data from an object or process in order for it be processed into its
Stage 2 (Critique)  : A common problem with the API for extracting information about objects and processes. This can be caused by being unable to access it directly in your code as well as using
Stage 3 (Synthesis) : If you are looking at this project, it's probably not easy. It takes time but I think we should consider using more advanced techniques such as PyPy or C++ instead
Total Chain Latency : 2009.6 ms</div>
    </div>

    <h3 class="program-h3" id="tut03_p3">Program 3.3: Measured Prompt Benchmark (distilgpt2 vs. Rule Baseline)</h3>
    <p class="explanation-text">Benchmarks all 5 prompt strategies on <code>local:distilgpt2</code> (<code>N=9</code> labeled sentiment queries) alongside a transparent deterministic lexicon baseline. Notably, 3-Shot and JSON in-context examples raise format validity from 0.0% to 100.0% even on an uninstructed 82M causal LM.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-03-Prompt-Engineering/tutorial_03.ipynb (Cells 7 &amp; 8)</span>
        <div class="output-container">=== MEASURED PROMPT EVALUATION BENCHMARK (N=9 QUERIES) ===
            Technique               Backend  Accuracy %  Format/JSON Validity %  Consistency %  Mean Latency (ms)
            Zero-Shot      local:distilgpt2         0.0                     0.0          100.0            297.800
    Few-Shot (3-Shot)      local:distilgpt2        33.3                   100.0          100.0            335.300
   Role-Based Persona      local:distilgpt2         0.0                     0.0          100.0            308.300
      Structured JSON      local:distilgpt2        33.3                   100.0          100.0            325.400
     Chain-of-Thought      local:distilgpt2        11.1                    11.1          100.0            327.700
[BASELINE] Rule-Based deterministic_lexicon       100.0                   100.0          100.0              0.028</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t3}" alt="Tutorial 03 Prompt Benchmark Chart" />
        <div class="diagram-caption">Figure 3.1: Measured Accuracy, Format Compliance, and Latency chart generated dynamically in <code>resources/prompt_evaluation_comparison.png</code>.</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 04: INTERACTIVE LLM CHATBOT WITH CONTEXT MANAGEMENT
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut04">TUTORIAL 04: INTERACTIVE LLM CHATBOT WITH CONTEXT MANAGEMENT</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-04-LLM-Chatbot/</code> &nbsp;|&nbsp;
        <strong>Artifacts:</strong> <code>app.py</code> &amp; <code>chatbot.ipynb</code> &nbsp;|&nbsp;
        <strong>SDK:</strong> Modern <code>google-genai</code> + Offline Engine
    </div>

    <div class="concept-box">
        <strong>System Design:</strong> Bounding conversation memory to <code>2 &times; max_history_turns</code> prior messages
        prevents quadratic KV-cache latency and unbounded token costs while guaranteeing multi-turn recall inside the window.
    </div>

    <h3 class="program-h3" id="tut04_p1">Program 4.1: Stateful Chat Engine with Turn-Based Sliding Window</h3>
    <p class="explanation-text">Implements <code>LLMChatSession</code> matching <code>app.py</code>: extracts active window via <code>get_context_window()</code> prior to generating the next turn, converting history into <code>types.Content</code> objects for <code>google-genai</code> or falling back cleanly offline.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-04-LLM-Chatbot/chatbot.ipynb (Cell 3) &amp; app.py</span>
        <div class="code-container">class LLMChatSession:
    def __init__(self, system_instruction: str, max_history_turns: int = 3, api_key: str = None, model_name: str = "gemini-2.0-flash"):
        self.system_instruction = system_instruction
        self.max_history_turns = max_history_turns
        self.history = []

    def get_context_window(self) -&gt; list:
        if self.max_history_turns &lt;= 0:
            return []
        return self.history[-(self.max_history_turns * 2):]

    def generate_response(self, user_input: str, temperature: float = 0.7) -&gt; str:
        prior_window = self.get_context_window()
        ... # Forward prior_window + user_input as google.genai.types.Content</div>
    </div>

    <h3 class="program-h3" id="tut04_p2">Program 4.2: Multi-Turn Recall &amp; Window Eviction Verification</h3>
    <p class="explanation-text">Demonstrates genuine within-window recall at Turn 3 (<code>"Rohith"</code>) followed by controlled sliding-window eviction after injecting 3 additional turns (12 total stored messages, active window capped at 6 messages).</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-04-LLM-Chatbot/chatbot.ipynb (Cells 5 &amp; 6)</span>
        <div class="output-container">[Turn 1 User]      : Hello! My name is Rohith and I am studying Computer Science Engineering.
[Turn 1 Assistant] : Pleased to meet you, Rohith! I have noted your name in active conversation memory.
[Turn 3 User]      : By the way, what is my name?
[Turn 3 Assistant] : Based on our active context window, your name is **Rohith**!
Total Stored Transcript Messages : 6 | Active Sliding Window Size : 6 messages (limit = 6)

--- AFTER 3 MORE TURNS (EVICTION CHECK) ---
Total Stored Transcript Messages : 12 | Active Sliding Window Size : 6 messages
[Turn 7 Recall Check After Eviction]: I cannot find your name in the current active sliding context window (it may have aged out).</div>
    </div>

    <h3 class="program-h3" id="tut04_p3">Program 4.3: Streamlit Web Application &amp; google-genai History Forwarding</h3>
    <p class="explanation-text">Runs an interactive Streamlit chat interface with configurable sliding window depth, system persona prompt, model selection (<code>gemini-2.0-flash</code>), and session state management forwarding prior turns to the Gemini API.</p>
    <div class="diagram-box">
        <img src="{img_t4}" alt="Tutorial 04 Chatbot Architecture" />
        <div class="diagram-caption">Figure 4.1: Multi-Turn LLM Chatbot Sliding-Window State Management Architecture (<code>resources/chatbot_architecture.png</code>).</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 05: SEMANTIC SEARCH & VECTOR DATABASES (FAISS & CHROMADB)
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut05">TUTORIAL 05: SEMANTIC SEARCH &amp; VECTOR DATABASES (FAISS &amp; CHROMADB)</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-05-Semantic-Search-FAISS/</code> &nbsp;|&nbsp;
        <strong>Primary Artifact:</strong> <code>tutorial_05.ipynb</code> &nbsp;|&nbsp;
        <strong>Engines:</strong> FAISS <code>1.16.0</code> + ChromaDB <code>1.5.9</code>
    </div>

    <div class="concept-box">
        <strong>Vector Indexing Tradeoff:</strong> Exact vector search via normalized <code>faiss.IndexFlatIP</code> yields Cosine similarity directly, while <code>IndexFlatL2</code> produces identical top-K rankings ordered by squared Euclidean distance <code>L2<sup>2</sup> = 2(1 - cos(&theta;))</code>.
    </div>

    <h3 class="program-h3" id="tut05_p1">Program 5.1: SentenceTransformer Embeddings &amp; FAISS IndexFlatIP / IndexFlatL2</h3>
    <p class="explanation-text">Encodes the 10-document AgriRAG knowledge base into float32 L2-normalized 384-d embeddings, indexes them into real FAISS <code>IndexFlatIP</code> and <code>IndexFlatL2</code> structures, and verifies identical Top-3 retrieval IDs.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cells 5 &amp; 7)</span>
        <div class="code-container">faiss_ip = faiss.IndexFlatIP(dim); faiss_ip.add(kb_embeddings)
faiss_l2 = faiss.IndexFlatL2(dim); faiss_l2.add(kb_embeddings)

q_vec = embedder.encode([sample_q], convert_to_numpy=True).astype("float32")
faiss.normalize_L2(q_vec)
ip_scores, ip_idx = faiss_ip.search(q_vec, 3)
l2_dists, l2_idx = faiss_l2.search(q_vec, 3)</div>
        <div class="output-container">Embedding Tensor Shape : (10, 384)
FAISS IndexFlatIP ntotal : 10 | FAISS IndexFlatL2 ntotal : 10
Query: 'How can farmers save water during dry seasons?'
Top-3 IndexFlatIP IDs : ['DOC-02', 'DOC-07', 'DOC-06'] | Scores: [0.4805 0.3881 0.3803]
Top-3 IndexFlatL2 IDs : ['DOC-02', 'DOC-07', 'DOC-06'] | L2^2  : [1.0389 1.2239 1.2393]</div>
    </div>

    <h3 class="program-h3" id="tut05_p2">Program 5.2: ChromaDB Collection &amp; Metadata-Filtered Querying</h3>
    <p class="explanation-text">Creates a real ChromaDB cosine-space collection (<code>agrirag_kb_demo</code>) storing 10 vectors alongside structured metadata, and executes a hybrid semantic + metadata-filtered query (<code>where={{"category": "Irrigation"}}</code>).</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cell 9)</span>
        <div class="code-container">filtered_res = collection.query(
    query_embeddings=fq_vec.tolist(),
    n_results=2,
    where={{"category": "Irrigation"}},
)</div>
        <div class="output-container">ChromaDB collection 'agrirag_kb_demo' count: 10
=== CHROMADB METADATA-FILTERED QUERY (where category='Irrigation') ===
  ID: DOC-02 | Title: Micro-Irrigation &amp; Drip Technology | Cosine Sim: 0.6393
  Snippet: Drip irrigation is an efficient water-delivery system that sends moisture directly to the root zone of plants ...</div>
    </div>

    <h3 class="program-h3" id="tut05_p3">Program 5.3: Measured AgriRAG Benchmark (TF-IDF vs. Dense FAISS)</h3>
    <p class="explanation-text">Evaluates 10 AgriRAG queries across Exact Keywords, Synonym Variations, and Conceptual Paraphrases. On conceptual paraphrase <code>DOC-02</code>, TF-IDF fails at Rank 1 (<code>DOC-06</code>) whereas Dense FAISS reaches <code>100.0%</code> across Precision@1, Recall@3, and MRR.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb (Cell 11)</span>
        <div class="output-container">=== AGGREGATE BENCHMARK SUMMARY (N=10 QUERIES) ===
         Metric  Lexical TF-IDF  Dense FAISS (all-MiniLM-L6-v2)
Precision@1 (%)            90.0                           100.0
   Recall@3 (%)           100.0                           100.0
        MRR (%)            95.0                           100.0</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t5}" alt="Tutorial 05 Comparison Chart" />
        <div class="diagram-caption">Figure 5.1: Measured Lexical TF-IDF vs. Dense FAISS Benchmark (<code>resources/keyword_vs_semantic_comparison.png</code>).</div>
    </div>
    """)

    return "\n".join(html)
