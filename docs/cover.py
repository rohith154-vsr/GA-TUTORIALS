"""
Cover Page, Table of Contents, Introduction, and Setup Sections
"""


def get_cover_html():
    return """
    <div class="cover-container">
        <div class="cover-header">
            <div class="inst-name">The National Institute of Engineering, Mysuru</div>
            <div class="dept-name">Department of Computer Science &amp; Engineering (Artificial Intelligence &amp; Machine Learning)</div>
            <div class="divider"></div>
        </div>

        <div class="cover-title-box" style="margin: 18px 0;">
            <div class="course-code">Course Code: 23AI701 — Generative &amp; Agentic AI (GA &amp; AA)</div>
            <div class="main-title">COMPLETE PRACTICAL LABORATORY RECORD &amp; STUDY REFERENCE</div>
            <div class="subtitle">Verified Implementations, Mathematical Foundations, Notebook Executions &amp; Empirical Audits</div>
            <div class="repo-badge">GitHub: rohith154-vsr/GA-TUTORIALS &bull; Branch: improvement/academic-quality-upgrade</div>
        </div>

        <div class="cover-meta" style="margin-top: 15px;">
            <div class="meta-col">
                <div class="meta-label">STUDENT DETAILS:</div>
                <div class="meta-val"><strong>Name:</strong> V S ROHITH</div>
                <div class="meta-val"><strong>USN:</strong> 4NI23CI117</div>
                <div class="meta-val"><strong>Branch:</strong> BE CSE AIML BRANCH</div>
                <div class="meta-val"><strong>Semester:</strong> 7TH SEM (AIML B SECTION)</div>
            </div>
            <div class="meta-col" style="border-left: 1px solid #cbd5e1; padding-left: 20px;">
                <div class="meta-label">ACADEMIC &amp; SUBMISSION METADATA:</div>
                <div class="meta-val"><strong>Institution:</strong> NIE Mysuru (Autonomous Institution under VTU)</div>
                <div class="meta-val"><strong>Academic Year:</strong> 2026 &ndash; 2027</div>
                <div class="meta-val"><strong>Total Experiments:</strong> 10 Mandatory Laboratories</div>
                <div class="meta-val"><strong>Verification:</strong> 8/8 Notebooks Executed &bull; 79/79 Pytest Passed</div>
            </div>
        </div>

        <div class="cover-footer">
            Submitted in partial fulfillment of the requirements for the Degree of Bachelor of Engineering (BE) in Computer Science &amp; Engineering (AIML). Verified on branch <code>improvement/academic-quality-upgrade</code> (Python 3.11.9 CPU environment).
        </div>
    </div>
    """


def get_toc_html(page_map=None):
    if page_map is None:
        page_map = {}

    def p(key, default="--"):
        return str(page_map.get(key, default))

    return f"""
    <div class="page-break"></div>
    <h1 class="section-h1" id="toc_anchor">TABLE OF CONTENTS</h1>
    <table class="toc-table">
        <thead>
            <tr class="main-entry">
                <th>Section / Experiment Title</th>
                <th style="text-align: right;">Page</th>
            </tr>
        </thead>
        <tbody>
            <tr class="main-entry"><td><strong>1. Introduction to Generative and Agentic AI</strong></td><td class="page">{p("sec_intro")}</td></tr>
            <tr class="main-entry"><td><strong>2. Software and Hardware Requirements</strong></td><td class="page">{p("sec_reqs")}</td></tr>
            <tr class="main-entry"><td><strong>3. Installation and Environment Setup</strong></td><td class="page">{p("sec_setup")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 01: Open-Source LLMs, Transformers &amp; Attention Visualization</strong></td><td class="page">{p("tut01")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 1.1: Pretrained Transformer Inference (distilgpt2)</td><td class="page">{p("tut01_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 1.2: Scaled Dot-Product Attention &amp; Causal Heatmap Visualization</td><td class="page">{p("tut01_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 1.3: Autoregressive Decoding Strategies (Greedy, Beam, Top-K, Top-P)</td><td class="page">{p("tut01_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 02: Tokenization, Embeddings &amp; Similarity Search</strong></td><td class="page">{p("tut02")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 2.1: Abbreviation-Safe Segmentation &amp; BPE Merging</td><td class="page">{p("tut02_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 2.2: Pretrained WordPiece (DistilBERT) &amp; Special Tokens</td><td class="page">{p("tut02_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 2.3: SentenceTransformer Embeddings, Metric Proof &amp; Search</td><td class="page">{p("tut02_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 03: Prompt Engineering &amp; Quantitative Evaluation</strong></td><td class="page">{p("tut03")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 3.1: Parameterized Prompt Templates</td><td class="page">{p("tut03_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 3.2: 3-Stage Prompt Chaining (Extract &rarr; Critique &rarr; Synthesize)</td><td class="page">{p("tut03_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 3.3: Measured Prompt Benchmark (distilgpt2 vs. Rule Baseline)</td><td class="page">{p("tut03_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 04: Interactive LLM Chatbot with Context Management</strong></td><td class="page">{p("tut04")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 4.1: Stateful Chat Engine with Turn-Based Sliding Window</td><td class="page">{p("tut04_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 4.2: Multi-Turn Recall &amp; Window Eviction Verification</td><td class="page">{p("tut04_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 4.3: Streamlit Web Application &amp; google-genai History Forwarding</td><td class="page">{p("tut04_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 05: Semantic Search &amp; Vector Databases (FAISS &amp; ChromaDB)</strong></td><td class="page">{p("tut05")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 5.1: SentenceTransformer Embeddings &amp; FAISS IndexFlatIP / IndexFlatL2</td><td class="page">{p("tut05_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 5.2: ChromaDB Collection &amp; Metadata-Filtered Querying</td><td class="page">{p("tut05_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 5.3: Measured AgriRAG Benchmark (TF-IDF vs. Dense FAISS)</td><td class="page">{p("tut05_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 06: Production PDF-Based RAG System</strong></td><td class="page">{p("tut06")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 6.1: Shared PyMuPDF Extraction &amp; Overlapping Chunking</td><td class="page">{p("tut06_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 6.2: Genuine FAISSDenseIndex Retrieval &amp; Page Citations</td><td class="page">{p("tut06_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 6.3: Cosine-Threshold OOD Rejection &amp; Automated Tests</td><td class="page">{p("tut06_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 07: RAG Evaluation &amp; Hallucination Analysis</strong></td><td class="page">{p("tut07")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 7.1: SentenceTransformer + FAISS Evaluation Pipeline</td><td class="page">{p("tut07_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 7.2: In-Domain MRR (0.8000) &amp; Threshold OOD Rejection (100%)</td><td class="page">{p("tut07_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 7.3: Semantic Grounding Estimate &amp; Chunk-Size Sensitivity</td><td class="page">{p("tut07_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 08: Autonomous AI Agent Using LangChain</strong></td><td class="page">{p("tut08")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 8.1: @tool Definitions with Pydantic Schemas &amp; Safe AST Math</td><td class="page">{p("tut08_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 8.2: Bounded Multi-Step Tool-Calling Loop</td><td class="page">{p("tut08_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 8.3: Transparent Deterministic Fallback &amp; Pytest Verification</td><td class="page">{p("tut08_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 09: Multi-Agent Workflow &amp; API Integration (TripMind AI)</strong></td><td class="page">{p("tut09")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 9.1: Six Specialized Micro-Agents &amp; Anti-Fabrication Controls</td><td class="page">{p("tut09_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 9.2: Asyncio Coordinator &amp; SQLAlchemy Persistence</td><td class="page">{p("tut09_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 9.3: FastAPI REST / SSE Routes &amp; 55-Test Pytest Suite</td><td class="page">{p("tut09_p3")}</td></tr>

            <tr class="main-entry"><td><strong>Tutorial 10: Integrated Generative AI Application (Capstone Project)</strong></td><td class="page">{p("tut10")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 10.1: Validated PyMuPDF Chunker &amp; FAISS IndexFlatIP</td><td class="page">{p("tut10_p1")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 10.2: Coordinator Agent (top_k Propagation &amp; AST Math)</td><td class="page">{p("tut10_p2")}</td></tr>
            <tr class="sub-entry"><td class="title">&bull; Program 10.3: Fact-Check Verifier, Connected UI/API &amp; 10 Tests</td><td class="page">{p("tut10_p3")}</td></tr>

            <tr class="main-entry"><td><strong>16. Important Commands and Execution Guide</strong></td><td class="page">{p("sec_commands")}</td></tr>
            <tr class="main-entry"><td><strong>17. Overall Learning Outcomes &amp; Competency Matrix</strong></td><td class="page">{p("sec_outcomes")}</td></tr>
            <tr class="main-entry"><td><strong>18. Final Academic Conclusion &amp; Student Sign-Off</strong></td><td class="page">{p("sec_conclusion")}</td></tr>
        </tbody>
    </table>
    """


def get_intro_and_setup_html():
    return """
    <div class="page-break"></div>
    <h1 class="section-h1" id="sec_intro">1. INTRODUCTION TO GENERATIVE AND AGENTIC AI</h1>

    <div class="meta-callout">
        <strong>Subject Context:</strong> Generative and Agentic AI (Course Code: 23AI701) bridges Transformer foundation models and dense vector retrieval with tool-calling agents and asynchronous multi-agent orchestration.
    </div>

    <p class="explanation-text">
        Modern Generative AI builds on the Transformer architecture (Vaswani et al., 2017), training autoregressive and encoder models over large text corpora. Because standalone parametric models suffer from knowledge staleness, hallucination, and inability to act on external systems, contemporary engineering pairs <strong>Retrieval-Augmented Generation (RAG)</strong> (FAISS, ChromaDB, SentenceTransformers) with <strong>Agentic AI</strong> (tool-calling loops, AST evaluators, specialized micro-agents, and REST APIs).
    </p>

    <div class="diagram-box">
        <svg viewBox="0 0 760 155" width="100%" height="150" xmlns="http://www.w3.org/2000/svg">
            <rect width="760" height="155" fill="#ffffff"/>
            <rect x="15" y="35" width="150" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="90" y="65" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">1. Foundation LLM</text>
            <text x="90" y="85" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">Attention &amp; Prompts</text>
            <text x="90" y="100" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 01 - 04)</text>

            <path d="M 165 75 L 195 75" stroke="#2563eb" stroke-width="2"/>
            <polygon points="195,75 187,71 187,79" fill="#2563eb"/>

            <rect x="200" y="35" width="165" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="282" y="65" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">2. Vector Retrieval</text>
            <text x="282" y="85" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">FAISS, Chroma &amp; Eval</text>
            <text x="282" y="100" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 05 - 07)</text>

            <path d="M 365 75 L 395 75" stroke="#2563eb" stroke-width="2"/>
            <polygon points="395,75 387,71 387,79" fill="#2563eb"/>

            <rect x="400" y="35" width="160" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="480" y="65" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">3. Agentic Systems</text>
            <text x="480" y="85" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">LangChain &amp; TripMind</text>
            <text x="480" y="100" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 08 - 09)</text>

            <path d="M 560 75 L 590 75" stroke="#2563eb" stroke-width="2"/>
            <polygon points="590,75 582,71 582,79" fill="#2563eb"/>

            <rect x="595" y="35" width="150" height="80" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
            <text x="670" y="62" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e3a8a">4. Capstone App</text>
            <text x="670" y="81" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#1d4ed8">FastAPI + Streamlit</text>
            <text x="670" y="96" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#1d4ed8">RAG + Multi-Agent</text>
            <text x="670" y="110" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#2563eb">(Tutorial 10)</text>
        </svg>
        <div class="diagram-caption">Figure 1.1: Progression of the Generative and Agentic AI (GA &amp; AA) Laboratory Curriculum.</div>
    </div>

    <h1 class="section-h1" id="sec_reqs">2. SOFTWARE AND HARDWARE REQUIREMENTS</h1>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 24%;">Component</th>
                <th style="width: 36%;">Specification / Library</th>
                <th style="width: 40%;">Purpose in Curriculum</th>
            </tr>
        </thead>
        <tbody>
            <tr><td><strong>OS &amp; Runtime</strong></td><td>Windows 11 / Linux, Python 3.11.9</td><td>CPU-only execution across notebooks, FastAPI, Streamlit, and pytest.</td></tr>
            <tr><td><strong>Transformers &amp; DL</strong></td><td>PyTorch, Transformers (<code>distilgpt2</code>, <code>distilbert-base-uncased</code>)</td><td>Causal attention extraction, WordPiece/BPE tokenization, and decoding benchmarks.</td></tr>
            <tr><td><strong>Embeddings &amp; Stores</strong></td><td><code>sentence-transformers</code> (<code>all-MiniLM-L6-v2</code>), <code>faiss-cpu</code>, <code>chromadb</code></td><td>384-d unit-normalized embeddings, exact inner-product search, and metadata filtering.</td></tr>
            <tr><td><strong>PDF Extraction</strong></td><td>PyMuPDF (<code>pymupdf</code>)</td><td>Multi-page PDF text extraction with page provenance and error validation.</td></tr>
            <tr><td><strong>LLM &amp; Agent SDKs</strong></td><td><code>google-genai</code>, <code>langchain</code>, <code>langchain-google-genai</code></td><td>Configurable Gemini integration and Pydantic tool-calling loops with offline fallbacks.</td></tr>
            <tr><td><strong>Web &amp; Persistence</strong></td><td>FastAPI, Uvicorn, Streamlit, SQLAlchemy, aiosqlite, asyncpg</td><td>Interactive dashboards, REST + SSE APIs, and async trip persistence.</td></tr>
            <tr><td><strong>Testing &amp; QA</strong></td><td>Pytest, Pytest-Asyncio, Nbformat, Nbclient</td><td>8/8 automated notebook executions and 79/79 passing unit/integration tests.</td></tr>
        </tbody>
    </table>

    <h1 class="section-h1" id="sec_setup">3. INSTALLATION AND ENVIRONMENT SETUP</h1>

    <div class="avoid-break">
        <div class="file-tag">Windows PowerShell Setup Commands</div>
        <div class="code-container">git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env</div>
    </div>

    <div class="avoid-break">
        <h4 class="sub-h4">Consolidated Automated Verification (79 Tests):</h4>
        <div class="input-container">pytest Tutorial-06-PDF-RAG/tests Tutorial-07-RAG-Evaluation/tests Tutorial-08-LangChain-Agent/tests Tutorial-09-Multi-Agent-API/tests Tutorial-10-Integrated-GenAI/tests -v</div>
        <div class="output-container terminal">79 passed, 3 warnings in 34.95s</div>
        <p class="explanation-text" style="margin-top: 6px;">
            <strong>Verification Result:</strong> All 79 tests across Tutorials 06 (3), 07 (4), 08 (7), 09 (55), and 10 (10) pass synchronously in offline CPU mode.
        </p>
    </div>
    """
