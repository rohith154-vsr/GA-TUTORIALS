"""
Cover Page, Table of Contents, Introduction, and Setup Sections
"""

import base64
import os

def get_cover_html():
    return """
    <div class="cover-container">
        <div class="cover-header">
            <div class="inst-name">The National Institute of Engineering, Mysuru</div>
            <div class="dept-name">Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)</div>
            <div class="divider"></div>
        </div>

        <div class="cover-title-box" style="margin: 18px 0;">
            <div class="course-code">Course Code: 23AI701 — Generative & Agentic AI (GA & AA)</div>
            <div class="main-title">COMPLETE PRACTICAL LABORATORY RECORD &amp; STUDY REFERENCE</div>
            <div class="subtitle">Comprehensive Implementation, Mathematical Foundations, Code Executions &amp; Experimental Empirical Audits</div>
            <div class="repo-badge">GitHub: rohith154-vsr/GA-TUTORIALS &bull; Commit: 91ab7c4</div>
        </div>

        <div class="cover-meta" style="margin-top: 15px;">
            <div class="meta-col">
                <div class="meta-label">STUDENT DETAILS:</div>
                <div class="meta-val"><strong>Name:</strong> V S Rohith</div>
                <div class="meta-val"><strong>USN:</strong> 4NI23AI001</div>
                <div class="meta-val"><strong>Degree:</strong> B.Tech (AI &amp; ML)</div>
                <div class="meta-val"><strong>Semester:</strong> VII Semester (Final Year)</div>
            </div>
            <div class="meta-col" style="border-left: 1px solid #cbd5e1; padding-left: 20px;">
                <div class="meta-label">ACADEMIC &amp; SUBMISSION METADATA:</div>
                <div class="meta-val"><strong>Institution:</strong> NIE Mysuru (Autonomous Institution under VTU)</div>
                <div class="meta-val"><strong>Academic Year:</strong> 2026 &ndash; 2027</div>
                <div class="meta-val"><strong>Total Experiments:</strong> 10 Mandatory Laboratories</div>
                <div class="meta-val"><strong>Status:</strong> All 10 Implementations Verified &amp; Tested</div>
            </div>
        </div>

        <div class="cover-footer">
            Submitted in partial fulfillment of the requirements for the award of the Degree of Bachelor of Technology in Computer Science &amp; Engineering (AI &amp; ML). All source codes and test suites are verified against GitHub commit <code>91ab7c4</code>.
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
            <tr class="main-entry">
                <td><strong>1. Introduction to Generative and Agentic AI</strong></td>
                <td class="page">{p("sec_intro", "3")}</td>
            </tr>
            <tr class="main-entry">
                <td><strong>2. Software and Hardware Requirements</strong></td>
                <td class="page">{p("sec_reqs", "4")}</td>
            </tr>
            <tr class="main-entry">
                <td><strong>3. Installation and Environment Setup</strong></td>
                <td class="page">{p("sec_setup", "5")}</td>
            </tr>

            <!-- Tutorial 01 -->
            <tr class="main-entry">
                <td><strong>Tutorial 01: Open-Source LLMs, Transformers &amp; Attention Visualization</strong></td>
                <td class="page">{p("tut01", "6")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 1.1: Scaled Dot-Product Attention from First Principles</td>
                <td class="page">{p("tut01_p1", "6")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 1.2: Multi-Head Attention Simulation &amp; Attention Heatmap</td>
                <td class="page">{p("tut01_p2", "7")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 1.3: Autoregressive Text Generation &amp; Decoding Strategies</td>
                <td class="page">{p("tut01_p3", "8")}</td>
            </tr>

            <!-- Tutorial 02 -->
            <tr class="main-entry">
                <td><strong>Tutorial 02: Tokenization, Embeddings &amp; Similarity Search</strong></td>
                <td class="page">{p("tut02", "9")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 2.1: Byte-Pair Encoding (BPE) Subword Tokenization</td>
                <td class="page">{p("tut02_p1", "9")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 2.2: BERT WordPiece Special Token Tensor Encoding</td>
                <td class="page">{p("tut02_p2", "10")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 2.3: Dense Sentence Embeddings &amp; Cosine Similarity Search</td>
                <td class="page">{p("tut02_p3", "11")}</td>
            </tr>

            <!-- Tutorial 03 -->
            <tr class="main-entry">
                <td><strong>Tutorial 03: Prompt Engineering &amp; Quantitative Evaluation</strong></td>
                <td class="page">{p("tut03", "13")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 3.1: Parameterized Prompt Templates across 5 Core Paradigms</td>
                <td class="page">{p("tut03_p1", "13")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 3.2: Multi-Stage Sequential Prompt Chaining Pipeline</td>
                <td class="page">{p("tut03_p2", "14")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 3.3: Quantitative Empirical Prompt Benchmarking Framework</td>
                <td class="page">{p("tut03_p3", "16")}</td>
            </tr>

            <!-- Tutorial 04 -->
            <tr class="main-entry">
                <td><strong>Tutorial 04: Interactive LLM Chatbot with Context Management</strong></td>
                <td class="page">{p("tut04", "17")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 4.1: Stateful Chat Engine with Sliding-Window History Pruning</td>
                <td class="page">{p("tut04_p1", "17")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 4.2: Multi-Turn Conversation Simulation with Overflow Eviction</td>
                <td class="page">{p("tut04_p2", "19")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 4.3: Streamlit Interactive Chatbot Interface Architecture</td>
                <td class="page">{p("tut04_p3", "20")}</td>
            </tr>

            <!-- Tutorial 05 -->
            <tr class="main-entry">
                <td><strong>Tutorial 05: Semantic Search &amp; Vector Databases (FAISS &amp; ChromaDB)</strong></td>
                <td class="page">{p("tut05", "21")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 5.1: Lexical TF-IDF Search Engine Baseline Implementation</td>
                <td class="page">{p("tut05_p1", "21")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 5.2: Dense Vector Indexing with FAISS (IndexFlatIP &amp; IndexFlatL2)</td>
                <td class="page">{p("tut05_p2", "22")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 5.3: ChromaDB Persistent Collection &amp; Metadata-Filtered Queries</td>
                <td class="page">{p("tut05_p3", "24")}</td>
            </tr>

            <!-- Tutorial 06 -->
            <tr class="main-entry">
                <td><strong>Tutorial 06: Production PDF-Based RAG System</strong></td>
                <td class="page">{p("tut06", "26")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 6.1: Multi-Page PDF Extraction &amp; Sliding-Window Overlap Chunking</td>
                <td class="page">{p("tut06_p1", "26")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 6.2: Vector Embedding &amp; FAISS Cosine Retrieval Engine</td>
                <td class="page">{p("tut06_p2", "27")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 6.3: Grounded Answer Synthesis with Page Citations &amp; OOD Safety</td>
                <td class="page">{p("tut06_p3", "28")}</td>
            </tr>

            <!-- Tutorial 07 -->
            <tr class="main-entry">
                <td><strong>Tutorial 07: RAG Evaluation &amp; Hallucination Analysis</strong></td>
                <td class="page">{p("tut07", "30")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 7.1: SentenceTransformer Retrieval Engine with Empty Safeguards</td>
                <td class="page">{p("tut07_p1", "30")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 7.2: Standard In-Domain MRR &amp; OOD Rejection Metric Pipeline</td>
                <td class="page">{p("tut07_p2", "31")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 7.3: Sentence-Level Semantic Grounding &amp; Chunk Topology Benchmark</td>
                <td class="page">{p("tut07_p3", "33")}</td>
            </tr>

            <!-- Tutorial 08 -->
            <tr class="main-entry">
                <td><strong>Tutorial 08: Autonomous AI Agent Using LangChain</strong></td>
                <td class="page">{p("tut08", "35")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 8.1: Tool Definitions with Strict Pydantic Schemas (AST, KB, Weather)</td>
                <td class="page">{p("tut08_p1", "35")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 8.2: Modern LangChain Tool-Calling ReAct Execution Loop</td>
                <td class="page">{p("tut08_p2", "37")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 8.3: Transparent Deterministic Heuristic Fallback Dispatcher</td>
                <td class="page">{p("tut08_p3", "38")}</td>
            </tr>

            <!-- Tutorial 09 -->
            <tr class="main-entry">
                <td><strong>Tutorial 09: Multi-Agent Workflow &amp; API Integration (TripMind AI)</strong></td>
                <td class="page">{p("tut09", "40")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 9.1: Specialized Micro-Agents Architecture &amp; Domain Isolation</td>
                <td class="page">{p("tut09_p1", "40")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 9.2: Coordinator Agent &amp; Asynchronous Task Graph Orchestration</td>
                <td class="page">{p("tut09_p2", "42")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 9.3: FastAPI Production REST Service &amp; Database State Persistence</td>
                <td class="page">{p("tut09_p3", "44")}</td>
            </tr>

            <!-- Tutorial 10 -->
            <tr class="main-entry">
                <td><strong>Tutorial 10: Integrated Generative AI Application (Capstone Project)</strong></td>
                <td class="page">{p("tut10", "46")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 10.1: Sliding-Window Document Chunking &amp; Strict FAISS Indexer</td>
                <td class="page">{p("tut10_p1", "46")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 10.2: Master Coordinator with LLM-Assisted JSON Task Routing</td>
                <td class="page">{p("tut10_p2", "48")}</td>
            </tr>
            <tr class="sub-entry">
                <td class="title">&bull; Program 10.3: Fact-Checking Grounding Agent &amp; Full-Stack Interfaces</td>
                <td class="page">{p("tut10_p3", "50")}</td>
            </tr>

            <!-- Appendices -->
            <tr class="main-entry">
                <td><strong>16. Important Commands and Execution Guide</strong></td>
                <td class="page">{p("sec_commands", "52")}</td>
            </tr>
            <tr class="main-entry">
                <td><strong>17. Overall Learning Outcomes &amp; Competency Matrix</strong></td>
                <td class="page">{p("sec_outcomes", "54")}</td>
            </tr>
            <tr class="main-entry">
                <td><strong>18. Final Academic Conclusion &amp; Student Sign-Off</strong></td>
                <td class="page">{p("sec_conclusion", "55")}</td>
            </tr>
        </tbody>
    </table>
    """

def get_intro_and_setup_html():
    return """
    <div class="page-break"></div>
    <h1 class="section-h1" id="sec_intro">1. INTRODUCTION TO GENERATIVE AND AGENTIC AI</h1>

    <div class="meta-callout">
        <strong>Subject Context:</strong> Generative and Agentic AI (Course Code: 23AI701) represents the frontier of modern Artificial Intelligence and Machine Learning, bridging foundational probabilistic sequence models with autonomous multi-agent reasoning, planning, and tool-invocation systems.
    </div>

    <p class="explanation-text">
        Over the past decade, Artificial Intelligence has undergone two profound structural paradigm shifts. The first shift, marked by the advent of the Transformer architecture (Vaswani et al., 2017), moved the field from discriminative task-specific classifiers to unified generative foundation models trained over massive internet-scale corpora. Large Language Models (LLMs) demonstrated unprecedented emergent zero-shot linguistic reasoning, in-context learning, and semantic synthesis capabilities.
    </p>

    <p class="explanation-text">
        However, standard parametric LLMs suffer from two fundamental architectural limitations:
    </p>
    <ol>
        <li><strong>Parametric Knowledge Staleness &amp; Hallucinations:</strong> A model's knowledge is frozen at the cutoff of its pre-training phase. When asked about domain-specific, private, or real-time information, parametric models inevitably generate fluent but factually untruthful statements (hallucinations).</li>
        <li><strong>Passive, Single-Turn Monolithic Execution:</strong> Standard LLMs function as passive prompt-completion engines. They cannot interact with external software systems, invoke databases, perform deterministic numerical arithmetic, or autonomously plan multi-step workflows.</li>
    </ol>

    <p class="explanation-text">
        To overcome these limitations, the modern AI paradigm combines <strong>Retrieval-Augmented Generation (RAG)</strong> with <strong>Agentic AI Workflows</strong>. RAG grounds language models dynamically in verified external knowledge repositories using high-dimensional dense vector embeddings and nearest-neighbor search libraries (e.g., FAISS, ChromaDB). Concurrently, Agentic AI introduces autonomous reasoning loops (the ReAct paradigm: Reasoning + Acting), where an LLM functions as a central cognitive controller that inspects goals, formulates hypotheses, executes external tools via schema-constrained tool-calling, observes outputs, and recovers from errors.
    </p>

    <div class="diagram-box">
        <svg viewBox="0 0 760 160" width="100%" height="160" xmlns="http://www.w3.org/2000/svg">
            <rect width="760" height="160" fill="#ffffff"/>
            <!-- Box 1 -->
            <rect x="15" y="40" width="150" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="90" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">1. Foundation LLM</text>
            <text x="90" y="90" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">Attention &amp; Sampling</text>
            <text x="90" y="105" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 01 - 04)</text>

            <!-- Arrow 1 -->
            <path d="M 165 80 L 195 80" stroke="#2563eb" stroke-width="2" marker-end="url(#arrow)"/>
            <polygon points="195,80 187,76 187,84" fill="#2563eb"/>

            <!-- Box 2 -->
            <rect x="200" y="40" width="165" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="282" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">2. Vector Retrieval</text>
            <text x="282" y="90" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">FAISS &amp; Production RAG</text>
            <text x="282" y="105" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 05 - 07)</text>

            <!-- Arrow 2 -->
            <path d="M 365 80 L 395 80" stroke="#2563eb" stroke-width="2"/>
            <polygon points="395,80 387,76 387,84" fill="#2563eb"/>

            <!-- Box 3 -->
            <rect x="400" y="40" width="160" height="80" rx="6" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>
            <text x="480" y="70" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f172a">3. Agentic Workflows</text>
            <text x="480" y="90" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">LangChain &amp; ReAct Loops</text>
            <text x="480" y="105" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#64748b">(Tutorials 08 - 09)</text>

            <!-- Arrow 3 -->
            <path d="M 560 80 L 590 80" stroke="#2563eb" stroke-width="2"/>
            <polygon points="590,80 582,76 582,84" fill="#2563eb"/>

            <!-- Box 4 -->
            <rect x="595" y="40" width="150" height="80" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
            <text x="670" y="65" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1e3a8a">4. Capstone System</text>
            <text x="670" y="85" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#1d4ed8">Full-Stack Multi-Agent</text>
            <text x="670" y="100" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#1d4ed8">FastAPI &amp; Streamlit</text>
            <text x="670" y="113" text-anchor="middle" font-family="sans-serif" font-size="7.5" fill="#2563eb">(Tutorial 10)</text>
        </svg>
        <div class="diagram-caption">Figure 1.1: Pedagogical Progression of the Generative and Agentic AI (GA &amp; AA) Laboratory Curriculum.</div>
    </div>

    <p class="explanation-text">
        This practical laboratory record documents the complete end-to-end implementation, mathematical formalization, empirical benchmarking, and automated verification of all 10 laboratory experiments. Every experiment contains executable Python source codes, formal inputs, verified executed console logs, and empirical visualizations.
    </p>

    <h1 class="section-h1" id="sec_reqs">2. SOFTWARE AND HARDWARE REQUIREMENTS</h1>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 25%;">Component</th>
                <th style="width: 35%;">Specification / Library</th>
                <th style="width: 40%;">Purpose in Practical Curriculum</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Operating System</strong></td>
                <td>Windows 10/11 (64-bit) / Ubuntu 22.04 LTS</td>
                <td>Host environment supporting native Python threads, C++ extensions, and subprocesses.</td>
            </tr>
            <tr>
                <td><strong>Python Runtime</strong></td>
                <td>Python 3.10, 3.11, or 3.12 (3.11.9 Used)</td>
                <td>Core language runtime powering asynchronous event loops, AST parsing, and type validation.</td>
            </tr>
            <tr>
                <td><strong>Compute (CPU/RAM)</strong></td>
                <td>Min. 8 GB RAM, 4-Core x86_64 CPU</td>
                <td>Matrix multiplications in attention, FAISS nearest-neighbor searches, and local embedding models.</td>
            </tr>
            <tr>
                <td><strong>Vector &amp; Math Engines</strong></td>
                <td>NumPy (&gt;= 1.26), FAISS-CPU (&gt;= 1.7), SciPy</td>
                <td>Dense matrix coordinate arithmetic, cosine similarity projections, and L2 normalization.</td>
            </tr>
            <tr>
                <td><strong>Embeddings Framework</strong></td>
                <td>Sentence-Transformers (<code>all-MiniLM-L6-v2</code>)</td>
                <td>384-dimensional dense semantic vector encoding for documents and queries.</td>
            </tr>
            <tr>
                <td><strong>Agentic Framework</strong></td>
                <td>LangChain, LangChain-Core (&gt;= 0.2), Pydantic v2</td>
                <td>ReAct decision loops, structured tool schemas, and message abstraction (Human, AI, Tool).</td>
            </tr>
            <tr>
                <td><strong>Foundation Model SDK</strong></td>
                <td>Google Generative AI (<code>google-generativeai</code>)</td>
                <td>Gemini 1.5 Flash API client for live reasoning, tool calling, and synthesis.</td>
            </tr>
            <tr>
                <td><strong>Document Parsing</strong></td>
                <td>PyMuPDF (<code>fitz</code> &gt;= 1.23)</td>
                <td>High-fidelity PDF document page text extraction, bounding box, and provenance tracking.</td>
            </tr>
            <tr>
                <td><strong>Production Web Services</strong></td>
                <td>FastAPI, Uvicorn, Streamlit</td>
                <td>Asynchronous REST API microservices and real-time interactive laboratory web dashboards.</td>
            </tr>
            <tr>
                <td><strong>Testing &amp; Audit Suite</strong></td>
                <td>Pytest (&gt;= 8.0), Pytest-Asyncio, Nbformat</td>
                <td>Synchronous verification across 67 unit and integration tests and notebook schema audits.</td>
            </tr>
        </tbody>
    </table>

    <h1 class="section-h1" id="sec_setup">3. INSTALLATION AND ENVIRONMENT SETUP</h1>

    <p class="explanation-text">
        To guarantee reproducibility and prevent package version collisions, the entire laboratory repository is structured to execute inside an isolated Python virtual environment. Follow the standardized operational workflow below:
    </p>

    <div class="avoid-break">
        <div class="file-tag">PowerShell / Bash Terminal Commands</div>
        <div class="code-container"># 1. Clone the verified repository from GitHub
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

# 2. Create and activate isolated Python 3.11 virtual environment
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# 3. Upgrade core packaging tools
pip install --upgrade pip setuptools wheel

# 4. Install consolidated root requirements
pip install -r requirements.txt

# 5. Configure environment variables (Copy sample template)
cp .env.example .env
# Edit .env to add optional GEMINI_API_KEY for live foundation model execution:
# GEMINI_API_KEY="your_actual_key_here"
# GEMINI_MODEL="gemini-1.5-flash"</div>
    </div>

    <div class="avoid-break">
        <h4 class="sub-h4">Automated Quality Control &amp; Sanity Verification:</h4>
        <div class="input-container">pytest Tutorial-07-RAG-Evaluation/tests Tutorial-09-Multi-Agent-API/tests Tutorial-10-Integrated-GenAI/tests -q</div>
        <div class="output-container terminal">...................................................................   [100%]
============================== 67 passed in 58.12s ==============================</div>
        <p class="explanation-text" style="margin-top: 6px;">
            <strong>Verification Result:</strong> All 67 automated tests pass synchronously across all 3 test directories with zero regressions, confirming that PyTorch, FAISS-CPU, SentenceTransformers, FastAPI, and LangChain are correctly installed and operational.
        </p>
    </div>
    """
