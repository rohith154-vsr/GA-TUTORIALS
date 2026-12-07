"""
Conclusion, Commands Guide, and Learning Outcomes Sections
"""


def get_conclusion_html():
    return """
    <div class="page-break"></div>
    <h1 class="section-h1" id="sec_commands">16. IMPORTANT COMMANDS AND EXECUTION GUIDE</h1>

    <p class="explanation-text">
        Exact terminal commands to execute, benchmark, and verify every module across all 10 tutorials on Windows PowerShell or Linux/macOS terminals.
    </p>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 18%;">Module / Tutorial</th>
                <th style="width: 47%;">Execution Command</th>
                <th style="width: 35%;">Verified Behavior</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Tutorial 01</strong><br/>Open-Source LLMs</td>
                <td><code>jupyter notebook Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb</code></td>
                <td>Runs <code>distilgpt2</code> attention extraction, causal verification, and exports <code>attention_heads_visualization.png</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 02</strong><br/>Tokenization</td>
                <td><code>jupyter notebook Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb</code></td>
                <td>Executes BPE/WordPiece tokenization, MiniLM cosine-L2 proof, and exports <code>semantic_similarity_matrix.png</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 03</strong><br/>Prompt Engineering</td>
                <td><code>jupyter notebook Tutorial-03-Prompt-Engineering/tutorial_03.ipynb</code></td>
                <td>Runs 3-stage <code>PromptChain</code> and benchmarks 5 prompt paradigms on 9 queries; exports comparison chart.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 04</strong><br/>LLM Chatbot</td>
                <td><code>streamlit run Tutorial-04-LLM-Chatbot/app.py</code></td>
                <td>Launches stateful sliding-window chatbot on <code>http://localhost:8501</code> (live Gemini or offline mode).</td>
            </tr>
            <tr>
                <td><strong>Tutorial 05</strong><br/>Semantic Search</td>
                <td><code>jupyter notebook Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb</code></td>
                <td>Runs real FAISS + ChromaDB metadata filtering and 10-query AgriRAG benchmark (100% vs. 90% TF-IDF P@1).</td>
            </tr>
            <tr>
                <td><strong>Tutorial 06</strong><br/>PDF RAG System</td>
                <td><code>streamlit run Tutorial-06-PDF-RAG/app.py</code><br/><code>pytest Tutorial-06-PDF-RAG/tests -v</code></td>
                <td>Launches PyMuPDF + FAISS PDF QA dashboard; runs 3 automated ingestion &amp; retrieval tests.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 07</strong><br/>RAG Evaluation</td>
                <td><code>python Tutorial-07-RAG-Evaluation/evaluation.py</code><br/><code>pytest Tutorial-07-RAG-Evaluation/tests -v</code></td>
                <td>Computes MRR=0.8000, OOD=100%, chunk sensitivity, and runs 4 empty/threshold unit tests.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 08</strong><br/>LangChain Agent</td>
                <td><code>python Tutorial-08-LangChain-Agent/agent.py "What is sqrt(256)*5?"</code><br/><code>pytest Tutorial-08-LangChain-Agent/tests -v</code></td>
                <td>Runs bounded multi-step tool loop or deterministic fallback; executes 7 agent &amp; tool tests.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 09</strong><br/>TripMind Multi-Agent</td>
                <td><code>uvicorn Tutorial-09-Multi-Agent-API.main:app --port 8000</code><br/><code>pytest Tutorial-09-Multi-Agent-API/tests -v</code></td>
                <td>Starts 6-agent FastAPI + SQLAlchemy REST/SSE service; runs 55 automated pytest tests.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 10</strong><br/>Capstone Assistant</td>
                <td><code>streamlit run Tutorial-10-Integrated-GenAI/app.py</code><br/><code>pytest Tutorial-10-Integrated-GenAI/tests -v</code></td>
                <td>Launches Embedded or FastAPI-connected capstone UI; runs 10 integration tests.</td>
            </tr>
            <tr>
                <td><strong>Full Test Suite</strong><br/>79 Tests Total</td>
                <td><code>pytest Tutorial-06-PDF-RAG/tests Tutorial-07-RAG-Evaluation/tests Tutorial-08-LangChain-Agent/tests Tutorial-09-Multi-Agent-API/tests Tutorial-10-Integrated-GenAI/tests -v</code></td>
                <td>Executes all 79 verified unit and integration tests in ~35s offline on CPU.</td>
            </tr>
        </tbody>
    </table>

    <h1 class="section-h1" id="sec_outcomes">17. OVERALL LEARNING OUTCOMES &amp; COMPETENCY MATRIX</h1>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 24%;">Core AI Competency</th>
                <th style="width: 44%;">Verified Engineering Skills</th>
                <th style="width: 32%;">Mapped Modules</th>
            </tr>
        </thead>
        <tbody>
            <tr><td><strong>Transformers &amp; Tokenization</strong></td><td>Scaled Dot-Product Attention math, real <code>distilgpt2</code> attention extraction, BPE, WordPiece, and MiniLM metric equivalence.</td><td>Tutorial 01, Tutorial 02</td></tr>
            <tr><td><strong>Prompting &amp; Chat State</strong></td><td>Parameterized templates, 3-stage prompt chaining, real latency/validity measurement, and turn-based sliding-window memory.</td><td>Tutorial 03, Tutorial 04</td></tr>
            <tr><td><strong>Vector Databases &amp; RAG</strong></td><td><code>faiss.IndexFlatIP</code> / <code>IndexFlatL2</code>, ChromaDB metadata filtering, PyMuPDF ingestion, overlapping chunking, and OOD gating.</td><td>Tutorial 05, Tutorial 06</td></tr>
            <tr><td><strong>RAG Evaluation</strong></td><td>In-domain MRR (0.8000), Precision@4, Recall@4, separate OOD rejection, semantic grounding heuristic (&tau; = 0.65), and chunk sensitivity.</td><td>Tutorial 07</td></tr>
            <tr><td><strong>Tool-Calling &amp; Multi-Agent</strong></td><td>LangChain <code>@tool</code> Pydantic schemas, safe AST arithmetic, async 6-agent TripMind orchestration, and Capstone RAG+FactCheck API.</td><td>Tutorial 08, Tutorial 09, Tutorial 10</td></tr>
        </tbody>
    </table>

    <h1 class="section-h1" id="sec_conclusion">18. FINAL ACADEMIC CONCLUSION &amp; STUDENT SIGN-OFF</h1>

    <p class="explanation-text">
        This practical laboratory record documents the verified implementation, execution, and testing of all 10 projects in <strong>Generative and Agentic AI (GA &amp; AA)</strong>. Every Jupyter notebook (`01`&ndash;`08`) executes cleanly end-to-end on CPU without errors, all charts are produced directly from executed code, and all **79 automated pytest tests** pass across Tutorials 06 through 10.
    </p>

    <div class="meta-callout" style="margin-top: 20px; border-left: 4px solid #1e3a8a; background: #f8fafc;">
        <h4 class="sub-h4" style="margin-top: 0; color: #1e3a8a;">STUDENT DECLARATION &amp; LABORATORY ATTESTATION</h4>
        <p style="font-size: 9pt; margin-bottom: 15px;">
            I hereby declare that this practical laboratory record contains authentic implementations verified and tested by me for Seventh Semester BE in Computer Science &amp; Engineering (AIML), Section B, at The National Institute of Engineering, Mysuru, corresponding to branch <code>improvement/academic-quality-upgrade</code> in <code>rohith154-vsr/GA-TUTORIALS</code>.
        </p>

        <table style="width: 100%; border: none; margin-top: 18px;">
            <tr style="background: none;">
                <td style="width: 50%; border: none; padding: 0;">
                    <strong>Student Name:</strong> V S ROHITH<br/>
                    <strong>USN:</strong> 4NI23CI117<br/>
                    <strong>Branch &amp; Sec:</strong> BE CSE AIML, 7th Sem (Sec B)<br/>
                    <strong>Academic Year:</strong> 2026 &ndash; 2027<br/>
                    <strong>Signature:</strong> <em>V S ROHITH</em>
                </td>
                <td style="width: 50%; border: none; padding: 0; text-align: right;">
                    <strong>Faculty Evaluator:</strong> _______________________<br/>
                    <strong>Department:</strong> CSE (AI &amp; ML), NIE Mysuru<br/>
                    <strong>Marks Awarded:</strong> _____ / 50<br/>
                    <strong>Faculty Signature:</strong> _______________________
                </td>
            </tr>
        </table>
    </div>
    """
