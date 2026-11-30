"""
Conclusion, Commands Guide, and Learning Outcomes Sections
"""

def get_conclusion_html():
    return """
    <!-- ===================================================================== -->
    <!-- SECTION 16: EXECUTION GUIDE                                           -->
    <!-- ===================================================================== -->
    <div class="page-break"></div>
    <h1 class="section-h1" id="sec_commands">16. IMPORTANT COMMANDS AND EXECUTION GUIDE</h1>

    <p class="explanation-text">
        This reference guide summarizes the exact terminal CLI commands required to execute, inspect, benchmark, and deploy every laboratory project across all 10 tutorials in the repository.
    </p>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 18%;">Module / Tutorial</th>
                <th style="width: 47%;">Execution Command (PowerShell / Terminal)</th>
                <th style="width: 35%;">Expected Operational Behavior</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Tutorial 01</strong><br/>Open-Source LLMs</td>
                <td><code>jupyter notebook Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb</code></td>
                <td>Executes self-attention tensor math and exports <code>attention_heads_visualization.png</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 02</strong><br/>Tokenization</td>
                <td><code>jupyter notebook Tutorial-02-Tokenization-Embeddings/tutorial_02.ipynb</code></td>
                <td>Performs BPE merges and generates <code>semantic_similarity_matrix.png</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 03</strong><br/>Prompt Engineering</td>
                <td><code>jupyter notebook Tutorial-03-Prompt-Engineering/tutorial_03.ipynb</code></td>
                <td>Benchmarks 5 prompt paradigms and exports <code>prompt_evaluation_comparison.png</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 04</strong><br/>LLM Chatbot</td>
                <td><code>streamlit run Tutorial-04-LLM-Chatbot/app.py</code></td>
                <td>Launches interactive web chatbot dashboard on <code>http://localhost:8501</code>.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 05</strong><br/>Semantic Search</td>
                <td><code>jupyter notebook Tutorial-05-Semantic-Search-FAISS/tutorial_05.ipynb</code></td>
                <td>Benchmarks TF-IDF vs. FAISS and generates comparison chart.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 06</strong><br/>PDF RAG System</td>
                <td><code>streamlit run Tutorial-06-PDF-RAG/app.py</code></td>
                <td>Launches PDF document upload, chunking, and grounded page-cited QA dashboard.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 07</strong><br/>RAG Evaluation</td>
                <td><code>python Tutorial-07-RAG-Evaluation/evaluation.py</code></td>
                <td>Executes benchmark evaluation, prints MRR/OOD table, and saves metric charts.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 08</strong><br/>LangChain Agent</td>
                <td><code>python Tutorial-08-LangChain-Agent/agent.py "What is sqrt(256)*5?"</code></td>
                <td>Dispatches autonomous LLM tool selection or verified deterministic fallback.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 09</strong><br/>TripMind Multi-Agent</td>
                <td><code>uvicorn Tutorial-09-Multi-Agent-API.main:app --port 8000</code><br/><code>pytest Tutorial-09-Multi-Agent-API/tests -q</code></td>
                <td>Starts FastAPI server on port 8000; runs 54 automated pytest tests.</td>
            </tr>
            <tr>
                <td><strong>Tutorial 10</strong><br/>Capstone Assistant</td>
                <td><code>streamlit run Tutorial-10-Integrated-GenAI/app.py</code><br/><code>pytest Tutorial-10-Integrated-GenAI/tests -v</code></td>
                <td>Launches full-stack capstone UI; runs 9 comprehensive integration tests.</td>
            </tr>
            <tr>
                <td><strong>Full Test Suite</strong><br/>Quality Assurance</td>
                <td><code>pytest Tutorial-07-RAG-Evaluation/tests Tutorial-09-Multi-Agent-API/tests Tutorial-10-Integrated-GenAI/tests -v</code></td>
                <td>Runs consolidated 67-test automated test suite across all modules synchronously.</td>
            </tr>
        </tbody>
    </table>

    <!-- ===================================================================== -->
    <!-- SECTION 17: LEARNING OUTCOMES                                         -->
    <!-- ===================================================================== -->
    <h1 class="section-h1" id="sec_outcomes">17. OVERALL LEARNING OUTCOMES &amp; COMPETENCY MATRIX</h1>

    <p class="explanation-text">
        Upon completion of the 10 mandatory laboratory projects in Generative and Agentic AI (Course Code: 23AI701), the student has demonstrated rigorous theoretical mastery and hands-on software engineering competency across the following foundational domains:
    </p>

    <table class="academic-table">
        <thead>
            <tr>
                <th style="width: 25%;">Core AI Competency</th>
                <th style="width: 40%;">Practical Skills Developed &amp; Verified</th>
                <th style="width: 35%;">Mapped Tutorial Modules</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Attention &amp; Representation</strong></td>
                <td>Implemented Scaled Dot-Product Attention from first principles, Multi-Head projections, subword tokenization (BPE/WordPiece), and dense geometric embedding projections.</td>
                <td>Tutorial 01, Tutorial 02</td>
            </tr>
            <tr>
                <td><strong>Prompt Architecture &amp; State</strong></td>
                <td>Formulated Few-Shot exemplars, JSON schema constraints, sequential prompt decomposition chains, and sliding-window conversational memory management.</td>
                <td>Tutorial 03, Tutorial 04</td>
            </tr>
            <tr>
                <td><strong>High-Performance Vector Search</strong></td>
                <td>Constructed dense vector indices with FAISS (<code>IndexFlatIP</code>, <code>IndexFlatL2</code>) and ChromaDB; verified unit-norm cosine similarity equivalence over classical lexical TF-IDF.</td>
                <td>Tutorial 02, Tutorial 05</td>
            </tr>
            <tr>
                <td><strong>Production RAG &amp; Provenance</strong></td>
                <td>Engineered end-to-end PDF document ingestion with PyMuPDF, sliding-window chunk overlap (80-150 chars), augmented prompt synthesis, and verifiable page-level citations.</td>
                <td>Tutorial 06, Tutorial 10</td>
            </tr>
            <tr>
                <td><strong>RAG Quality &amp; Hallucination Audits</strong></td>
                <td>Constructed quantitative evaluation pipelines calculating in-domain MRR, Precision@K, Recall@K, Context Relevance, Semantic Grounding Estimates, and OOD negative controls.</td>
                <td>Tutorial 07, Tutorial 10</td>
            </tr>
            <tr>
                <td><strong>Autonomous Agent Tool-Calling</strong></td>
                <td>Developed ReAct decision loops with LangChain v0.2+, Pydantic schema validation, safe Python AST math execution, local demonstration lookups, and transparent fallback modes.</td>
                <td>Tutorial 08, Tutorial 10</td>
            </tr>
            <tr>
                <td><strong>Multi-Agent Graph Orchestration</strong></td>
                <td>Designed asynchronous multi-agent task graphs with Python <code>asyncio</code>, central coordinator delegation, SQLite state persistence, and production FastAPI REST endpoints.</td>
                <td>Tutorial 09, Tutorial 10</td>
            </tr>
        </tbody>
    </table>

    <!-- ===================================================================== -->
    <!-- SECTION 18: CONCLUSION                                                -->
    <!-- ===================================================================== -->
    <h1 class="section-h1" id="sec_conclusion">18. FINAL ACADEMIC CONCLUSION &amp; STUDENT SIGN-OFF</h1>

    <p class="explanation-text">
        The completion of this comprehensive practical laboratory record marks the successful implementation, empirical benchmarking, and automated verification of all 10 projects required for the subject <strong>Generative and Agentic AI (GA &amp; AA)</strong>.
    </p>

    <p class="explanation-text">
        Every tutorial in the <code>GA-TUTORIALS</code> repository reflects production software standards: genuine SentenceTransformer dense embeddings (<code>all-MiniLM-L6-v2</code>), exact FAISS vector similarity search, mathematically standard Mean Reciprocal Rank ($MRR = 0.8000$) calculated strictly over in-domain queries with separate out-of-domain negative rejection ($100\\%$ accuracy), modern LangChain tool-calling architecture, and an asynchronous multi-agent travel intelligence engine verified via 54 automated pytest tests.
    </p>

    <p class="explanation-text">
        The Capstone Project (Tutorial 10) successfully synthesizes all preceding laboratory concepts into an integrated Intelligent Knowledge Assistant, featuring sliding-window chunk overlap, strict dimension-validated FAISS vector indexing, coordinator task routing, AST arithmetic execution, lexical grounding verification, and dual production interfaces (FastAPI and Streamlit).
    </p>

    <div class="meta-callout" style="margin-top: 25px; border-left: 4px solid #1e3a8a; background: #f8fafc;">
        <h4 class="sub-h4" style="margin-top: 0; color: #1e3a8a;">STUDENT DECLARATION &amp; LABORATORY ATTESTATION</h4>
        <p style="font-size: 9pt; margin-bottom: 15px;">
            I hereby declare that this practical laboratory record contains authentic, verified implementations developed and tested by me as part of the curriculum for the Seventh Semester Bachelor of Engineering (BE) in Computer Science &amp; Engineering (AIML), Section B, at The National Institute of Engineering, Mysuru. All source codes and test outputs correspond directly to GitHub commit <code>91ab7c4</code> in the repository <code>rohith154-vsr/GA-TUTORIALS</code>.
        </p>

        <table style="width: 100%; border: none; margin-top: 20px;">
            <tr style="background: none;">
                <td style="width: 50%; border: none; padding: 0;">
                    <strong>Student Name:</strong> V S ROHITH<br/>
                    <strong>USN:</strong> 4NI23CI117<br/>
                    <strong>Branch &amp; Sec:</strong> BE CSE AIML, 7th Sem (Sec B)<br/>
                    <strong>Date:</strong> November 30, 2026<br/>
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
