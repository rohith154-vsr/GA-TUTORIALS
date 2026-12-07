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


def get_tut06_to_10_html():
    img_t7 = get_base64_image("Tutorial-07-RAG-Evaluation/resources/rag_evaluation_metrics.png")
    img_t8 = get_base64_image("Tutorial-08-LangChain-Agent/resources/agent_architecture_diagram.png")
    img_t9 = get_base64_image("Tutorial-09-Multi-Agent-API/resources/multi_agent_architecture.png")
    img_t10 = get_base64_image("Tutorial-10-Integrated-GenAI/resources/capstone_architecture.png")

    html = []

    # =========================================================================
    # TUTORIAL 06: PRODUCTION PDF-BASED RAG SYSTEM
    # =========================================================================
    html.append("""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut06">TUTORIAL 06: PRODUCTION PDF-BASED RAG SYSTEM</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-06-PDF-RAG/</code> &nbsp;|&nbsp;
        <strong>Artifacts:</strong> <code>rag_engine.py</code>, <code>app.py</code>, <code>tutorial_06.ipynb</code>, <code>tests/test_pdf_rag.py</code> &nbsp;|&nbsp;
        <strong>Tests:</strong> 3 / 3 Pytest Passed
    </div>

    <div class="concept-box">
        <strong>Production Pipeline Architecture:</strong> Both the Streamlit UI (<code>app.py</code>) and Jupyter walkthrough (<code>tutorial_06.ipynb</code>) share one modular <code>rag_engine.py</code>: PyMuPDF extraction &rarr; sliding-window overlap chunking &rarr; <code>SentenceTransformer('all-MiniLM-L6-v2')</code> embeddings &rarr; <code>faiss.IndexFlatIP</code> &rarr; Gemini 2.0 Flash / Extractive Fallback with page citations.
    </div>

    <h3 class="program-h3" id="tut06_p1">Program 6.1: Shared PyMuPDF Extraction &amp; Overlapping Chunking</h3>
    <p class="explanation-text">Extracts page-attributed text from <code>sample_documents/sample_ai_overview.pdf</code> via <code>pymupdf</code> (rejecting empty/corrupt byte payloads) and segments text with configurable character overlap to prevent cross-boundary proposition loss.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-06-PDF-RAG/rag_engine.py (Lines 29-79)</span>
        <div class="code-container">def extract_pdf_pages(file_bytes: bytes) -&gt; List[Dict]:
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages = []
    try:
        for page_num in range(len(doc)):
            cleaned = clean_text(doc[page_num].get_text())
            if cleaned:
                pages.append({"page": page_num + 1, "text": cleaned})
    finally:
        doc.close()
    if not pages:
        raise ValueError("No extractable text found in the PDF document.")
    return pages</div>
        <div class="output-container">Extracted 4 pages from sample_documents\\sample_ai_overview.pdf:
  Page 1: 563 chars | Preview: Advances in Generative AI and Autonomous Agent Architectures Abstract: Larg...
  Page 2: 473 chars | Preview: Section 2: Document Chunking and Boundary Preservation When documents are s...
Created 8 overlapping chunks (chunk_size=350, overlap=80).
  Chunk #2 | Page 2 | chars [0:350] -&gt; Section 2: Document Chunking and Boundary Preservation When documents ...</div>
    </div>

    <h3 class="program-h3" id="tut06_p2">Program 6.2: Genuine FAISSDenseIndex Retrieval &amp; Page Citations</h3>
    <p class="explanation-text">Builds a real L2-normalized <code>faiss.IndexFlatIP</code> index over 384-dimensional chunk vectors using <code>get_sentence_embedding_dimension()</code> cleanly (no deprecation warnings) and returns top-K scored page citations.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-06-PDF-RAG/rag_engine.py (FAISSDenseIndex) &amp; tutorial_06.ipynb (Cell 9)</span>
        <div class="code-container">class FAISSDenseIndex:
    def __init__(self, embedder: SentenceTransformer = None, model_name: str = "all-MiniLM-L6-v2"):
        self.embedder = embedder or SentenceTransformer(model_name)
        self.dim = getattr(self.embedder, "get_embedding_dimension", self.embedder.get_sentence_embedding_dimension)()
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks: List[Dict] = []</div>
        <div class="output-container">FAISS IndexFlatIP ready: 8 vectors of dimension 384.

QUESTION: 'What is the purpose of sliding-window chunk overlap in document chunking?'
ANSWER:
Based on **[Page 2]**, Section 2: Document Chunking and Boundary Preservation
When documents are segmented into fixed-size chunks without overlap, critical semantic
propositions that span across the split boundary are fragmented...
*(Offline Extractive Synthesis — Chunk #2, Cosine Similarity: `0.8076`)*</div>
    </div>

    <h3 class="program-h3" id="tut06_p3">Program 6.3: Cosine-Threshold OOD Rejection &amp; Automated Tests</h3>
    <p class="explanation-text">Rejects out-of-domain queries whose top FAISS cosine similarity falls below threshold (e.g., <code>"How is a car built?"</code> &rarr; <code>"I could not find the answer in the uploaded document."</code>) and verifies all error-handling and retrieval invariants via <code>pytest</code>.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-06-PDF-RAG/tests/test_pdf_rag.py</span>
        <div class="output-container">tests/test_pdf_rag.py::test_sample_pdf_extraction_and_chunking PASSED    [ 33%]
tests/test_pdf_rag.py::test_invalid_pdf_raises_value_error PASSED        [ 66%]
tests/test_pdf_rag.py::test_faiss_retrieval_and_ood_rejection PASSED     [100%]
============================= 3 passed in 15.94s ==============================</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 07: RAG EVALUATION & HALLUCINATION ANALYSIS
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut07">TUTORIAL 07: RAG EVALUATION &amp; HALLUCINATION ANALYSIS</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-07-RAG-Evaluation/</code> &nbsp;|&nbsp;
        <strong>Artifacts:</strong> <code>evaluation.py</code>, <code>eval_dataset.json</code>, <code>tutorial_07.ipynb</code> &nbsp;|&nbsp;
        <strong>Tests:</strong> 4 / 4 Pytest Passed
    </div>

    <div class="concept-box">
        <strong>Academic Transparency:</strong> Standard in-domain retrieval metrics compute <code>MRR = (1 / N<sub>in</sub>) &Sigma; 1 / rank<sub>i</sub></code> strictly over answerable queries (N=5), reporting OOD rejection accuracy separately (N=1, cosine threshold <code>0.30</code>). Claim grounding uses an embedding cosine heuristic (<code>&tau; = 0.65</code>) explicitly labeled as a <em>Semantic Grounding Estimate</em> rather than formal NLI entailment.
    </div>

    <h3 class="program-h3" id="tut07_p1">Program 7.1: SentenceTransformer + FAISS Evaluation Pipeline</h3>
    <p class="explanation-text">Loads <code>eval_dataset.json</code> (<code>EVAL-01..EVAL-05</code> in-domain + <code>EVAL-06</code> OOD negative control) and indexes all 8 chunks with <code>all-MiniLM-L6-v2</code> and <code>faiss.IndexFlatIP</code>, handling empty retrievals explicitly.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-07-RAG-Evaluation/evaluation.py &amp; tutorial_07.ipynb</span>
        <div class="code-container">def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -&gt; float:
    v1, v2 = np.asarray(v1).flatten(), np.asarray(v2).flatten()
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return float(np.dot(v1, v2) / (norm1 * norm2)) if (norm1 != 0 and norm2 != 0) else 0.0</div>
        <div class="output-container">=== EMPIRICAL EVALUATION RESULTS MATRIX ===
     ID Target Chunk      Top Chunk  Top Sim Precision@4 Recall@4 Reciprocal Rank  Context Relevance %  In-Domain Correctness
EVAL-01     Chunk #2 Chunk #2 (P.2)    0.779        0.25      1.0             1.0                 77.9                  57.1%
EVAL-02     Chunk #4 Chunk #4 (P.3)    0.466        0.25      1.0             1.0                 46.6                  50.5%
EVAL-03     Chunk #6 Chunk #7 (P.4)    0.748        0.25      1.0             0.5                 74.8                  82.4%
EVAL-04     Chunk #0 Chunk #5 (P.3)    0.356        0.25      1.0             0.5                 35.6                  20.4%
EVAL-05     Chunk #2 Chunk #2 (P.2)    0.487        0.25      1.0             1.0                 48.7                  32.7%
EVAL-06   None (OOD) Chunk #1 (P.1)    0.218         N/A      N/A       N/A (OOD)                 21.8         97.0% (Reject)</div>
    </div>

    <h3 class="program-h3" id="tut07_p2">Program 7.2: In-Domain MRR (0.8000) &amp; Threshold OOD Rejection (100%)</h3>
    <p class="explanation-text">Reports aggregate retrieval quality separately from OOD rejection and distinguishes <code>In-Domain Answer Correctness (48.62%, N=5)</code> from overall correctness (<code>56.68%</code> incl. OOD) so exact-rejection phrasing does not mask generation gaps.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-07-RAG-Evaluation/evaluation.py &amp; tests/test_empty_retrieval.py</span>
        <div class="output-container">In-Domain Queries (N=5):
  Mean Reciprocal Rank (MRR)   : 0.8000
  Mean Retrieval Recall@4      : 100.00%
  Mean Retrieval Precision@4   : 25.00%
OOD Queries (N=1):
  OOD Rejection Accuracy       : 100.00% (top_sim = 0.218 &lt; 0.30)
Generation &amp; Grounding Estimates:
  Mean Context Relevance       : 50.90%
  In-Domain Answer Correctness : 48.62% (N=5)
  Overall Answer Correctness   : 56.68% (incl. OOD)
  Semantic Grounding Estimate  : 100.00%

Pytest (tests/test_empty_retrieval.py): 4 passed in 14.86s</div>
    </div>

    <h3 class="program-h3" id="tut07_p3">Program 7.3: Semantic Grounding Estimate &amp; Chunk-Size Sensitivity</h3>
    <p class="explanation-text">Re-chunks the source corpus dynamically at <code>250</code>, <code>500</code>, and <code>1000</code> characters and measures empirical retrieval trade-offs via live FAISS queries: fine-grained 250-char chunks maximize Precision@4 (<code>25.0%</code>) and Context Relevance (<code>52.2%</code>).</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-07-RAG-Evaluation/tutorial_07.ipynb (Cells 7 &amp; 8)</span>
        <div class="output-container">=== EMPIRICAL CHUNK-SIZE SENSITIVITY TABLE ===
Chunk Size  Total Chunks  Retrieval Precision@4 %  Retrieval Recall@4 %  Context Relevance %  Semantic Grounding Est %
 250 Chars            12                     25.0                  75.0                 52.2                     100.0
 500 Chars             6                     18.8                  75.0                 41.9                     100.0
1000 Chars             3                     18.8                  75.0                 27.6                     100.0</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t7}" alt="Tutorial 07 Evaluation Metrics Chart" />
        <div class="diagram-caption">Figure 7.1: Empirical RAG Evaluation Dashboard generated by <code>evaluation.py</code> (<code>resources/rag_evaluation_metrics.png</code>).</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 08: AUTONOMOUS AI AGENT USING LANGCHAIN
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut08">TUTORIAL 08: AUTONOMOUS AI AGENT USING LANGCHAIN</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-08-LangChain-Agent/</code> &nbsp;|&nbsp;
        <strong>Artifacts:</strong> <code>tools.py</code>, <code>agent.py</code>, <code>tutorial_08.ipynb</code> &nbsp;|&nbsp;
        <strong>Tests:</strong> 7 / 7 Pytest Passed
    </div>

    <div class="concept-box">
        <strong>Security &amp; Reasoning Control:</strong> Arithmetic tool execution replaces unsafe <code>eval()</code> with a strict whitelisted Python AST evaluator (<code>ast.parse(..., mode='eval')</code>) blocking arbitrary attribute/import calls, while LangChain <code>bind_tools()</code> enforces typed Pydantic parameter schemas.
    </div>

    <h3 class="program-h3" id="tut08_p1">Program 8.1: @tool Definitions with Pydantic Schemas &amp; Safe AST Math</h3>
    <p class="explanation-text">Defines <code>calculate</code> (AST math), <code>academic_search</code> (local AI/CS knowledge lookup), and <code>get_weather</code> (sample demonstration weather lookup with explicit unsupported-city handling and punctuation/case normalization).</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-08-LangChain-Agent/tools.py &amp; tutorial_08.ipynb (Cell 3)</span>
        <div class="code-container">@tool("calculate", args_schema=CalculatorInput)
def calculate(expression: str) -&gt; str:
    clean_expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    tree = ast.parse(clean_expr, mode='eval')
    result = _safe_eval(tree.body)
    return f"Calculation Result: {{clean_expr}} = {{result}}"</div>
        <div class="output-container">Calculation Result: 144 / 12 + 25 * 4 = 112.0
Calculation Error: Unable to evaluate '__import__('os').system('echo bad')'. Reason: Unsupported function call: None
[SAMPLE DATA - Demonstration Weather Lookup for Bangalore]: 24°C | Partly Cloudy | Humidity: 62%
[SAMPLE DATA - Lookup Unavailable]: Weather sample data is not available for 'Berlin'.</div>
    </div>

    <h3 class="program-h3" id="tut08_p2">Program 8.2: Bounded Multi-Step Tool-Calling Loop</h3>
    <p class="explanation-text">In live mode (<code>ChatGoogleGenerativeAI</code> on <code>gemini-2.0-flash</code>), executes a bounded multi-step loop (<code>max_iterations=5</code>) converting LLM <code>tool_calls</code> into executed <code>ToolMessage</code> feedback turns until a verified text answer is produced.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-08-LangChain-Agent/agent.py</span>
        <div class="code-container">class AutonomousAgent:
    def __init__(self, tools: Optional[List[Any]] = None):
        self.tools_list = tools or ALL_TOOLS
        self.tool_map = {{t.name: t for t in self.tools_list}}
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")</div>
    </div>

    <h3 class="program-h3" id="tut08_p3">Program 8.3: Transparent Deterministic Fallback &amp; Pytest Verification</h3>
    <p class="explanation-text">When no Gemini key is configured, transparently labels execution as <code>[MODE: DETERMINISTIC HEURISTIC FALLBACK]</code> and passes all 7 automated pytest checks covering AST math safety, substring city checks, fallback routing, and multi-step tool loops.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-08-LangChain-Agent/tests/test_agent.py</span>
        <div class="output-container">tests/test_agent.py::test_calculate_valid_arithmetic PASSED              [ 14%]
tests/test_agent.py::test_calculate_invalid_expressions PASSED           [ 28%]
tests/test_agent.py::test_city_name_handling_no_substring_corruption PASSED [ 42%]
tests/test_agent.py::test_academic_search_known_and_unknown PASSED       [ 57%]
tests/test_agent.py::test_agent_offline_fallback_dispatch PASSED         [ 71%]
tests/test_agent.py::test_agent_multi_step_live_loop_and_list_content PASSED [ 85%]
tests/test_agent.py::test_extract_text_content_variants PASSED           [100%]
============================== 7 passed in 0.40s ==============================</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t8}" alt="Tutorial 08 Agent Architecture" />
        <div class="diagram-caption">Figure 8.1: LangChain Tool-Calling Agent Architecture (<code>resources/agent_architecture_diagram.png</code>).</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 09: MULTI-AGENT WORKFLOW & API INTEGRATION (TRIPMIND AI)
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut09">TUTORIAL 09: MULTI-AGENT WORKFLOW &amp; API INTEGRATION (TRIPMIND AI)</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-09-Multi-Agent-API/</code> &nbsp;|&nbsp;
        <strong>Entrypoint:</strong> <code>main.py</code> (FastAPI + SQLAlchemy Async) &nbsp;|&nbsp;
        <strong>Tests:</strong> 55 / 55 Pytest Passed
    </div>

    <div class="concept-box">
        <strong>Orchestration &amp; Grounding Integrity:</strong> TripMind AI runs 5 specialized intelligence agents concurrently (<code>asyncio.gather</code>) followed by the central <code>Travel Coordinator Agent</code>, using real Open-Meteo / Wikipedia / Nominatim / RESTCountries services and explicit <code>data_source</code> provenance markers when deterministic fallbacks engage.
    </div>

    <h3 class="program-h3" id="tut09_p1">Program 9.1: Six Specialized Micro-Agents &amp; Anti-Fabrication Controls</h3>
    <p class="explanation-text">Separates travel intelligence into Destination Research, Weather Intelligence, Local Discovery, Budget Management, Itinerary Planning, and the Travel Coordinator, tracking failed/skipped steps honestly without hallucinating synthetic live hotel or weather quotes.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-09-Multi-Agent-API/agents/coordinator.py (AGENT_CONFIGS)</span>
        <div class="code-container">AGENT_CONFIGS = [
    {{"name": "destination_research", "display_name": "Destination Research Agent", "module": destination_agent}},
    {{"name": "weather_intelligence", "display_name": "Weather Intelligence Agent", "module": weather_agent}},
    {{"name": "local_discovery",      "display_name": "Local Discovery Agent",      "module": local_discovery_agent}},
    {{"name": "budget_management",    "display_name": "Budget Management Agent",    "module": budget_agent}},
    {{"name": "itinerary_planning",   "display_name": "Itinerary Planning Agent",   "module": itinerary_agent}},
]</div>
    </div>

    <h3 class="program-h3" id="tut09_p2">Program 9.2: Asyncio Coordinator &amp; SQLAlchemy Persistence</h3>
    <p class="explanation-text">Persists structured trip state, per-agent execution logs (<code>AgentStatus</code>), and JSON synthesis plans in SQLite via async SQLAlchemy anchored inside <code>Tutorial-09-Multi-Agent-API/tripmind.db</code> (safe timezone-aware ISO timestamps).</p>
    <div class="diagram-box">
        <img src="{img_t9}" alt="Tutorial 09 Multi-Agent Architecture" />
        <div class="diagram-caption">Figure 9.1: TripMind AI Asynchronous 6-Agent Orchestration &amp; FastAPI Architecture (<code>resources/multi_agent_architecture.png</code>).</div>
    </div>

    <h3 class="program-h3" id="tut09_p3">Program 9.3: FastAPI REST / SSE Routes &amp; 55-Test Pytest Suite</h3>
    <p class="explanation-text">Exposes REST planning endpoints, Server-Sent Events (SSE) progress streaming, health checks (<code>/api/health</code>), and passes all 55 unit and integration tests across agents, external service parsers, database models, and API contracts.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-09-Multi-Agent-API/tests/</span>
        <div class="output-container">tests/test_ooty_and_quality.py::test_ooty_weather_dates_and_provenance PASSED [ 81%]
tests/test_ooty_and_quality.py::test_coordinator_fallback_completion_count PASSED [ 87%]
tests/test_services.py::test_fallback_generator_weather PASSED           [ 94%]
tests/test_services.py::test_currency_same_currency PASSED               [100%]
======================= 55 passed, 3 warnings in 20.93s =======================</div>
    </div>
    """)

    # =========================================================================
    # TUTORIAL 10: INTEGRATED GENERATIVE AI APPLICATION (CAPSTONE PROJECT)
    # =========================================================================
    html.append(f"""
    <div class="page-break"></div>
    <h2 class="tutorial-h2" id="tut10">TUTORIAL 10: INTEGRATED GENERATIVE AI APPLICATION (CAPSTONE PROJECT)</h2>
    <div class="meta-callout">
        <strong>Directory:</strong> <code>Tutorial-10-Integrated-GenAI/</code> &nbsp;|&nbsp;
        <strong>Artifacts:</strong> <code>app.py</code>, <code>api/main.py</code>, <code>agents/*</code>, <code>vector_db/faiss_index.py</code> &nbsp;|&nbsp;
        <strong>Tests:</strong> 10 / 10 Pytest Passed
    </div>

    <div class="concept-box">
        <strong>Unified Full-Stack Capstone:</strong> Integrates PDF chunking, FAISS dense indexing, Gemini JSON task routing + AST arithmetic tooling, lexical claim grounding verification, a FastAPI backend, and a Streamlit UI capable of running either in <em>Embedded Engine</em> mode or connected directly via HTTP to the <em>FastAPI REST Service</em>.
    </div>

    <h3 class="program-h3" id="tut10_p1">Program 10.1: Validated PyMuPDF Chunker &amp; FAISS IndexFlatIP</h3>
    <p class="explanation-text">Validates uploaded PDF bytes strictly (returning HTTP <code>400</code> on malformed/empty PDFs), splits pages with validated overlap parameters, and builds a 384-dimensional FAISS index with explicit dimension &amp; empty-index guards.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-10-Integrated-GenAI/agents/rag_agent.py</span>
        <div class="code-container">class RAGRetrievalAgent:
    def retrieve(self, query: str, top_k: int = 4) -&gt; Dict:
        results = self.indexer.search(query, top_k=top_k)
        citations = [{{"page": r["chunk"]["page"], "chunk_id": r["chunk"]["chunk_id"], "similarity": r["similarity"]}} for r in results]
        return {{"agent": "rag_retrieval_agent", "context": ..., "citations": citations, "num_retrieved": len(results)}}</div>
    </div>

    <h3 class="program-h3" id="tut10_p2">Program 10.2: Coordinator Agent (top_k Propagation &amp; AST Math)</h3>
    <p class="explanation-text">Routes hybrid analytical + document queries transparently (<code>llm_assisted_json_routing</code> or <code>deterministic_fallback_routing</code>), propagates caller <code>top_k</code> end-to-end across Streamlit, FastAPI, and <code>RAGRetrievalAgent</code>, and evaluates compound AST math (<code>*</code>, <code>^</code>, nested parentheses).</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-10-Integrated-GenAI/agents/coordinator_agent.py</span>
        <div class="code-container">def run_workflow(self, query: str, top_k: int = 3) -&gt; Dict:
    # 1. Intent Routing (Live Gemini JSON router or deterministic regex fallback)
    # 2. RAG Retrieval Agent (strictly honors top_k)
    # 3. Tool Execution Agent (safe AST arithmetic evaluation if math needed)
    # 4. Response Synthesis (Gemini 2.0 Flash or grounded offline extractive fallback)
    # 5. FactCheckAgent lexical claim verification</div>
    </div>

    <h3 class="program-h3" id="tut10_p3">Program 10.3: Fact-Check Verifier, Connected UI/API &amp; 10 Tests</h3>
    <p class="explanation-text">Verifies draft sentences with lexical word-overlap heuristics while exempting verified AST tool calculations and OOD negative rejections, and passes all 10 integration tests covering chunking, FAISS dimension checks, Coordinator end-to-end routing, and FastAPI endpoints.</p>
    <div class="avoid-break">
        <span class="file-tag">Tutorial-10-Integrated-GenAI/tests/test_integration.py</span>
        <div class="output-container">tests/test_integration.py::test_chunking_and_overlap PASSED              [ 10%]
tests/test_integration.py::test_vector_indexing_and_retrieval PASSED     [ 20%]
tests/test_integration.py::test_vector_dimension_validation PASSED       [ 30%]
tests/test_integration.py::test_empty_faiss_index_handling PASSED        [ 40%]
tests/test_integration.py::test_tool_execution_agent_expressions PASSED  [ 50%]
tests/test_integration.py::test_fact_check_agent_context_tool_and_ood PASSED [ 60%]
tests/test_integration.py::test_coordinator_agent_end_to_end_and_top_k PASSED [ 70%]
tests/test_integration.py::test_coordinator_conceptual_query_without_math PASSED [ 80%]
tests/test_integration.py::test_pdf_extraction_rejects_invalid_bytes PASSED [ 90%]
tests/test_integration.py::test_fastapi_endpoints_and_top_k PASSED       [100%]
======================= 10 passed, 1 warning in 24.49s ========================</div>
    </div>

    <div class="diagram-box">
        <img src="{img_t10}" alt="Tutorial 10 Capstone Architecture" />
        <div class="diagram-caption">Figure 10.1: Capstone Intelligent Knowledge Assistant System Architecture (<code>resources/capstone_architecture.png</code>).</div>
    </div>
    """)

    return "\n".join(html)
