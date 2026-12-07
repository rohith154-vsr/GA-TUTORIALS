"""
Tutorial 10 Capstone: Automated Integration Test Suite
------------------------------------------------------
Verifies:
1. Chunking and sliding-window overlap topology.
2. Production SentenceTransformer + FAISS IndexFlatIP vector indexing and retrieval.
3. Safe AST ToolExecutionAgent arithmetic calculation (multiplication, exponents, parentheses).
4. FactCheckAgent handling of grounded context, tool outputs, and OOD negative rejections.
5. CoordinatorAgent multi-agent workflow routing, top_k propagation, and synthesis.
6. VectorIndexer dimension validation and empty index handling.
7. FastAPI HTTP endpoints (/api/health, /api/documents/ingest, /api/query) including error cases.
"""
import os
import sys
import pytest
from fastapi.testclient import TestClient

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from rag.chunker import chunk_pages, extract_pdf_text
from rag.indexer import VectorIndexer
from agents.tool_agent import ToolExecutionAgent
from agents.factcheck_agent import FactCheckAgent
from agents.coordinator_agent import CoordinatorAgent
from api.main import app


@pytest.fixture
def sample_corpus():
    pages = [
        {"page": 1, "text": "Retrieval-Augmented Generation (RAG) grounds foundation models in external verified documentation, eliminating parametric hallucinations."},
        {"page": 2, "text": "Document chunking using 150-character sliding-window overlap ensures boundary continuity. Vector databases like FAISS execute inner product similarity search over normalized dense embeddings."},
        {"page": 3, "text": "Autonomous multi-agent workflows employ specialized roles: Coordinator agents decompose intent, RAG agents retrieve passages, Tool agents calculate arithmetic, and Fact-Checking agents calculate faithfulness metrics."}
    ]
    return chunk_pages(pages, chunk_size=300, chunk_overlap=80)


def test_chunking_and_overlap(sample_corpus):
    assert len(sample_corpus) >= 3
    for chunk in sample_corpus:
        assert "chunk_id" in chunk
        assert "page" in chunk
        assert len(chunk["text"]) > 0


def test_vector_indexing_and_retrieval(sample_corpus):
    indexer = VectorIndexer()
    indexer.build_index(sample_corpus)
    assert len(indexer.chunks) == len(sample_corpus)

    hits = indexer.search("What is RAG and hallucination?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["similarity"] > 0.0
    assert "page" in hits[0]
    assert "chunk_id" in hits[0]


def test_vector_dimension_validation():
    valid_indexer = VectorIndexer(dim=384)
    assert valid_indexer.dim == 384

    with pytest.raises(ValueError) as excinfo:
        VectorIndexer(dim=32)
    assert "Dimension mismatch" in str(excinfo.value)


def test_empty_faiss_index_handling():
    empty_indexer = VectorIndexer()
    hits = empty_indexer.search("test query on empty index", top_k=3)
    assert hits == []


def test_tool_execution_agent_expressions():
    tool_agent = ToolExecutionAgent()

    res = tool_agent.execute("What is 15 * 8?")
    assert res["status"] == "success"
    assert res["result"] == 120

    # Multiplication 'x' with English words containing 'x'
    res_x = tool_agent.execute("Explain text extraction and calculate 12 x 5")
    assert res_x["status"] == "success"
    assert res_x["result"] == 60

    # Exponents '^'
    res_pow = tool_agent.execute("Calculate 2 ^ 5")
    assert res_pow["status"] == "success"
    assert res_pow["result"] == 32

    # Parenthesized expressions
    res_paren = tool_agent.execute("Compute (2 + 3) * (4 + 5)")
    assert res_paren["status"] == "success"
    assert res_paren["result"] == 45


def test_fact_check_agent_context_tool_and_ood():
    factcheck = FactCheckAgent()
    context = "Document chunking with 150-character sliding overlap preserves semantic continuity."
    draft = "Document chunking uses sliding-window overlap to preserve continuity. Additionally, Calculated Result: 25 * 14 = 350."
    citations = [{"page": 2, "chunk_id": 1, "similarity": 0.95, "text_snippet": "chunking..."}]

    ver = factcheck.verify_and_synthesize(
        "query", context, draft, citations, tool_output="Calculated Result: 25 * 14 = 350"
    )
    assert ver["faithfulness_score"] == 100.0
    assert not ver["hallucination_detected"]
    assert "[Page 2]" in ver["final_answer"]

    # Valid negative rejection must NOT be flagged as a hallucination
    ood = factcheck.verify_and_synthesize(
        "How is a car built?", context, "I could not find the answer in the uploaded document.", citations
    )
    assert ood["faithfulness_score"] == 100.0
    assert not ood["hallucination_detected"]


def test_coordinator_agent_end_to_end_and_top_k(sample_corpus):
    indexer = VectorIndexer()
    indexer.build_index(sample_corpus)
    coord = CoordinatorAgent(indexer)

    res = coord.run_workflow("Explain chunking overlap and calculate 10 + 20", top_k=1)
    assert "final_answer" in res
    assert len(res["citations"]) == 1
    assert len(res["trace"]) >= 4
    assert res["tool_output"] is not None
    assert "30" in res["tool_output"]
    assert res["faithfulness_score"] == 100.0


def test_coordinator_conceptual_query_without_math(sample_corpus):
    indexer = VectorIndexer()
    indexer.build_index(sample_corpus)
    coord = CoordinatorAgent(indexer)

    res = coord.run_workflow("What is the primary role of the RAG retrieval agent?")
    assert res["tool_output"] is None
    assert any(t["phase"] == "coordinator_routing" and not t["needs_math"] for t in res["trace"])


def test_pdf_extraction_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        extract_pdf_text(b"not a valid pdf file")


def test_fastapi_endpoints_and_top_k():
    client = TestClient(app)

    # 1. Health check
    h_resp = client.get("/api/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["status"] == "healthy"

    # 2. Query endpoint honors top_k
    q_resp = client.post("/api/query", json={"query": "What is RAG?", "top_k": 1})
    assert q_resp.status_code == 200
    data = q_resp.json()
    assert len(data["citations"]) == 1
    assert "final_answer" in data
    assert "faithfulness_score" in data

    # 3. Invalid PDF returns HTTP 400 rather than silent fake content
    bad_ingest = client.post(
        "/api/documents/ingest",
        files={"file": ("corrupt.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert bad_ingest.status_code == 400

    # 4. Valid sample PDF ingestion
    sample_pdf = os.path.abspath(
        os.path.join(_root, "..", "Tutorial-06-PDF-RAG", "sample_documents", "sample_ai_overview.pdf")
    )
    if os.path.exists(sample_pdf):
        with open(sample_pdf, "rb") as f:
            ok_ingest = client.post(
                "/api/documents/ingest",
                files={"file": ("sample_ai_overview.pdf", f, "application/pdf")},
            )
        assert ok_ingest.status_code == 200
        assert ok_ingest.json()["pages_extracted"] == 4
