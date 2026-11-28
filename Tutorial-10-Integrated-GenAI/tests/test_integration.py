"""
Tutorial 10 Capstone: Automated Integration Test Suite
------------------------------------------------------
Verifies:
1. Chunking and sliding-window overlap topology.
2. Production SentenceTransformer + FAISS IndexFlatIP vector indexing and retrieval.
3. Safe AST ToolExecutionAgent arithmetic calculation.
4. FactCheckAgent lexical word overlap grounding calculation.
5. CoordinatorAgent multi-agent workflow routing (LLM / deterministic fallback) and synthesis.
6. VectorIndexer dimension validation and empty index handling.
7. FastAPI HTTP endpoints (/api/health, /api/query).
"""
import pytest
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from rag.chunker import chunk_pages
from rag.indexer import VectorIndexer
from agents.rag_agent import RAGRetrievalAgent
from agents.tool_agent import ToolExecutionAgent
from agents.factcheck_agent import FactCheckAgent
from agents.coordinator_agent import CoordinatorAgent
from api.main import app
from fastapi.testclient import TestClient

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
    # Valid explicit dimension matching all-MiniLM-L6-v2 (384)
    valid_indexer = VectorIndexer(dim=384)
    assert valid_indexer.dim == 384

    # Explicit mismatched dimension must raise ValueError
    with pytest.raises(ValueError) as excinfo:
        VectorIndexer(dim=32)
    assert "Dimension mismatch" in str(excinfo.value)

def test_empty_faiss_index_handling():
    empty_indexer = VectorIndexer()
    # Search on empty un-built index must return empty list safely
    hits = empty_indexer.search("test query on empty index", top_k=3)
    assert hits == []

def test_tool_execution_agent():
    tool_agent = ToolExecutionAgent()
    res = tool_agent.execute("What is 15 * 8?")
    assert res["status"] == "success"
    assert res["result"] == 120

def test_fact_check_agent():
    factcheck = FactCheckAgent()
    context = "Document chunking with 150-character sliding overlap preserves semantic continuity."
    draft = "Document chunking uses sliding-window overlap to preserve continuity."
    citations = [{"page": 2, "chunk_id": 1, "similarity": 0.95, "text_snippet": "chunking..."}]

    ver = factcheck.verify_and_synthesize("query", context, draft, citations)
    assert ver["faithfulness_score"] >= 80.0
    assert "lexical_grounding_score" in ver
    assert not ver["hallucination_detected"]
    assert "[Page 2]" in ver["final_answer"]

def test_coordinator_agent_end_to_end(sample_corpus):
    indexer = VectorIndexer()
    indexer.build_index(sample_corpus)
    coord = CoordinatorAgent(indexer)

    # Combined RAG + Tool query
    res = coord.run_workflow("Explain chunking overlap and calculate 10 + 20")
    assert "final_answer" in res
    assert "trace" in res
    assert len(res["trace"]) >= 4
    assert res["tool_output"] is not None
    assert "30" in res["tool_output"]
    assert "routing_mode" in res
    assert "synthesis_mode" in res

def test_coordinator_conceptual_query_without_math(sample_corpus):
    indexer = VectorIndexer()
    indexer.build_index(sample_corpus)
    coord = CoordinatorAgent(indexer)

    # Pure conceptual question without math keywords or operators
    res = coord.run_workflow("What is the primary role of the RAG retrieval agent?")
    assert res["tool_output"] is None
    assert any(t["phase"] == "coordinator_routing" and not t["needs_math"] for t in res["trace"])

def test_fastapi_endpoints():
    client = TestClient(app)

    # 1. Health check
    h_resp = client.get("/api/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["status"] == "healthy"

    # 2. Query endpoint
    q_resp = client.post("/api/query", json={"query": "What is RAG?", "top_k": 2})
    assert q_resp.status_code == 200
    data = q_resp.json()
    assert "final_answer" in data
    assert "citations" in data
    assert "faithfulness_score" in data
