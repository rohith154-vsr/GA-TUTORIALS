"""
Tutorial 10 Capstone: FastAPI Application Server
"""
import sys
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from rag.chunker import extract_pdf_text, chunk_pages
from rag.indexer import VectorIndexer
from agents.coordinator_agent import CoordinatorAgent

app = FastAPI(
    title="Intelligent Knowledge Assistant (LLM + RAG + Multi-Agent)",
    description="Tutorial 10 Capstone Integrated Generative AI Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Global in-memory vector indexer and coordinator
indexer = VectorIndexer()
coordinator = CoordinatorAgent(indexer)

# Initialize with sample documents on startup
_sample_pages = [
    {"page": 1, "text": "Generative Artificial Intelligence combines foundation language models with dynamic external knowledge bases. Retrieval-Augmented Generation (RAG) resolves hallucinations and temporal staleness by retrieving grounded documentation."},
    {"page": 2, "text": "Document chunking using sliding-window overlap (e.g. 150 characters) ensures boundary continuity. Vector databases like FAISS execute inner product similarity search over normalized dense embeddings."},
    {"page": 3, "text": "Autonomous multi-agent workflows employ specialized roles: Coordinator agents decompose intent, RAG agents retrieve passages, Tool agents calculate arithmetic, and Fact-Checking agents calculate faithfulness metrics."}
]
_initial_chunks = chunk_pages(_sample_pages, chunk_size=500, chunk_overlap=100)
indexer.build_index(_initial_chunks)

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3

class QueryResponse(BaseModel):
    query: str
    final_answer: str
    faithfulness_score: float
    citations: List[Dict]
    tool_output: Optional[str]
    trace: List[Dict]

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "Tutorial 10 Capstone GenAI Engine",
        "total_chunks_indexed": len(indexer.chunks)
    }

@app.post("/api/documents/ingest")
async def ingest_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        pages = extract_pdf_text(content)
        chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=120)
        indexer.build_index(chunks)
        return {
            "status": "success",
            "filename": file.filename,
            "pages_extracted": len(pages),
            "chunks_indexed": len(chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document ingestion failed: {str(e)}")

@app.post("/api/query", response_model=QueryResponse)
def run_query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    result = coordinator.run_workflow(req.query)
    return result

@app.get("/")
def root():
    return {"message": "Tutorial 10 Integrated GenAI API - visit /docs for Swagger documentation"}
