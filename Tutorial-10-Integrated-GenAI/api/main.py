"""
Tutorial 10 Capstone: FastAPI Application Server
"""
import os
import sys
from pathlib import Path
from typing import Optional, List, Dict
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

if (_root / ".env").exists():
    load_dotenv(_root / ".env")
elif (_root.parent / ".env").exists():
    load_dotenv(_root.parent / ".env")
else:
    load_dotenv()

from rag.chunker import extract_pdf_text, chunk_pages, build_default_chunks
from rag.indexer import VectorIndexer
from agents.coordinator_agent import CoordinatorAgent

app = FastAPI(
    title="Intelligent Knowledge Assistant (LLM + RAG + Multi-Agent)",
    description="Tutorial 10 Capstone Integrated Generative AI Platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared in-memory vector indexer and coordinator
indexer = VectorIndexer()
coordinator = CoordinatorAgent(indexer)
indexer.build_index(build_default_chunks(chunk_size=500, chunk_overlap=100))


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=20)


class QueryResponse(BaseModel):
    query: str
    final_answer: str
    faithfulness_score: float
    lexical_grounding_score: float
    citations: List[Dict]
    tool_output: Optional[str]
    routing_mode: str
    synthesis_mode: str
    trace: List[Dict]


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "Tutorial 10 Capstone GenAI Engine",
        "total_chunks_indexed": len(indexer.chunks),
    }


@app.post("/api/documents/ingest")
async def ingest_document(file: UploadFile = File(...)):
    content = await file.read()
    try:
        pages = extract_pdf_text(content)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document ingestion failed: {str(e)}")

    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=120)
    indexer.build_index(chunks)
    return {
        "status": "success",
        "filename": file.filename,
        "pages_extracted": len(pages),
        "chunks_indexed": len(chunks),
    }


@app.post("/api/query", response_model=QueryResponse)
def run_query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return coordinator.run_workflow(req.query, top_k=req.top_k)


@app.get("/")
def root():
    return {"message": "Tutorial 10 Integrated GenAI API - visit /docs for Swagger documentation"}
