"""
Tutorial 10 Capstone: Intelligent Knowledge Assistant (Streamlit Frontend)
--------------------------------------------------------------------------
Interactive multi-agent web application supporting:
- Embedded In-Process Engine (runs standalone via shared rag/ and agents/ modules)
- FastAPI Backend Mode (connects to api/main.py REST endpoints over HTTP)

Run with:
    streamlit run app.py
"""

import os
import sys
from pathlib import Path
import requests
import streamlit as st
from dotenv import load_dotenv

_root = Path(__file__).resolve().parent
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

st.set_page_config(
    page_title="Capstone GenAI Assistant | Tutorial 10",
    page_icon="🧠",
    layout="wide",
)

# Initialize Embedded Session State using shared default knowledge base helper
if "indexer" not in st.session_state:
    st.session_state.indexer = VectorIndexer()
    st.session_state.indexer.build_index(build_default_chunks(chunk_size=500, chunk_overlap=100))

if "coordinator" not in st.session_state:
    st.session_state.coordinator = CoordinatorAgent(st.session_state.indexer)

# Sidebar
with st.sidebar:
    st.title("⚙️ System Control Panel")

    execution_backend = st.radio(
        "Execution Architecture",
        ["Embedded Engine (In-Process)", "FastAPI REST Service"],
        index=0,
        help="Connect directly to the shared Python engine or route requests to the FastAPI backend.",
    )

    api_base_url = os.getenv("CAPSTONE_API_URL", "http://127.0.0.1:8000")
    if execution_backend == "FastAPI REST Service":
        api_base_url = st.text_input("FastAPI Base URL", value=api_base_url).rstrip("/")

    top_k = st.slider("Top-K Retrieval Chunks", min_value=1, max_value=10, value=3, step=1)

    st.markdown("### Document Ingestion")
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    if uploaded_file is not None:
        if st.button("📥 Process & Index Document", use_container_width=True):
            bytes_data = uploaded_file.read()
            if execution_backend == "FastAPI REST Service":
                try:
                    resp = requests.post(
                        f"{api_base_url}/api/documents/ingest",
                        files={"file": (uploaded_file.name, bytes_data, "application/pdf")},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        info = resp.json()
                        st.success(
                            f"FastAPI indexed {info['chunks_indexed']} chunks across {info['pages_extracted']} pages!"
                        )
                    else:
                        st.error(f"FastAPI ingestion error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"Could not reach FastAPI server at {api_base_url}: {e}")
            else:
                try:
                    pages = extract_pdf_text(bytes_data)
                    chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=120)
                    st.session_state.indexer.build_index(chunks)
                    st.session_state.coordinator = CoordinatorAgent(st.session_state.indexer)
                    st.success(f"Indexed {len(chunks)} chunks across {len(pages)} pages!")
                except ValueError as ve:
                    st.error(f"PDF Extraction Error: {ve}")

    if execution_backend == "FastAPI REST Service":
        try:
            h = requests.get(f"{api_base_url}/api/health", timeout=3).json()
            st.metric("Backend Indexed Chunks", h.get("total_chunks_indexed", 0))
        except Exception:
            st.warning("FastAPI server unreachable. Start it with: `uvicorn api.main:app --port 8000`")
    else:
        st.metric("Total Indexed Chunks", len(st.session_state.indexer.chunks))

    st.markdown("---")
    st.markdown("**Capstone Project:** Generative and Agentic AI (GA & AA)")
    st.markdown("**Architecture:** LLM + RAG + Multi-Agent Orchestration")

# Main Page
st.title("🧠 Tutorial 10: Intelligent Knowledge Assistant")
st.caption(
    "Integrated Generative AI platform combining Document Ingestion, FAISS Vector Search, "
    "Multi-Agent Coordination, Tool Execution, and Fact-Checking."
)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Multi-Agent Inquiry")
    user_query = st.text_area(
        "Ask a technical question (supports document queries and embedded math calculations):",
        value="What is the purpose of sliding-window chunk overlap, and what is 25 * 14?",
        height=100,
    )

    submit_btn = st.button("🚀 Run Multi-Agent Workflow", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Workflow Results & Verification")
    if submit_btn and user_query.strip():
        result = None
        if execution_backend == "FastAPI REST Service":
            with st.spinner(f"Calling FastAPI backend ({api_base_url}/api/query)..."):
                try:
                    r = requests.post(
                        f"{api_base_url}/api/query",
                        json={"query": user_query, "top_k": top_k},
                        timeout=60,
                    )
                    if r.status_code == 200:
                        result = r.json()
                    else:
                        st.error(f"API error ({r.status_code}): {r.text}")
                except Exception as e:
                    st.error(f"Failed to query FastAPI server: {e}")
        else:
            with st.spinner("Coordinator Agent orchestrating workflow..."):
                result = st.session_state.coordinator.run_workflow(user_query, top_k=top_k)

        if result:
            st.markdown("### 💡 Final Synthesized Response:")
            st.markdown(result["final_answer"])

            st.markdown(
                f"**Lexical Grounding Score:** `{result['faithfulness_score']}%` | "
                f"**Routing:** `{result.get('routing_mode', 'n/a')}` | "
                f"**Synthesis:** `{result.get('synthesis_mode', 'n/a')}`"
            )
            if result.get("tool_output"):
                st.info(f"🔧 **Tool Agent Action:** {result['tool_output']}")

            st.markdown("---")
            st.markdown("### 🕵️ Agent Execution Trace:")
            for step in result["trace"]:
                st.write(f"- **[{step['phase'].upper()}]**: {step['action']}")

            if result["citations"]:
                st.markdown("---")
                st.markdown("### 📚 Source Citations & References:")
                for c in result["citations"]:
                    with st.expander(f"Page {c['page']} (Similarity: {c['similarity']:.4f})"):
                        st.write(c["text_snippet"])
    else:
        st.info("Submit an inquiry above to observe the live multi-agent execution pipeline.")
