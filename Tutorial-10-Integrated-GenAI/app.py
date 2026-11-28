"""
Tutorial 10 Capstone: Intelligent Knowledge Assistant (Streamlit Frontend)
--------------------------------------------------------------------------
Interactive multi-agent web application uniting:
- PDF document uploading & PyMuPDF extraction
- FAISS vector database indexing
- Coordinator Agent intent routing
- RAG Retrieval Agent semantic chunk search
- Tool Execution Agent arithmetic calculation
- Fact-Checking Agent claim faithfulness verification

Run with:
    streamlit run app.py
"""

import os
import sys
import streamlit as st

_root = os.path.dirname(os.path.abspath(__file__))
if _root not in sys.path:
    sys.path.insert(0, _root)

from rag.chunker import extract_pdf_text, chunk_pages
from rag.indexer import VectorIndexer
from agents.coordinator_agent import CoordinatorAgent

st.set_page_config(
    page_title="Capstone GenAI Assistant | Tutorial 10",
    page_icon="🧠",
    layout="wide"
)

# Initialize Session State
if "indexer" not in st.session_state:
    st.session_state.indexer = VectorIndexer()
    # Default knowledge base initialization
    default_pages = [
        {"page": 1, "text": "Generative Artificial Intelligence combines foundational LLMs with dynamic external knowledge bases. Retrieval-Augmented Generation (RAG) resolves hallucinations by injecting verified context."},
        {"page": 2, "text": "Document chunking using 150-character sliding-window overlap ensures boundary continuity. Vector databases like FAISS execute inner product similarity search over normalized dense embeddings."},
        {"page": 3, "text": "Autonomous multi-agent workflows employ specialized roles: Coordinator agents decompose intent, RAG agents retrieve passages, Tool agents calculate arithmetic, and Fact-Checking agents calculate faithfulness metrics."}
    ]
    init_chunks = chunk_pages(default_pages, chunk_size=500, chunk_overlap=100)
    st.session_state.indexer.build_index(init_chunks)

if "coordinator" not in st.session_state:
    st.session_state.coordinator = CoordinatorAgent(st.session_state.indexer)

# Sidebar
with st.sidebar:
    st.title("⚙️ System Control Panel")
    
    st.markdown("### Document Ingestion")
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    if uploaded_file is not None:
        if st.button("📥 Process & Index Document", use_container_width=True):
            bytes_data = uploaded_file.read()
            pages = extract_pdf_text(bytes_data)
            chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=120)
            st.session_state.indexer.build_index(chunks)
            st.session_state.coordinator = CoordinatorAgent(st.session_state.indexer)
            st.success(f"Indexed {len(chunks)} chunks across {len(pages)} pages!")
            
    st.metric("Total Indexed Chunks", len(st.session_state.indexer.chunks))
    
    st.markdown("---")
    st.markdown("**Capstone Project:** Generative and Agentic AI (GA & AA)")
    st.markdown("**Architecture:** LLM + RAG + Multi-Agent Orchestration")

# Main Page
st.title("🧠 Tutorial 10: Intelligent Knowledge Assistant")
st.caption("A fully integrated Generative AI platform combining Document Ingestion, FAISS Vector Search, Multi-Agent Coordination, Tool Execution, and Fact-Checking.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Multi-Agent Inquiry")
    user_query = st.text_area(
        "Ask a technical question (supports document queries and embedded math calculations):",
        value="What is the purpose of sliding-window chunk overlap, and what is 25 * 14?",
        height=100
    )
    
    submit_btn = st.button("🚀 Run Multi-Agent Workflow", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Workflow Results & Verification")
    if submit_btn and user_query.strip():
        with st.spinner("Coordinator Agent orchestrating workflow..."):
            result = st.session_state.coordinator.run_workflow(user_query)
            
            st.markdown("### 💡 Final Synthesized Response:")
            st.markdown(result["final_answer"])
            
            st.markdown(f"**Faithfulness Grounding Score:** `{result['faithfulness_score']}%`")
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
