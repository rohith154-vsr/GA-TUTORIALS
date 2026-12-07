"""
Tutorial 06: Production PDF-Based RAG Application (Streamlit UI)
--------------------------------------------------------------
Run with:
    streamlit run app.py
"""

import os
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

if (_APP_DIR / ".env").exists():
    load_dotenv(_APP_DIR / ".env")
elif (_APP_DIR.parent / ".env").exists():
    load_dotenv(_APP_DIR.parent / ".env")
else:
    load_dotenv()

from rag_engine import (
    extract_pdf_pages,
    create_chunks_with_overlap,
    FAISSDenseIndex,
    generate_rag_answer,
)

st.set_page_config(
    page_title="PDF RAG Assistant | Tutorial 06",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading SentenceTransformer embedding model (all-MiniLM-L6-v2)...")
def load_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


# -----------------------------------------------------------------------------
# Sidebar: Model & Pipeline Configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ RAG Configuration")

    api_key_env = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=api_key_env,
        type="password",
        help="Google AI Studio API key. Leave blank for offline extractive fallback.",
    )

    model_name = st.selectbox(
        "Gemini Model",
        ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=1,
    )

    st.markdown("### Chunking & Retrieval Parameters")
    chunk_size = st.slider("Chunk Size (characters)", min_value=250, max_value=2000, value=1000, step=50)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=400, value=150, step=25)
    top_k = st.slider("Top-K Retrieval", min_value=1, max_value=8, value=4, step=1)
    ood_threshold = st.slider("OOD Rejection Cosine Threshold", min_value=0.10, max_value=0.60, value=0.32, step=0.02)

    st.markdown("---")
    st.markdown("**Academic Subject:** Generative & Agentic AI (GA & AA)")
    st.markdown("**Tutorial 06:** Production PDF RAG Pipeline")

# -----------------------------------------------------------------------------
# Main Application UI
# -----------------------------------------------------------------------------
st.title("📄 Tutorial 06: Production PDF RAG System")
st.caption("Upload a PDF document, index dense SentenceTransformer vectors in FAISS IndexFlatIP, and query with page citations.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Document Ingestion")
    uploaded_file = st.file_uploader("Upload PDF File", type=["pdf"])

    sample_pdf_path = _APP_DIR / "sample_documents" / "sample_ai_overview.pdf"
    use_sample = st.checkbox("Or use default sample document (`sample_ai_overview.pdf`)", value=uploaded_file is None)

    doc_bytes = None
    if uploaded_file is not None:
        doc_bytes = uploaded_file.read()
        st.success(f"Uploaded: **{uploaded_file.name}** ({len(doc_bytes)} bytes)")
    elif use_sample and sample_pdf_path.exists():
        doc_bytes = sample_pdf_path.read_bytes()
        st.info("Loaded default sample PDF: `sample_ai_overview.pdf`")
    elif use_sample:
        st.error(f"Sample PDF not found at {sample_pdf_path}")

    if doc_bytes is not None:
        try:
            pages = extract_pdf_pages(doc_bytes)
            chunks = create_chunks_with_overlap(pages, chunk_size, min(chunk_overlap, chunk_size - 1))

            st.metric("Total Pages Extracted", len(pages))
            st.metric("Total Chunks Created (with Overlap)", len(chunks))

            embedder = load_embedder("all-MiniLM-L6-v2")
            index = FAISSDenseIndex(embedder)
            index.build(chunks)
            st.session_state["rag_index"] = index
            st.session_state["rag_chunks"] = chunks
        except ValueError as ve:
            st.error(f"Document processing error: {ve}")

with col2:
    st.subheader("2. Semantic Retrieval & Grounded Q&A")
    if "rag_index" in st.session_state:
        user_question = st.text_input(
            "Enter your question about the document:",
            value="What is the purpose of sliding-window chunk overlap?",
        )

        if st.button("🔍 Search & Generate Answer", type="primary", use_container_width=True):
            with st.spinner("Retrieving relevant passages via FAISS and synthesizing answer..."):
                results = st.session_state["rag_index"].search(user_question, k=top_k)
                answer = generate_rag_answer(user_question, results, api_key, model_name, ood_threshold=ood_threshold)

                st.markdown("### 💡 Generated Answer:")
                st.markdown(answer)

                st.markdown("---")
                st.markdown("### 📚 Retrieved Source Context Chunks:")
                for i, r in enumerate(results):
                    c = r["chunk"]
                    with st.expander(f"Source #{i+1} — Page {c['page']} (Cosine Similarity: {r['score']:.4f})"):
                        st.markdown(f"**Chunk ID:** `{c['chunk_id']}` | **Page:** `{c['page']}`")
                        st.write(c["text"])
    else:
        st.info("Please upload or load a PDF document on the left to activate the FAISS RAG engine.")
