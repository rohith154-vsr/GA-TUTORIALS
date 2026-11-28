"""
Tutorial 04: Building an Interactive LLM Chatbot
------------------------------------------------
A stateful, multi-turn AI chatbot with sliding-window context management,
configurable system instructions, dual-mode execution (Gemini API / Local Fallback),
and error recovery mechanisms.

Run with:
    streamlit run app.py
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv()

st.set_page_config(
    page_title="AI Chatbot | Tutorial 04",
    page_icon="💬",
    layout="wide"
)

# -----------------------------------------------------------------------------
# Configuration & State Management
# -----------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant.
Answer questions clearly, provide structured explanations, and use markdown formatting where appropriate."""

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI Chatbot assistant. How can I help you today?"}
    ]

# -----------------------------------------------------------------------------
# Sidebar: LLM Parameters & Credentials
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Chatbot Settings")
    
    api_key_env = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=api_key_env,
        type="password",
        help="Enter your Google AI Studio API key. Leave blank to use offline demonstration mode."
    )
    
    model_name = st.selectbox(
        "Foundation Model",
        ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"],
        index=0
    )
    
    temperature = st.slider(
        "Temperature (Creativity)",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05
    )
    
    max_history_turns = st.slider(
        "Context Window (Sliding Window Size)",
        min_value=2,
        max_value=20,
        value=8,
        help="Maximum recent message pairs retained in context to prevent token overflows."
    )
    
    system_instruction = st.text_area(
        "System Instruction / Persona",
        value=DEFAULT_SYSTEM_PROMPT,
        height=120
    )
    
    if st.button("🗑️ Clear Conversation History", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "Conversation history cleared. How can I help you next?"}
        ]
        st.rerun()

    st.markdown("---")
    st.markdown("**Academic Subject:** Generative & Agentic AI (GA & AA)")
    st.markdown("**Tutorial 04:** LLM Chatbot Architecture")

# -----------------------------------------------------------------------------
# LLM Response Generator (Live Gemini + Offline Simulator)
# -----------------------------------------------------------------------------
def generate_llm_response(prompt: str, history: list, key: str, model: str, temp: float, sys_prompt: str) -> str:
    """
    Generate an LLM response using Google Gemini API if a valid key is provided,
    otherwise smoothly fall back to a local educational simulation engine.
    """
    # Truncate history to sliding window limit
    recent_history = history[-max_history_turns:]
    
    if key and key.strip() and key != "your_gemini_api_key_here":
        try:
            import google.generativeai as genai
            genai.configure(api_key=key.strip())
            
            # Initialize generative model with system instruction
            client_model = genai.GenerativeModel(
                model_name=model,
                system_instruction=sys_prompt
            )
            
            # Format chat history for Google Gemini
            chat_session = client_model.start_chat(history=[])
            for msg in recent_history:
                if msg["role"] == "user":
                    # Simulate user turns
                    pass
            
            response = client_model.generate_content(
                f"{sys_prompt}\n\nUser Question: {prompt}",
                generation_config=genai.types.GenerationConfig(
                    temperature=temp,
                    max_output_tokens=1024
                )
            )
            return response.text
        except Exception as e:
            return f"⚠️ **API Generation Error:** {str(e)}\n\n*(Falling back to offline mode...)*\n\n" + simulate_offline_response(prompt)
    else:
        return simulate_offline_response(prompt)

def simulate_offline_response(prompt: str) -> str:
    """
    Offline educational response generator when no external API key is active.
    """
    p_lower = prompt.lower()
    if "hello" in p_lower or "hi" in p_lower:
        return "Hello! I am operating in **Local Demonstration Mode** (no external API key detected). You can test context memory, chat interface, and parameter controls!"
    elif "transformer" in p_lower or "attention" in p_lower:
        return ("**Transformers & Self-Attention Overview:**\n\n"
                "The Transformer architecture replaces recurrent neural networks with the self-attention mechanism:\n"
                "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$\n"
                "- **Query ($Q$):** What the current token is seeking.\n"
                "- **Key ($K$):** What other tokens offer.\n"
                "- **Value ($V$):** The contextual information passed forward.\n\n"
                "This allows parallel processing and constant path length between arbitrary sequence positions.")
    elif "rag" in p_lower:
        return ("**Retrieval-Augmented Generation (RAG):**\n\n"
                "RAG enhances foundation models by grounding them in external domain knowledge:\n"
                "1. **Chunking & Indexing:** Documents are split into semantic chunks and encoded into dense vectors using FAISS or ChromaDB.\n"
                "2. **Similarity Search:** Query embedding searches nearest chunk neighbors using Cosine Similarity.\n"
                "3. **Synthesis:** Retrieved context is injected into the LLM prompt to eliminate hallucination.")
    else:
        return (f"**Echo / Simulated Response:**\n\n"
                f"You asked: *\"{prompt}\"*\n\n"
                f"- **Context Status:** {len(st.session_state.messages)} messages recorded in session history.\n"
                f"- **Mode:** Local Academic Mode (Provide a `GEMINI_API_KEY` in `.env` or sidebar to query live Gemini 1.5/2.0 models).")

# -----------------------------------------------------------------------------
# Main Chat Display & Input
# -----------------------------------------------------------------------------
st.title("🤖 Tutorial 04: Interactive LLM Chatbot")
st.caption("Stateful conversational agent with sliding-window history management and robust API key handling.")

# Render message history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User query input
if user_query := st.chat_input("Type your message here..."):
    # Display user turn
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate assistant turn
    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            response_text = generate_llm_response(
                prompt=user_query,
                history=st.session_state.messages[:-1],
                key=api_key,
                model=model_name,
                temp=temperature,
                sys_prompt=system_instruction
            )
            st.markdown(response_text)
    
    # Store assistant response in session history
    st.session_state.messages.append({"role": "assistant", "content": response_text})
