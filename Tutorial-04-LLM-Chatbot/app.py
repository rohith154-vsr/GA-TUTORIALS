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
        "Context Window (Conversation Turns Retained)",
        min_value=1,
        max_value=20,
        value=5,
        help="Maximum recent conversation turns (each turn = 1 user + 1 assistant message, i.e., 2 * N messages) retained in active LLM context."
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
def _build_sliding_window(history: list, max_turns: int) -> list:
    """Retain at most max_turns recent conversation pairs (2 * max_turns messages)."""
    if max_turns <= 0:
        return []
    return history[-(max_turns * 2):]


def _call_gemini_with_history(
    prompt: str,
    recent_history: list,
    key: str,
    model_id: str,
    temp: float,
    sys_prompt: str,
) -> str:
    """
    Send system instruction + sliding-window conversation history + new user prompt
    to Gemini using google-genai (preferred) or legacy google-generativeai.
    """
    # Build multi-turn contents preserving chronological user/model roles
    # Exclude leading assistant greeting if it's the very first turn before any user message
    trimmed = list(recent_history)
    while trimmed and trimmed[0].get("role") == "assistant":
        trimmed.pop(0)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key.strip())
        contents = []
        for msg in trimmed:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

        config = types.GenerateContentConfig(
            system_instruction=sys_prompt,
            temperature=temp,
            max_output_tokens=1024,
        )
        response = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=config,
        )
        return response.text or ""
    except ImportError:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=key.strip())
        client_model = genai_legacy.GenerativeModel(
            model_name=model_id,
            system_instruction=sys_prompt,
        )
        legacy_history = []
        for msg in trimmed:
            role = "user" if msg.get("role") == "user" else "model"
            legacy_history.append({"role": role, "parts": [msg["content"]]})

        chat_session = client_model.start_chat(history=legacy_history)
        response = chat_session.send_message(
            prompt,
            generation_config=genai_legacy.types.GenerationConfig(
                temperature=temp,
                max_output_tokens=1024,
            ),
        )
        return response.text


def generate_llm_response(prompt: str, history: list, key: str, model: str, temp: float, sys_prompt: str, max_turns: int = 5) -> str:
    """
    Generate an LLM response using Google Gemini API if a valid key is provided,
    otherwise smoothly fall back to a transparent local demonstration engine.
    """
    recent_history = _build_sliding_window(history, max_turns)

    if key and key.strip() and key != "your_gemini_api_key_here":
        try:
            return _call_gemini_with_history(
                prompt=prompt,
                recent_history=recent_history,
                key=key,
                model_id=model,
                temp=temp,
                sys_prompt=sys_prompt,
            )
        except Exception as e:
            return (
                f"⚠️ **API Generation Error:** {str(e)}\n\n"
                f"*(Falling back to local demonstration mode)*\n\n"
                + simulate_offline_response(prompt, recent_history)
            )
    else:
        return simulate_offline_response(prompt, recent_history)


def _extract_user_name(text: str) -> str:
    """Extract name cleanly from phrases like 'My name is Rohith and ...'."""
    import re
    m = re.search(r"(?:my name is|i am|i'm)\s+([A-Z][a-zA-Z]+|[a-zA-Z]+)", text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip(".,!?")
        if candidate.lower() not in {"studying", "pursuing", "a", "an", "the"}:
            return candidate
    return ""


def simulate_offline_response(prompt: str, context: list = None) -> str:
    """
    Transparent offline demonstration response generator when no external API key is active.
    Demonstrates sliding-window memory recall over the active context window.
    """
    context = context or []
    p_lower = prompt.lower()
    if "my name is" in p_lower:
        name = _extract_user_name(prompt) or "there"
        return (
            f"Pleased to meet you, **{name}**! I have recorded your name in session history "
            f"(Local Demonstration Mode — active context window holds {len(context)} prior messages)."
        )
    elif "what is my name" in p_lower or "who am i" in p_lower:
        for msg in reversed(context):
            if msg.get("role") == "user":
                name = _extract_user_name(msg.get("content", ""))
                if name:
                    return f"Based on the active sliding context window, your name is **{name}**!"
        return "I do not see your name within the current active sliding context window (it may not have been shared or may have aged out)."
    elif "hello" in p_lower or "hi" in p_lower:
        return "Hello! I am operating in **Local Demonstration Mode** (no external API key detected). You can test multi-turn context memory, sliding-window truncation, and parameter controls!"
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
        return (f"**Local Demonstration Response:**\n\n"
                f"You asked: *\"{prompt}\"*\n\n"
                f"- **Active Sliding Window:** {len(context)} prior messages passed to context.\n"
                f"- **Total Session Transcript:** {len(st.session_state.messages)} messages.\n"
                f"- **Mode:** Local Academic Mode (Provide a `GEMINI_API_KEY` in `.env` or sidebar to query live Gemini models).")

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
                sys_prompt=system_instruction,
                max_turns=max_history_turns,
            )
            st.markdown(response_text)
    
    # Store assistant response in session history
    st.session_state.messages.append({"role": "assistant", "content": response_text})
