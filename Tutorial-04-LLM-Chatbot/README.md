# Tutorial 04: Building an Interactive LLM Chatbot

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Conversational State, Memory Management & Streamlit Interface

---

## 1. Objective

To construct a robust, stateful conversational AI chatbot. Students learn how to reconstruct conversational history across stateless foundation model calls, implement a sliding-window memory manager to prevent context overflow, configure environment variables for secure credential handling, and build a reactive web interface using Streamlit.

---

## 2. Core Concepts Covered

1. **Stateless LLM Paradigm:** Understanding why foundation models require past dialogue to be supplied on every inference pass.
2. **Context Window Management:** Implementing sliding-window truncation to preserve token budgets and avoid attention saturation.
3. **Session State Handling:** Persistent transcript storage vs. dynamic model prompt construction.
4. **Environment Variable Configuration:** Using `.env` and `python-dotenv` to eliminate hardcoded credentials.
5. **Dual-Execution Engine:** Transparent switching between live Google Gemini API inference and local deterministic simulation.
6. **Reactive Web Interface:** Full Streamlit implementation (`app.py`) featuring message history, real-time parameter tuning, and one-click history clearing.

---

## 3. Technology Stack

- **Python 3.10+ / 3.11**
- **Streamlit:** Interactive web interface
- **Google Generative AI SDK:** Gemini 1.5 / 2.0 API integration
- **Python-dotenv:** Environment variable management
- **Jupyter Notebook:** Step-by-step state simulation

---

## 4. Installation & Setup

```bash
cd Tutorial-04-LLM-Chatbot
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to supply your `GEMINI_API_KEY` (optional; local mode functions without it).

---

## 5. How to Run

### Option A: Launch Interactive Streamlit Web App
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Option B: Run Demonstration Notebook
```bash
jupyter notebook chatbot.ipynb
```

---

## 6. Expected Output

- **Multi-Turn Recall:** The bot successfully introduces itself, answers technical questions, and subsequently recalls the user's name introduced in Turn 1.
- **Sliding Window Enforcement:** Upon reaching 14 messages, the active context window remains capped at 6 messages (3 recent conversation turns).
- **Web Interface:** Interactive chat bubbles with sidebar sliders for Temperature and Context Window Depth.
- **Architecture Diagram:** Saved to [`resources/chatbot_architecture.png`](file:///Tutorial-04-LLM-Chatbot/resources/chatbot_architecture.png).

---

## 7. Important Academic Observations

- **Quadratic Attention Bottleneck:** Because self-attention complexity scales with $O(N^2)$ relative to context length, unrestrained history accumulation degrades both latency and cost.
- **System Prompt Anchoring:** The system instruction must always remain anchored at position 0, even as user-assistant message pairs slide out of the window.
