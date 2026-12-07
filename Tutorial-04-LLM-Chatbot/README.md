# Tutorial 04: Building an Interactive LLM Chatbot

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Conversational State, Sliding-Window Memory & Streamlit Interface

---

## 1. Objective

To engineer a stateful, multi-turn conversational chatbot over stateless foundation models. Students implement turn-based sliding-window truncation ($K$ turns = $2K$ user/assistant messages), preserve chronological conversation history in live Gemini calls (`google-genai`), manage credentials via `.env`, and deploy an interactive Streamlit web app.

---

## 2. Core Concepts Covered

1. **Stateless LLM Reconstruction:** Passing chronological `user`/`model` turns on every request while anchoring `system_instruction` without duplication.
2. **Turn-Based Sliding-Window Truncation:** Retaining the latest `2 * max_history_turns` messages to bound prompt growth and $O(N^2)$ attention cost.
3. **Dual-Execution Engine:**
   - **Live Mode:** Sends full sliding-window `contents` to Gemini via `google-genai` (with `google-generativeai` fallback).
   - **Offline Demonstration Mode:** Transparent local simulator demonstrating context recall within the active window and eviction once turns age out.
4. **Interactive Streamlit UI ([app.py](app.py)):** Real-time model selection, temperature slider, turn-window depth slider, and one-click history reset.

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **Streamlit:** Reactive chat interface ([app.py](app.py))
- **`google-genai` & `python-dotenv`:** Live Gemini API & environment configuration
- **Jupyter Notebook:** [chatbot.ipynb](chatbot.ipynb)

---

## 4. Installation & Setup

```bash
cd Tutorial-04-LLM-Chatbot
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

### Option A: Interactive Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### Option B: Demonstration Notebook
```bash
jupyter notebook chatbot.ipynb
```

---

## 6. Expected Output

- **Turn-Window Recall:** Introducing a name in Turn 1 (`"Hello! My name is Rohith..."`) is accurately recalled in Turn 3 (`"Rohith"`).
- **Window Eviction:** With `max_history_turns=3` (6 messages), adding Turns 4–6 ages Turn 1 out of the active window while preserving the full transcript in memory.
- **Architecture Diagram:** [resources/chatbot_architecture.png](resources/chatbot_architecture.png).

![Chatbot Architecture](resources/chatbot_architecture.png)
