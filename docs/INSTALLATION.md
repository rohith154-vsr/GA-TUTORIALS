# GA-TUTORIALS: Installation & Environment Setup Guide

This guide provides platform-agnostic setup instructions for installing dependencies, configuring optional API keys, and running every tutorial, web application, and test suite in **GA-TUTORIALS** on CPU.

---

## 1. System Prerequisites

- **Operating System:** Windows 10/11, macOS, or Linux
- **Python Version:** Python 3.10, 3.11, or 3.12 (**Python 3.11 recommended**)
- **Git:** Git 2.30+
- **RAM & Disk:** 8 GB RAM (CPU-only compatible; no GPU required); ~3–5 GB disk space for packages and cached Hugging Face models (`all-MiniLM-L6-v2`, `distilgpt2`, `distilbert-base-uncased`).

---

## 2. Environment Setup

### Windows (PowerShell)
```powershell
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS (Bash)
```bash
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

python3.11 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

---

## 3. Optional Environment Variables (`.env`)

```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash
OPENAI_API_KEY=your_openai_api_key_here
HOST=127.0.0.1
PORT=8000
STREAMLIT_PORT=8501
```

> All modules run completely offline without paid API keys: Tutorials 01–03, 05–07, and 10 run real local Hugging Face / SentenceTransformer / FAISS / ChromaDB pipelines on CPU, while Gemini-backed modules automatically provide transparent offline fallbacks when `GEMINI_API_KEY` is unset.

---

## 4. Running Notebooks & Applications

### Jupyter Notebooks (Tutorials 01–08)
```bash
jupyter notebook
```
Open any tutorial notebook (`Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb` through `Tutorial-08-LangChain-Agent/tutorial_08.ipynb`) and run all cells sequentially.

### Standalone Web Apps & Services
- **Tutorial 04 Chatbot:** `cd Tutorial-04-LLM-Chatbot && streamlit run app.py`
- **Tutorial 06 PDF RAG:** `cd Tutorial-06-PDF-RAG && streamlit run app.py`
- **Tutorial 07 Evaluation:** `cd Tutorial-07-RAG-Evaluation && python evaluation.py`
- **Tutorial 08 CLI Agent:** `cd Tutorial-08-LangChain-Agent && python agent.py "What is 144 / 12 + 25 * 4?"`
- **Tutorial 09 TripMind API:** `cd Tutorial-09-Multi-Agent-API && uvicorn main:app --reload --port 8000`
- **Tutorial 10 Capstone:**
  - Backend: `cd Tutorial-10-Integrated-GenAI && uvicorn api.main:app --reload --port 8000`
  - Frontend: `cd Tutorial-10-Integrated-GenAI && streamlit run app.py --server.port 8501`

---

## 5. Running All Automated Tests (79 Tests)

```bash
pytest Tutorial-06-PDF-RAG/tests -v
pytest Tutorial-07-RAG-Evaluation/tests -v
pytest Tutorial-08-LangChain-Agent/tests -v
pytest Tutorial-09-Multi-Agent-API/tests -v
pytest Tutorial-10-Integrated-GenAI/tests -v
```
