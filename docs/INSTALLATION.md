# GA-TUTORIALS: Installation & Environment Setup Guide

This guide provides clear, platform-agnostic instructions for setting up the environment, installing dependencies, configuring API credentials, and running the tutorials in the **GA-TUTORIALS** repository.

---

## 1. System Prerequisites

- **Operating System:** Windows 10/11, macOS (Intel/Apple Silicon), or Linux (Ubuntu 20.04+)
- **Python Version:** Python 3.10, 3.11, or 3.12 (Python 3.11 recommended for broad pre-compiled wheel compatibility)
- **Git:** Git 2.30+ installed
- **Memory (RAM):** Minimum 8 GB (16 GB recommended for running local Transformer models)
- **Disk Space:** Approximately 3-5 GB for virtual environment, models, and embeddings cache

---

## 2. Quick Start: Master Setup

Clone the repository and create an isolated virtual environment:

### Windows (PowerShell)
```powershell
# Clone the repository
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

# Create a virtual environment using Python 3.11
py -3.11 -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install all master dependencies
pip install -r requirements.txt
```

### Linux / macOS (Bash)
```bash
# Clone the repository
git clone https://github.com/rohith154-vsr/GA-TUTORIALS.git
cd GA-TUTORIALS

# Create a virtual environment
python3.11 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Upgrade pip and install requirements
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Environment Variables Configuration

Copy `.env.example` to `.env` in the repository root (or within individual tutorial directories):

```bash
cp .env.example .env
```

Open `.env` in any text editor and configure your credentials:

```ini
# Google Gemini API Key (Required for live API features in Tutorials 03, 04, 06, 08, 10)
# Get a free key at https://aistudio.google.com/
GEMINI_API_KEY=your_actual_gemini_api_key_here

# Default Gemini Model
GEMINI_MODEL=gemini-1.5-flash

# Optional: OpenAI API Key (if testing dual-provider mode)
OPENAI_API_KEY=your_openai_api_key_here

# Local Server Settings
HOST=127.0.0.1
PORT=8000
STREAMLIT_PORT=8501
```

> [!NOTE]
> All tutorials are architected with **offline / local fallbacks**. If no `GEMINI_API_KEY` is provided, the modules automatically switch to offline demonstration mode using local lightweight models (e.g. `google/flan-t5-base`, regex tokenizers, or mock tool execution).

---

## 4. Running Jupyter Notebooks

Launch Jupyter Notebook or JupyterLab from the project root:

```bash
# Start Jupyter Notebook
jupyter notebook

# Or JupyterLab
jupyter lab
```

Navigate to any tutorial folder (e.g., `Tutorial-01-Open-Source-LLMs/tutorial_01.ipynb`) and execute the cells sequentially (`Shift + Enter`).

---

## 5. Running Standalone Applications

### Tutorial 04: LLM Chatbot
```bash
cd Tutorial-04-LLM-Chatbot
streamlit run app.py
# Opens interactive chat interface at http://localhost:8501
```

### Tutorial 06: PDF RAG System
```bash
cd Tutorial-06-PDF-RAG
streamlit run app.py
# Opens PDF RAG interface at http://localhost:8501
```

### Tutorial 07: RAG Evaluation Pipeline
```bash
cd Tutorial-07-RAG-Evaluation
python evaluation.py
# Executes automated evaluation and prints Precision@K, Recall@K, MRR, and Faithfulness tables
```

### Tutorial 08: LangChain Agent
```bash
cd Tutorial-08-LangChain-Agent
python agent.py
# Runs multi-step tool-calling agent with CLI query interface
```

### Tutorial 09: Multi-Agent Travel Intelligence API
```bash
cd Tutorial-09-Multi-Agent-API
uvicorn main:app --reload --port 8000
# Interactive Swagger API documentation available at http://localhost:8000/docs
```

### Tutorial 10: Integrated GenAI Application
```bash
cd Tutorial-10-Integrated-GenAI
# Start backend API (Terminal 1)
uvicorn api.main:app --reload --port 8000

# Start interactive frontend (Terminal 2)
streamlit run app.py --server.port 8501
```

---

## 6. Running Unit & Integration Tests

Execute the automated test suite across all modules:

```bash
# Run all tests
pytest -v

# Run Tutorial 09 tests specifically
pytest Tutorial-09-Multi-Agent-API/tests -v

# Run Tutorial 10 tests specifically
pytest Tutorial-10-Integrated-GenAI/tests -v
```
