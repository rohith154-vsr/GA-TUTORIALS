# Tutorial 03: Prompt Engineering and Quantitative Evaluation

**Academic Course:** Generative and Agentic AI (GA & AA)  
**Specialization:** Artificial Intelligence & Machine Learning (AI & ML)  
**Module:** Instruction Alignment, Prompt Chaining & Empirical Benchmarking

---

## 1. Objective

To implement reusable parameterized prompt templates (Zero-Shot, Few-Shot, Role-Based Persona, Structured JSON, and Chain-of-Thought), build a genuine 3-stage prompt chain (`Extract -> Critique -> Synthesize`), and execute a real quantitative benchmark measuring **Accuracy**, **Format / JSON Validity**, **Consistency**, and **Execution Latency** across a 9-item dataset.

---

## 2. Dual-Execution Architecture

1. **Live Cloud API Mode (`google-genai`):** When `GEMINI_API_KEY` is configured in `.env`, prompts execute against Google Gemini.
2. **Offline Local Mode:** Executes prompts through a real lightweight Hugging Face model (`distilgpt2`) alongside a clearly labeled deterministic baseline (`[BASELINE] Rule-Based`). All metrics and charts are computed dynamically from actual executed outputs—never hardcoded.

---

## 3. Technology Stack

- **Python 3.11** (compatible with 3.10–3.12)
- **PyTorch & `transformers`:** Local `distilgpt2` prompt execution
- **`google-genai` & `python-dotenv`:** Live Gemini API integration
- **Pandas & Matplotlib:** Real metric aggregation and dual-subplot visualization
- **Jupyter Notebook:** [tutorial_03.ipynb](tutorial_03.ipynb)

---

## 4. Installation & Setup

```bash
cd Tutorial-03-Prompt-Engineering
pip install -r requirements.txt
cp .env.example .env
```

---

## 5. How to Run

```bash
jupyter notebook tutorial_03.ipynb
```

Execute cells sequentially (`Shift + Enter`).

---

## 6. Observed Offline Benchmark Results (`distilgpt2` + `[BASELINE]`, $N=9$)

- **Format / JSON Compliance:** On `distilgpt2` (82M base causal LM), **Few-Shot (3-Shot)** and **Structured JSON** achieved **100.0%** format/JSON validity and **33.3%** accuracy, whereas **Zero-Shot** and **Role-Based** produced **0.0%** format compliance because an uninstructed base model requires exemplars to follow output schemas.
- **Rule-Based Baseline:** `[BASELINE] Rule-Based` achieved **100.0%** on the curated lexicon test set in `0.029 ms`, illustrating the speed vs. generalization trade-off.
- **Generated Benchmark Chart:** Saved to [resources/prompt_evaluation_comparison.png](resources/prompt_evaluation_comparison.png).

![Measured Prompt Evaluation Comparison](resources/prompt_evaluation_comparison.png)
