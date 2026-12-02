# Grounded RAG & Hallucination Evaluation Workbench

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://rag-eval-workbench.streamlit.app/)

An end-to-end **Retrieval-Augmented Generation (RAG)** and **LLM-as-a-Judge** evaluation workbench built with Python, Streamlit, NumPy, and the Google Gemini API. Upload any PDF (or use the built-in policy document) to inspect semantic retrieval scores, verify source-cited answers, detect unsupported claims, and benchmark chunking configurations side by side.

### Chunk-Size Benchmark (300 vs. 500 vs. 1,000 Characters)
![Chunk-Size Benchmark Dashboard](demo.png)

### Interactive RAG Inspector & LLM-as-a-Judge Audit
![Interactive RAG Inspector](demo-inspector.png)

## Architecture

```mermaid
flowchart LR
    A[PDF / Sample Doc] --> B[Word-Aware Chunker]
    B --> C[Gemini Embeddings]
    C --> D[NumPy Cosine Search]
    D --> E[Grounded Answer + Page Citations]
    E --> F[LLM-as-a-Judge Audit]
    F --> G[Eval & Benchmark Dashboard]
```

## Key Features
- **Word-Boundary Chunking:** Splits documents into configurable character windows with overlap while preserving complete words for cleaner embeddings.
- **Transparent Semantic Retrieval:** Computes cosine similarity directly in NumPy and surfaces the top-K retrieved chunks alongside exact similarity scores and page numbers.
- **Grounded Generation & Citations:** Instructs the model to cite `[Page X]` inline and abstain when retrieved evidence does not support an answer.
- **Automated LLM-as-a-Judge Evaluation:** Uses a structured Pydantic schema to score **Faithfulness**, **Answer Relevance**, and **Retrieval Relevance** (1–10) and flag unsupported claims.
- **A / B / C Chunk-Size Benchmarking:** Runs 300-, 500-, and 1,000-character chunk configurations on the same query to compare quality metrics and response latency.

## Run Locally

```bash
git clone [https://github.com/AswathyAln/rag-eval-workbench.git](https://github.com/AswathyAln/rag-eval-workbench.git)
cd rag-eval-workbench
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker

```bash
docker build -t rag-eval-workbench .
docker run -p 8501:8501 -e GEMINI_API_KEY="your_api_key_here" rag-eval-workbench
```
