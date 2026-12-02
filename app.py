import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Configure the browser tab title and wide dashboard layout
st.set_page_config(
    page_title="Grounded RAG & Hallucination Eval Workbench",
    layout="wide",
)
# Built-in 4-page policy document so anyone can test the app in one click
SAMPLE_PAGES = [
    (
        1,
        "NovaCloud AI Deployment Policy (v2.4). Section 1: Data Governance. "
        "All production LLM endpoints must log prompt metadata, latency, and token counts "
        "for a minimum of 90 days. Customer personally identifiable information (PII) such as "
        "Social Insurance Numbers, payment card numbers, and home addresses must be redacted "
        "before text is sent to any external embedding or generation API. "
        "Internal prototypes using synthetic data are exempt from the 90-day retention rule.",
    ),
    (
        2,
        "Section 2: Retrieval & Grounding Standards. "
        "Customer-facing Retrieval-Augmented Generation (RAG) assistants must achieve a minimum "
        "faithfulness score of 8 out of 10 on the weekly evaluation suite before release. "
        "Chunk sizes should default to 500 characters with a 15% overlap for policy documents, "
        "while dense technical logs may use 300-character chunks to isolate individual error traces. "
        "Every generated answer must include inline page citations formatted as [Page X].",
    ),
    (
        3,
        "Section 3: Latency Budgets & Incident Escalation. "
        "End-to-end RAG response latency must remain under 3.5 seconds at the 95th percentile (p95). "
        "If hallucination rates exceed 5% across 100 sampled queries, the on-call AI engineer "
        "must trigger a Priority-2 (P2) incident within 30 minutes and roll back to the last "
        "verified prompt configuration. Production rollbacks require approval from either the "
        "AI Platform Lead or the Security Engineering Manager.",
    ),
    (
        4,
        "Section 4: Model Cost & Evaluation Cadence. "
        "Evaluation pipelines should run an automated LLM-as-a-Judge check on every pull request "
        "that modifies chunking logic, retrieval top-k, or system prompts. "
        "Monthly API spend per staging environment is capped at $250 USD. "
        "Teams requesting an exception must submit a written justification to FinOps at least "
        "5 business days before the billing cycle resets.",
    ),
]


# Structured output schema for the LLM-as-a-Judge
class EvalResult(BaseModel):
    faithfulness_score: int = Field(
        description="1-10 score: Are all claims strictly supported by the retrieved context?"
    )
    answer_relevance_score: int = Field(
        description="1-10 score: Does the answer directly address the user's question?"
    )
    retrieval_relevance_score: int = Field(
        description="1-10 score: Did the retrieved chunks actually contain the info needed?"
    )
    unsupported_claims: list[str] = Field(
        description="Specific claims not supported by the context. Empty list if fully grounded."
    )
    reasoning: str = Field(
        description="Brief 1-2 sentence explanation of the evaluation scores."
    )

def extract_pdf_pages(uploaded_file) -> list[tuple[int, str]]:
    reader = PdfReader(uploaded_file)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((idx, text))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]], chunk_size: int, overlap: int
) -> list[dict]:
    chunks = []
    chunk_id = 0

    for page_num, text in pages:
        words = text.split()
        i = 0
        while i < len(words):
            current_words = []
            current_len = 0
            start_i = i

            # Keep adding whole words until the next word would exceed chunk_size
            while i < len(words):
                word = words[i]
                extra = len(word) + (1 if current_words else 0)
                if current_words and current_len + extra > chunk_size:
                    break
                current_words.append(word)
                current_len += extra
                i += 1

            segment = " ".join(current_words).strip()
            if len(segment) > 20:
                chunks.append(
                    {"id": chunk_id, "page": page_num, "text": segment}
                )
                chunk_id += 1

            if i >= len(words):
                break

            # Step back by whole words to build the overlap window
            overlap_len = 0
            back_steps = 0
            for w in reversed(current_words):
                if overlap_len + len(w) > overlap:
                    break
                overlap_len += len(w) + 1
                back_steps += 1

            # Always advance at least 1 word to prevent an infinite loop
            i = max(start_i + 1, i - back_steps)

    return chunks
def get_embeddings(
    client: genai.Client, texts: list[str], model: str
) -> np.ndarray:
    all_vectors = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(model=model, contents=batch)
        all_vectors.extend([emb.values for emb in response.embeddings])
    return np.array(all_vectors, dtype=np.float32)


def retrieve_top_k(
    client: genai.Client,
    chunks: list[dict],
    query: str,
    top_k: int,
    embed_model: str,
) -> list[dict]:
    chunk_texts = [c["text"] for c in chunks]
    doc_embs = get_embeddings(client, chunk_texts, embed_model)
    query_emb = get_embeddings(client, [query], embed_model)[0]

    # Cosine similarity = (A dot B) / (||A|| * ||B||)
    norms = np.linalg.norm(doc_embs, axis=1) * np.linalg.norm(query_emb)
    scores = np.dot(doc_embs, query_emb) / np.where(norms == 0, 1e-10, norms)

    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        item = dict(chunks[idx])
        item["score"] = float(scores[idx])
        results.append(item)
    return results

def generate_grounded_answer(
    client: genai.Client, query: str, retrieved: list[dict], gen_model: str
) -> str:
    context_block = "\n\n".join(
        f"[Page {c['page']}] {c['text']}" for c in retrieved
    )
    prompt = f"""You are a precise document assistant.
Answer the question using ONLY the context below.
- For broad or summary questions (like "what is this document about?"), synthesize a concise overview directly from the details visible in the retrieved context.
- Cite sources inline using [Page X] after every factual claim.
- Only say "The provided document does not contain this information." if the retrieved context has zero relevant clues to answer or summarize the question.

Context:
{context_block}

Question: {query}
Answer:"""

    response = client.models.generate_content(
        model=gen_model,
        contents=prompt,
    )
    return response.text.strip()

def evaluate_with_judge(
    client: genai.Client,
    query: str,
    retrieved: list[dict],
    answer: str,
    gen_model: str,
) -> EvalResult:
    context_block = "\n\n".join(
        f"[Page {c['page']}] {c['text']}" for c in retrieved
    )
    judge_prompt = f"""You are an impartial AI evaluation judge auditing a RAG system.
Evaluate the generated answer strictly against the retrieved context.
Identify ANY factual claim in the answer that is not directly supported by the context.

Question: {query}

Retrieved Context:
{context_block}

Generated Answer:
{answer}"""

    response = client.models.generate_content(
        model=gen_model,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvalResult,
        ),
    )
    return EvalResult.model_validate_json(response.text)


def run_rag_pipeline(
    client: genai.Client,
    pages: list[tuple[int, str]],
    query: str,
    chunk_size: int,
    overlap: int,
    top_k: int,
    gen_model: str,
    embed_model: str,
) -> dict:
    start_time = time.perf_counter()
    chunks = chunk_pages(pages, chunk_size, overlap)
    retrieved = retrieve_top_k(client, chunks, query, top_k, embed_model)
    answer = generate_grounded_answer(client, query, retrieved, gen_model)
    rag_latency = time.perf_counter() - start_time

    eval_result = evaluate_with_judge(client, query, retrieved, answer, gen_model)
    avg_sim = float(np.mean([c["score"] for c in retrieved])) if retrieved else 0.0

    return {
        "chunk_size": chunk_size,
        "num_chunks": len(chunks),
        "retrieved": retrieved,
        "avg_similarity": round(avg_sim, 3),
        "answer": answer,
        "latency_s": round(rag_latency, 2),
        "eval": eval_result,
    }

# --- Sidebar Configuration ---
st.sidebar.header("Configuration")

default_key = os.getenv("GEMINI_API_KEY", "")
try:
    default_key = st.secrets.get("GEMINI_API_KEY", default_key)
except Exception:
    pass

api_key = st.sidebar.text_input(
    "Gemini API Key", value=default_key, type="password"
)
gen_model = st.sidebar.selectbox(
    "Generation & Judge Model", ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
)
embed_model = st.sidebar.text_input(
    "Embedding Model", value="gemini-embedding-001"
)

st.sidebar.divider()
st.sidebar.subheader("Document Source")
uploaded_pdf = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
use_sample = st.sidebar.checkbox(
    "Use built-in NovaCloud Policy sample", value=(uploaded_pdf is None)
)

st.sidebar.divider()
st.sidebar.subheader("Single-Run Parameters")
chunk_size = st.sidebar.slider("Chunk Size (characters)", 200, 1200, 500, 50)
overlap = st.sidebar.slider("Chunk Overlap (characters)", 0, 200, 75, 25)
top_k = st.sidebar.slider("Top-K Retrieved Chunks", 1, 6, 3)

# --- Main Page Header ---
st.title("Grounded RAG & Hallucination Evaluation Workbench")
st.caption(
    "Semantic retrieval, inline source citations, automated LLM-as-a-Judge auditing, and chunk-size benchmarking."
)

if uploaded_pdf is not None and not use_sample:
    pages = extract_pdf_pages(uploaded_pdf)
    doc_label = f"Uploaded PDF: {uploaded_pdf.name} ({len(pages)} pages)"
else:
    pages = SAMPLE_PAGES
    doc_label = "Sample Document: NovaCloud AI Deployment Policy (4 pages)"

st.info(f"Active Document — **{doc_label}**")

default_question = (
    "What is the p95 latency limit, and when must an engineer trigger a P2 incident?"
)
query = st.text_input("Ask a question about the document:", value=default_question)

tab1, tab2 = st.tabs(
    ["1. Interactive RAG Inspector", "2. Chunk-Size Benchmark (300 vs 500 vs 1,000)"]
)

# --- TAB 1: Single Configuration Inspector ---
with tab1:
    if st.button("Run Grounded Query & Evaluate", type="primary"):
        if not api_key:
            st.error("Enter a Gemini API key in the sidebar first.")
        elif not query.strip():
            st.warning("Enter a question to evaluate.")
        else:
            client = genai.Client(api_key=api_key)
            with st.spinner("Embedding chunks, retrieving, generating, and auditing..."):
                res = run_rag_pipeline(
                    client,
                    pages,
                    query,
                    chunk_size,
                    min(overlap, chunk_size // 2),
                    top_k,
                    gen_model,
                    embed_model,
                )

            ev = res["eval"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Faithfulness", f"{ev.faithfulness_score}/10")
            m2.metric("Answer Relevance", f"{ev.answer_relevance_score}/10")
            m3.metric("Retrieval Relevance", f"{ev.retrieval_relevance_score}/10")
            m4.metric("RAG Latency", f"{res['latency_s']} s")

            st.subheader("Grounded Answer")
            st.markdown(res["answer"])

            if ev.unsupported_claims:
                st.error(
                    "**Potential Hallucinations Detected:**\n"
                    + "\n".join(f"- {claim}" for claim in ev.unsupported_claims)
                )
            else:
                st.success(
                    "Hallucination Check Passed: No unsupported claims detected."
                )

            st.caption(f"**Judge Reasoning:** {ev.reasoning}")

            st.subheader(
                f"Retrieved Evidence (Top {len(res['retrieved'])} of {res['num_chunks']} chunks | Avg Similarity: {res['avg_similarity']})"
            )
            for idx, chunk in enumerate(res["retrieved"], start=1):
                with st.expander(
                    f"Rank #{idx} — Page {chunk['page']} (Cosine Similarity: {chunk['score']:.3f})"
                ):
                    st.write(chunk["text"])

# --- TAB 2: Multi-Config Chunk Benchmark ---
with tab2:
    st.markdown(
        "Compare **Config A (300 chars)**, **Config B (500 chars)**, and **Config C (1,000 chars)** "
        "on the exact same question to measure how chunking affects retrieval quality, faithfulness, and latency."
    )

    if st.button("Run A / B / C Experiment", type="primary"):
        if not api_key:
            st.error("Enter a Gemini API key in the sidebar first.")
        elif not query.strip():
            st.warning("Enter a question above to benchmark.")
        else:
            client = genai.Client(api_key=api_key)
            configs = [
                ("Config A (300 chars)", 300),
                ("Config B (500 chars)", 500),
                ("Config C (1,000 chars)", 1000),
            ]
            progress = st.progress(0)
            exp_results = []

            for i, (label, size) in enumerate(configs):
                with st.spinner(f"Running {label}..."):
                    out = run_rag_pipeline(
                        client,
                        pages,
                        query,
                        chunk_size=size,
                        overlap=int(size * 0.15),
                        top_k=top_k,
                        gen_model=gen_model,
                        embed_model=embed_model,
                    )
                    out["label"] = label
                    exp_results.append(out)
                progress.progress((i + 1) / len(configs))

            rows = []
            for r in exp_results:
                ev = r["eval"]
                rows.append(
                    {
                        "Configuration": r["label"],
                        "Total Chunks": r["num_chunks"],
                        "Avg Cosine Sim": r["avg_similarity"],
                        "Retrieval Relevance (/10)": ev.retrieval_relevance_score,
                        "Faithfulness (/10)": ev.faithfulness_score,
                        "Answer Relevance (/10)": ev.answer_relevance_score,
                        "Unsupported Claims": len(ev.unsupported_claims),
                        "Latency (s)": r["latency_s"],
                    }
                )
            df = pd.DataFrame(rows)
            st.subheader("Experiment Results Table")
            st.dataframe(df, use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Quality Scores by Chunk Size")
                score_df = df.set_index("Configuration")[
                    [
                        "Retrieval Relevance (/10)",
                        "Faithfulness (/10)",
                        "Answer Relevance (/10)",
                    ]
                ]
                st.bar_chart(score_df)
            with c2:
                st.subheader("Response Latency (Seconds)")
                lat_df = df.set_index("Configuration")[["Latency (s)"]]
                st.bar_chart(lat_df)

            st.subheader("Detailed Outputs per Configuration")
            for r in exp_results:
                ev = r["eval"]
                status = (
                    "Grounded"
                    if not ev.unsupported_claims
                    else f"{len(ev.unsupported_claims)} Unsupported Claim(s)"
                )
                with st.expander(f"{r['label']} — {status} ({r['latency_s']}s)"):
                    st.markdown(r["answer"])
                    st.caption(f"Judge Notes: {ev.reasoning}")