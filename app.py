import os
import time
import faiss
import numpy as np
import pandas as pd
import streamlit as st
import mlflow
from pypdf import PdfReader
from google import genai

st.set_page_config(
    page_title="Enterprise RAG & MLOps Assistant",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1rem !important;
    }
    h1 {
        padding-top: 0rem !important;
        margin-bottom: 0.25rem !important;
        font-size: 1.9rem !important;
    }
    h2, h3 {
        padding-top: 0.4rem !important;
        margin-bottom: 0.25rem !important;
    }
    hr {
        margin-top: 0.6rem !important;
        margin-bottom: 0.6rem !important;
    }
</style>
""", unsafe_allow_html=True)


api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
client = genai.Client(api_key=api_key) if api_key else None

TRACKING_URI = "sqlite:////tmp/mlflow.db"
EXPERIMENT_NAME = "Enterprise_RAG_Evaluation"

try:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    MLFLOW_ENABLED = True
except Exception as e:
    MLFLOW_ENABLED = False
    MLFLOW_ERROR = str(e)

if "vector_index" not in st.session_state:
    st.session_state.vector_index = None
if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def get_embeddings(texts: list[str], batch_size: int = 25, show_progress: bool = False) -> np.ndarray:
    all_vectors = []
    total_batches = max(1, (len(texts) + batch_size - 1) // batch_size)
    progress_bar = st.progress(0) if show_progress and total_batches > 1 else None
    status_placeholder = st.empty() if show_progress and total_batches > 1 else None

    for batch_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[i:i + batch_size]
        if status_placeholder:
            status_placeholder.caption(f"Embedding batch {batch_idx}/{total_batches} ({len(batch)} chunks)...")

        for attempt in range(4):
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                all_vectors.extend([item.values for item in response.embeddings])
                break
            except Exception as err:
                if "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err):
                    wait_sec = 20 * (attempt + 1)
                    if status_placeholder:
                        status_placeholder.warning(
                            f"Rate limit reached (30k TPM). Waiting {wait_sec}s before retrying batch {batch_idx}/{total_batches}..."
                        )
                    time.sleep(wait_sec)
                else:
                    raise err

        if progress_bar:
            progress_bar.progress(batch_idx / total_batches)

    if status_placeholder:
        status_placeholder.empty()
    if progress_bar:
        progress_bar.empty()

    return np.array(all_vectors, dtype="float32")
st.title("🤖 Enterprise RAG & MLOps Pipeline")
st.markdown(
    "Upload technical PDFs, index them into a **FAISS Vector Store**, and query with "
    "**source-cited LLM answers** + **MLflow telemetry**."
)

with st.expander("ℹ️ Quick Start & Architecture Overview", expanded=False):
    st.markdown("""
    1. **Ingest (Sidebar):** Upload one or more technical PDFs and click **Build FAISS Vector Index**.
    2. **Retrieve & Generate:** Enter a question below to fetch top-k chunks and generate source-cited answers via **Gemini 3.5 Flash**.
    3. **Observe (MLflow):** View real-time latency, `chunk_size`, and model metrics in the live telemetry table below.
    """)

with st.sidebar:
    st.header("1. Document Ingestion & Tuning")
    uploaded_files = st.file_uploader(
        "Upload Technical PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )
    chunk_size = st.slider("Chunk Size (Words)", min_value=200, max_value=1000, value=500, step=100)
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=5, value=3)

    if st.button("Build FAISS Vector Index", type="primary"):
        if not client:
            st.error("Missing GEMINI_API_KEY in Streamlit Secrets.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF document.")
        else:
            with st.spinner("Extracting text & generating Gemini vector embeddings..."):
                try:
                    start_time = time.time()
                    chunks = []
                    for file in uploaded_files:
                        reader = PdfReader(file)
                        for page_num, page in enumerate(reader.pages, start=1):
                            text = page.extract_text() or ""
                            for c in chunk_text(text, chunk_size=chunk_size):
                                chunks.append({
                                    "text": c,
                                    "source": f"{file.name} (Page {page_num})"
                                })

                    if chunks:
                        texts = [item["text"] for item in chunks]
                        embeddings = get_embeddings(texts, batch_size=25, show_progress=True)
                        dimension = embeddings.shape[1]
                        index = faiss.IndexFlatL2(dimension)
                        index.add(embeddings)

                        st.session_state.vector_index = index
                        st.session_state.document_chunks = chunks
                        elapsed = round(time.time() - start_time, 2)
                        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s) in {elapsed}s.")
                    else:
                        st.error("No readable text found in the uploaded PDFs.")
                except Exception as embed_err:
                    st.error(f"Embedding generation failed: {embed_err}")

    st.divider()
    st.markdown("🔗 **[View Source Code on GitHub](https://github.com/ramuanuganti/enterprise-rag-mlops-pipeline)**")
    st.caption("Stack: Python • Streamlit • FAISS • Gemini 3.5 • MLflow")

st.header("2. Ask a Question About Your Documents")
question = st.text_input(
    "Enter your query:",
    placeholder="e.g., What are the key architecture components mentioned in the document?"
)

if st.button("Generate Cited Answer", type="primary"):
    if not client:
        st.error("Missing GEMINI_API_KEY. Please add it under Streamlit Settings -> Secrets.")
    elif st.session_state.vector_index is None:
        st.warning("Please upload and index PDF documents in the sidebar first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant context & generating cited response..."):
            start_time = time.time()

            q_embedding = get_embeddings([question])
            _, indices = st.session_state.vector_index.search(q_embedding, top_k)

            retrieved_contexts = []
            citations = []
            for idx in indices[0]:
                if 0 <= idx < len(st.session_state.document_chunks):
                    item = st.session_state.document_chunks[idx]
                    retrieved_contexts.append(f"[{item['source']}]: {item['text']}")
                    citations.append(item["source"])

            context_block = "\n\n".join(retrieved_contexts)
            unique_citations = ", ".join(sorted(set(citations)))

            prompt = f"""You are an enterprise AI knowledge assistant. Answer the user's question strictly using ONLY the provided context below.
If the answer is not present in the context, state that clearly without guessing. Cite your sources inline using the bracketed document names.

Context:
{context_block}

Question: {question}
Answer:"""

            candidate_models = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3-flash-preview"]
            response = None
            used_model = None
            last_error = None

            for model_name in candidate_models:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt
                    )
                    used_model = model_name
                    break
                except Exception as err:
                    last_error = err
                    continue

            if response is None:
                st.error(f"LLM generation failed across all fallback models: {last_error}")
            else:
                latency = round(time.time() - start_time, 2)

                if MLFLOW_ENABLED:
                    with mlflow.start_run(run_name="rag_query"):
                        mlflow.log_param("chunk_size", chunk_size)
                        mlflow.log_param("top_k", top_k)
                        mlflow.log_param("embedding_model", "gemini-embedding-001")
                        mlflow.log_param("llm_model", used_model)
                        mlflow.log_metric("latency_seconds", latency)
                        mlflow.log_metric("retrieved_chunks", len(retrieved_contexts))

                st.markdown("### AI Response")
                st.markdown(response.text)
                st.info(
                    f"⏱️ **Latency:** {latency}s | 🤖 **Model:** `{used_model}` | "
                    f"📚 **Sources:** {unique_citations} | 📊 **Logged to MLflow**"
                )

st.divider()
st.subheader("📊 Live MLOps Experiment Telemetry (MLflow SQLite Store)")
if MLFLOW_ENABLED:
    runs_df = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    if not runs_df.empty:
        target_cols = [
            "run_id",
            "params.chunk_size",
            "params.top_k",
            "params.llm_model",
            "metrics.latency_seconds",
            "metrics.retrieved_chunks",
        ]
        display_cols = [c for c in target_cols if c in runs_df.columns]
        st.dataframe(runs_df[display_cols].head(10), use_container_width=True)
    else:
        st.caption("No queries logged yet. Run a query above to populate live MLflow telemetry metrics.")
else:
    st.warning(f"MLflow tracking unavailable: {MLFLOW_ERROR}")
