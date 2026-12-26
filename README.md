# 🤖 Enterprise RAG Document Intelligence & MLOps Pipeline

[![Live Demo](https://shields.io)](YOUR_LIVE_STREAMLIT_URL)
![Python](https://shields.io)
![FAISS](https://shields.io)
![MLflow](https://shields.io)

An end-to-end **Retrieval-Augmented Generation (RAG)** and **MLOps observability** application built to ingest multi-page enterprise PDFs, index dense vector embeddings using **FAISS**, generate strictly grounded, source-cited answers via **Gemini 3.5 Flash**, and track real-time inference telemetry in **MLflow**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Enterprise PDFs] -->|PyPDF Extraction| B[Overlapping Text Chunks]
    B -->|Token-Aware Batching + 429 Retry| C[Gemini Embedding API]
    C -->|IndexFlatL2| D[(FAISS Vector Store)]
    E[User Query] -->|Query Embedding| D
    D -->|Top-K Retrieval| F[Grounded Prompt + Citations]
    F -->|Gemini 3.5 Fallback Chain| G[Cited Answer]
    G -->|Latency & Hyperparameters| H[(MLflow SQLite Telemetry)]
```

---

## ✨ Key Engineering Highlights
* **Rate-Limit-Resilient Document Ingestion:** Extracts multi-page PDFs with configurable word chunking and sliding-window overlap, using token-aware batching (`batch_size=25`) and automatic retry backoff (`HTTP 429`) to handle Free-Tier 30,000 TPM limits smoothly.
* **High-Speed Vector Retrieval (FAISS):** Generates dense `float32` embeddings via `gemini-embedding-001` and indexes them in Meta's **FAISS (`IndexFlatL2`)** for low-latency semantic similarity search.
* **Hallucination-Guardrailed Generation:** Enforces strict context-only prompting with inline document and page citations across a resilient multi-model fallback chain (`gemini-3.5-flash` → `gemini-3.5-flash-lite` → `gemini-3-flash-preview`).
* **Live MLOps Experiment Telemetry (MLflow):** Logs `chunk_size`, `top_k`, `embedding_model`, `llm_model`, `retrieved_chunks`, and `latency_seconds` into a SQLite MLflow tracking store surfaced directly in the dashboard.

---

## 🛠️ Tech Stack
* **Language & Web Framework:** Python, Streamlit
* **Embeddings & Vector Store:** Google GenAI (`gemini-embedding-001`), FAISS (`faiss-cpu`)
* **LLM Inference:** Google Gemini 3.5 Series (`gemini-3.5-flash`)
* **MLOps & Experiment Tracking:** MLflow (`mlflow-skinny`), SQLite, SQLAlchemy
* **Document Parsing & Data Processing:** PyPDF, NumPy, Pandas

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd enterprise-rag-mlops-pipeline
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Gemini API key and start the app:**
   ```bash
   export GEMINI_API_KEY="your_gemini_api_key"
   streamlit run app.py
   ```

