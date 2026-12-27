🤖 Enterprise RAG Document Intelligence & MLOps Pipeline

Live Demo: Launch Enterprise RAG & MLOps App
An end-to-end Retrieval-Augmented Generation (RAG) and MLOps observability application built to ingest multi-page enterprise PDFs, index dense vector embeddings using FAISS, generate strictly grounded, source-cited answers via Gemini 3.5 Flash, and track real-time inference telemetry in MLflow.

🎯 Overview & Business Use Case

Organizations often store critical policies, manuals, and compliance reports across lengthy PDFs that are slow to search manually. This pipeline combines semantic vector retrieval with generative AI so teams get fast, verifiable answers backed by inline document and page citations—minimizing hallucinations.

🏗 System Architecture

Show Code
Download diagram SVG

✨ Key Engineering Highlights

• Rate-Limit-Resilient Document Ingestion: Extracts multi-page PDFs with configurable word chunking and sliding-window overlap, using token-aware batching (batch_size=25) and automatic retry backoff (HTTP 429) to handle Free-Tier 30,000 TPM limits smoothly.
• High-Speed Vector Retrieval (FAISS): Generates dense float32 embeddings via gemini-embedding-001 and indexes them in Meta's FAISS (IndexFlatL2) for low-latency semantic similarity search.
• Hallucination-Guardrailed Generation: Enforces strict context-only prompting with inline document and page citations across a resilient multi-model fallback chain (gemini-3.5-flash → gemini-3.5-flash-lite → gemini-3-flash-preview).
• Live MLOps Experiment Telemetry (MLflow): Logs chunk_size, top_k, embedding_model, llm_model, retrieved_chunks, and latency_seconds into a SQLite MLflow tracking store surfaced directly in the dashboard.

🛠 Tech Stack

• Language & Web Framework: Python, Streamlit
• Embeddings & Vector Store: Google GenAI (gemini-embedding-001), FAISS (faiss-cpu)
• LLM Inference: Google Gemini 3.5 Series (gemini-3.5-flash)
• MLOps & Experiment Tracking: MLflow (mlflow-skinny), SQLite, SQLAlchemy
• Document Parsing & Data Processing: PyPDF, NumPy, Pandas

📁 Project Structure

Show Code
Download diagram SVG

🚀 Run Locally

1. Clone the repository:bash
git clone https://github.com/ramuanuganti/enterprise-rag-mlops-pipeline.git
cd enterprise-rag-mlops-pipeline
Use code with caution.
2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Set your Gemini API key and start the app:bash
export GEMINI_API_KEY="your_gemini_api_key"
streamlit run app.py
Use code with caution.

## Core Capabilities

* **Resilient PDF Processing:** Splits multi-page files using sliding windows and batched requests (`batch_size=25`) with automatic backoff retries to stay within API rate limits.
* **Fast Vector Search:** Converts text into `float32` vectors and queries a local L2 index (`IndexFlatL2`) for low-latency document matching.
* **Grounded Answers:** Restricts responses strictly to retrieved passages with page numbers and switches across backup models if a primary endpoint fails.
* **Live Telemetry:** Records chunk sizes, top-k counts, model names, and response latency in a local SQLite database shown inside the app.

## Technologies Used

* **App & UI:** Python, Streamlit
* **Vector & Embeddings:** Google GenAI (`gemini-embedding-001`), FAISS (`faiss-cpu`)
* **Generation:** Google Gemini 3.5 series (`gemini-3.5-flash`)
* **Tracking & Storage:** MLflow (`mlflow-skinny`), SQLite, SQLAlchemy
* **Data Handling:** PyPDF, NumPy, Pandas

## Repository Layout

```text
enterprise-rag-mlops-pipeline/
├── app.py               # Streamlit UI, RAG pipeline, and MLflow telemetry dashboard
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation and architecture
```

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ramuanuganti/enterprise-rag-mlops-pipeline.git
   cd enterprise-rag-mlops-pipeline
   ```

2. **Install packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key and run:**
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   streamlit run app.py
   ```


<!-- # 🤖 Enterprise RAG Document Intelligence & MLOps Pipeline

**Live Demo:** [Launch Enterprise RAG & MLOps App](https://enterprise-rag-mlops-pipeline.streamlit.app/)


An end-to-end **Retrieval-Augmented Generation (RAG)** and **MLOps observability** application built to ingest multi-page enterprise PDFs, index dense vector embeddings using **FAISS**, generate strictly grounded, source-cited answers via **Gemini 3.5 Flash**, and track real-time inference telemetry in **MLflow**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Enterprise PDFs] -->|PyPDF Chunking| B[Text Chunks]
    B -->|Batched Embeddings| C[Gemini Embedding API]
    C -->|IndexFlatL2| D[(FAISS Vector Store)]
    E[User Query] -->|Query Vector| D
    D -->|Top-K Context| F[Grounded Prompt]
    F -->|Gemini 3.5 Fallback| G[Cited Answer]
    G -->|Telemetry Logs| H[(MLflow SQLite Store)]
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
   ``` -->
