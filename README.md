# 📄 PDF Semantic Search Engine (Hybrid RAG Pipeline)

A Retrieval-Augmented Generation (RAG) web application built to query dense technical documents, research papers, and reports in plain English. Unlike basic keyword search (`Ctrl + F`) or single-vector pipelines, this app combines **BM25 lexical search** with **dense OpenAI vector embeddings** via Reciprocal Rank Fusion to deliver grounded, page-cited answers.

**Live Demo:** [Click here to try the app](https://your-streamlit-app-link.streamlit.app) *(keep your existing link here)*

---

### 💡 Why I Built This
As a Statistics student at Carleton University, I regularly work with dense technical PDFs and quantitative documentation. I built this end-to-end RAG pipeline to solve the limitations of pure semantic search (which often misses exact technical terms and acronyms) while gaining hands-on engineering experience with hybrid retrieval, session isolation, and LLM grounding.

---

### 🚀 How It Works
1. **Session-Isolated Ingestion:** Uploaded PDFs are parsed via `PyMuPDF`, split into overlapping 1,000-character chunks (`chunk_overlap=200`), and indexed into an isolated, UUID-scoped `ChromaDB` collection per user session.
2. **Hybrid Ensemble Retrieval (RRF):** Combines a `BM25Retriever` (0.4 weight for exact keyword matching) and a `Chroma` vector retriever (0.6 weight for semantic similarity) using Reciprocal Rank Fusion.
3. **Grounded Generation & Citations:** Passes the top retrieved chunks to `OpenAI (gpt-4o-mini)` with strict context-grounding prompts and extracts exact **page-level citations** for every source chunk.
4. **Live Retrieval Telemetry:** Displays end-to-end query latency (ms), indexed chunk counts, and a side-by-side comparison of Top-3 source pages across Dense Vector, BM25, and Hybrid retrieval.

---

### 🛠️ Tech Stack
* **Frontend & Telemetry:** Python, Streamlit
* **Orchestration & Retrieval:** LangChain (`EnsembleRetriever`, `RecursiveCharacterTextSplitter`), `rank_bm25`
* **Vector Store & Embeddings:** ChromaDB (session-isolated collections), OpenAI Embeddings
* **LLM & Parsing:** OpenAI `gpt-4o-mini`, PyMuPDF

---

### 💻 Run Locally

1. **Clone this repository:**
   ```bash
   git clone [https://github.com/harissrinava/pdf-rag-assistant.git](https://github.com/harissrinava/pdf-rag-assistant.git)
   cd pdf-rag-assistant
