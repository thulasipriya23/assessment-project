# Mini RAG – AI Document Question Answering System

A modular Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **PyMuPDF**, **Google Gemini Embeddings**, **Qdrant Cloud**, **Cohere Rerank**, and **Groq / Gemini LLMs**, paired with a clean **HTML/CSS/Vanilla JS** interface.

## 1. Project Overview

Mini RAG allows users to upload PDF or TXT documents, index them into a hosted vector database, and ask natural-language questions against their contents. Answers are grounded strictly in the retrieved and reranked document context and include numbered inline citations (`[1]`, `[2]`) linked to source filenames, page numbers, and text snippets.

## 2. Features

- Drag-and-drop and file-browser upload for `.pdf` and `.txt` documents.
- Page-preserving PDF extraction via PyMuPDF and multi-encoding TXT decoding.
- Token-aware overlapping chunking (~1000 tokens, 12% overlap) with full source metadata.
- Real vector embedding generation via Google Gemini (`gemini-embedding-001`).
- Hosted vector storage and cosine similarity search via Qdrant Cloud.
- Two-stage retrieval: top-10 vector search followed by Cohere Rerank (`rerank-v3.5`) down to the top 4 chunks.
- Grounded LLM answer generation via Groq (`llama-3.3-70b-versatile`) or Gemini (`gemini-2.5-flash`) with inline citations and explicit no-answer handling.
- Transparent error handling for unsupported formats, empty or scanned PDFs, empty questions, missing API credentials, and upstream API failures.

## 3. Technology Stack

- **Frontend:** HTML, CSS, Vanilla JavaScript
- **Backend:** Python 3.13, FastAPI, Uvicorn
- **Document Processing:** PyMuPDF (`pymupdf`)
- **Embeddings:** Google Gemini API (`google-genai`, `gemini-embedding-001`)
- **Hosted Vector Database:** Pinecone (`pinecone`) or Qdrant Cloud (`qdrant-client`)
- **Reranking:** Cohere Rerank API (`cohere`, `rerank-v3.5`)
- **LLM Generation:** Groq API (`groq`, `openai/gpt-oss-120b`) or Gemini API (`gemini-2.5-flash`)

## 4. Architecture Diagram

```text
Ingestion Pipeline:
Document Upload → Text Extraction → Chunking → Embeddings → Hosted Vector Database (Qdrant Cloud)

Query Pipeline:
User Query → Query Embedding → Vector Retrieval (Top-10) → Reranking (Top-4) → LLM → Answer with Citations
```

### Project Structure

```text
backend/
    main.py                 # FastAPI app, CORS, static frontend mount, HTTP routes
    config.py               # Environment settings and provider configuration
    document_processor.py   # PDF/TXT extraction and overlapping token-aware chunking
    embeddings.py           # Google Gemini embedding client
    vector_store.py         # Qdrant Cloud collection setup, upsert, and similarity search
    retriever.py            # Top-K query embedding + vector retrieval
    reranker.py             # Cohere Rerank integration with transparent fallback option
    llm_service.py          # Grounded prompt, Groq/Gemini generation, citation alignment
    requirements.txt        # Python dependencies
    .env.example            # Environment variable template
    tests/
        test_mini_rag.py    # Unit and API contract test suite
frontend/
    index.html              # Semantic UI layout
    style.css               # Minimal light-theme styles
    config.js               # Optional backend URL override for static hosting
    script.js               # Upload, chat, citation linking, and error handling
evaluation/
    sample_doc.txt          # Reference document for evaluation
    eval_dataset.json       # 6 Q&A pairs (5 answerable + 1 unanswerable)
    run_eval.py             # Offline check and live end-to-end evaluation runner
render.yaml                 # Render deployment blueprint
vercel.json                 # Vercel static frontend configuration
```

## 5. Installation Instructions

```bash
git clone <your-repo-url>
cd ASSESSMENT
python -m venv backend/.venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  backend\.venv\Scripts\Activate.ps1
  pip install -r backend\requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source backend/.venv/bin/activate
  pip install -r backend/requirements.txt
  ```

## 6. Environment Variable Configuration

Copy `backend/.env.example` to `backend/.env` and fill in your credentials:

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key (used for embeddings, and LLM if `GROQ_API_KEY` is unset) |
| `PINECONE_API_KEY` | Yes (or Qdrant) | — | Pinecone API key (auto-creates `mini-rag-chunks` serverless index if missing) |
| `PINECONE_INDEX_NAME` | No | `mini-rag-chunks` | Pinecone index name |
| `PINECONE_CLOUD` | No | `aws` | Pinecone serverless cloud provider |
| `PINECONE_REGION` | No | `us-east-1` | Pinecone serverless region |
| `QDRANT_URL` | Yes (or Pinecone) | — | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Yes (or Pinecone) | — | Qdrant Cloud API key |
| `GROQ_API_KEY` | Recommended | — | Groq API key for fast LLM answer generation |
| `COHERE_API_KEY` | Recommended | — | Cohere API key for reranking retrieved chunks |
| `QDRANT_COLLECTION_NAME` | No | `mini_rag_chunks` | Qdrant collection name |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini embedding model |
| `EMBEDDING_DIMENSIONS` | No | `768` | Embedding vector dimensionality |
| `CHUNK_SIZE_TOKENS` | No | `1000` | Target tokens per chunk |
| `CHUNK_OVERLAP_TOKENS` | No | `120` | Overlap tokens between consecutive chunks (12%) |
| `RETRIEVAL_TOP_K` | No | `10` | Candidate chunks fetched from Qdrant |
| `RERANK_TOP_N` | No | `4` | Top chunks retained after reranking |
| `COHERE_RERANK_MODEL` | No | `rerank-v3.5` | Cohere rerank model |
| `ALLOW_RERANK_FALLBACK` | No | `true` | Fall back transparently to vector order if Cohere errors |
| `LLM_PROVIDER` | No | `auto` | `auto` (Groq first, then Gemini), `groq`, or `gemini` |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq chat model |
| `GEMINI_LLM_MODEL` | No | `gemini-2.5-flash` | Gemini chat model |
| `CORS_ORIGINS` | No | localhost origins | Comma-separated allowed CORS origins |

Never commit `backend/.env` to version control.

## 7. How to Run Locally

Start the FastAPI backend (which also serves the `frontend/` UI at `/`):

```powershell
backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

## 8. API Endpoint Documentation

### `GET /health`
Returns server status and configuration readiness flags for each external service.

```json
{
  "status": "ok",
  "environment": "development",
  "providers": {
    "embeddings_configured": true,
    "vector_store_configured": true,
    "reranker_configured": true,
    "llm_configured": true,
    "llm_provider": "groq"
  }
}
```

### `POST /upload`
Accepts `multipart/form-data` with a `file` field (`.pdf` or `.txt`). Extracts text, splits into overlapping chunks, generates embeddings, and upserts points to Qdrant Cloud.

Response (`200 OK`):
```json
{
  "document_id": "uuid",
  "filename": "architecture.pdf",
  "file_type": "pdf",
  "pages_extracted": 5,
  "total_characters": 12480,
  "chunks_created": 4,
  "chunks_indexed": 4,
  "indexed": true,
  "message": "Successfully extracted, embedded, and indexed 4 chunk(s)."
}
```

### `POST /query`
Accepts JSON `{ "question": "...", "document_id": "optional-uuid" }`. Runs query embedding → Qdrant top-10 search → Cohere top-4 rerank → grounded LLM generation.

Response (`200 OK`):
```json
{
  "question": "What is the main objective of the document?",
  "answer": "The main objective is to explain the proposed system architecture [1].",
  "citations": [
    {
      "index": 1,
      "document_name": "research_paper.pdf",
      "source": "research_paper.pdf",
      "page": 3,
      "section": "Page 3",
      "snippet": "...",
      "score": 0.9412
    }
  ],
  "has_answer": true,
  "retrieved_count": 10,
  "reranked": true,
  "rerank_fallback_reason": null,
  "provider_used": "groq"
}
```

## 9. Chunking and Retrieval Strategy

- **Chunking (`backend/document_processor.py`):** Normalizes whitespace and splits text per section/page using a word-to-token ratio (`1 token ≈ 0.75 words`), targeting `1000` tokens (~750 words) with `120` tokens (~90 words, 12%) overlap. Window ends snap to sentence boundaries in the last 30% of the window when available.
- **Metadata Preservation:** Every chunk carries `chunk_id` (deterministic UUIDv5), `document_id`, `document_name`, `source`, `page_number` (1-indexed for PDFs), `section`, `chunk_index`, and `token_count`.
- **Retrieval (`backend/retriever.py`):** Embeds the user query with `RETRIEVAL_QUERY` task type and runs cosine similarity search in Qdrant Cloud (`top_k=10`), optionally filtered by `document_id`.

## 10. Reranking Implementation

`backend/reranker.py` integrates Cohere's `ClientV2.rerank` (`rerank-v3.5`), scoring the 10 retrieved candidates against the query and keeping the top `4` (`RERANK_TOP_N`). If `COHERE_API_KEY` is missing or the Cohere API fails, and `ALLOW_RERANK_FALLBACK=true`, the reranker transparently falls back to vector similarity order and includes `rerank_fallback_reason` in the `/query` response. Setting `ALLOW_RERANK_FALLBACK=false` enforces strict failure (`502`).

## 11. LLM Provider Details

`backend/llm_service.py` supports both **Groq** (`openai/gpt-oss-120b`) and **Google Gemini** (`gemini-2.5-flash`) at low temperature (`0.1`). The prompt enforces strict grounding in numbered context excerpts (`[1]`, `[2]`, ...), requires inline citations, and instructs the model to output a fixed insufficient-context response when the answer is missing. Cited indices are renumbered sequentially so inline markers always match the Sources panel.

## 12. Evaluation and Testing

### Automated Unit & API Contract Tests
Run the offline test suite (with mocked external API boundaries):
```powershell
backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```
All **10/10** unit and API contract tests pass (`TestDocumentProcessor`, `TestServices`, and `TestAPIEndpoints`).

### RAG Evaluation Dataset (`evaluation/`)
- [evaluation/eval_dataset.json](evaluation/eval_dataset.json) contains **6 Q&A pairs** (5 answerable factual questions + 1 unanswerable out-of-scope question) paired with [evaluation/sample_doc.txt](evaluation/sample_doc.txt).
- **Offline verification:** `backend\.venv\Scripts\python.exe evaluation\run_eval.py` verifies dataset integrity and chunk coverage.
- **Live evaluation (`backend\.venv\Scripts\python.exe evaluation\run_eval.py --live`):**
  Executed end-to-end against **Google Gemini (`gemini-embedding-001`)**, **Pinecone Serverless (`mini-rag-chunks`)**, **Cohere Rerank (`rerank-v3.5`)**, and **Groq (`openai/gpt-oss-120b`)**:

| Metric | Score | Notes |
| --- | --- | --- |
| Retrieval Recall@K | `1.0` (5/5) | Relevant chunk retrieved for all answerable questions |
| Retrieval Precision@K | `1.0` | All retrieved/reranked chunks for answerable questions matched ground-truth passage |
| Answer Keyword Match | `1.0` | All expected factual terms present across 5/5 answerable responses |
| Citation Correctness | `1.0` (6/6) | Valid inline `[1]` citations for answered questions; `0` citations on unanswerable question |
| No-Answer Accuracy | `1.0` (1/1) | Out-of-scope question (`q6`) returned the explicit insufficient-context response |

## 13. Deployment

- **Live Frontend URL (Vercel):** https://assessment-project-backend-seven.vercel.app/
- **Live Backend URL (Render):** https://assessment-project-1-zamr.onrender.com
  - Verified end-to-end: Vercel static assets (`200 OK`), Render CORS (`Access-Control-Allow-Origin`), `GET /health` (`200 OK`, all 4 providers active), `POST /upload` (`200 OK`, Pinecone indexing), and `POST /query` (`200 OK`, Cohere rerank + Groq grounded citations + no-answer handling).
- **Render (Backend / Full-Stack):** `render.yaml` configures FastAPI (`uvicorn main:app --app-dir backend --host 0.0.0.0 --port $PORT`) with `/health` health checks and environment variables.
- **Vercel (Frontend):** `vercel.json` publishes `frontend/`. `frontend/config.js` routes non-local requests to `https://assessment-project-1-zamr.onrender.com`.

## 14. Known Limitations

- **Scanned PDFs:** PDFs containing only rasterized images without embedded text cannot be parsed because OCR is not included.
- **Single-Collection Scoping:** Without a `document_id` filter, Qdrant searches across all previously indexed documents in the collection.
- **No Persistent Auth/Multi-Tenancy:** Designed as a single-workspace assessment app without user accounts or document deletion UI.
- **External API Dependency:** Full upload/query flows require active `GEMINI_API_KEY`, `QDRANT_URL`/`QDRANT_API_KEY`, `GROQ_API_KEY` (or Gemini LLM), and `COHERE_API_KEY` credentials.

## 15. Future Improvements

- Add a document manager endpoint (`GET /documents`, `DELETE /documents/{id}`) to list and remove indexed documents from Qdrant.
- Add hybrid search (dense + sparse BM25/SPLADE vectors) in Qdrant for exact keyword and acronym queries.
- Add optional OCR fallback (e.g., Tesseract) for scanned PDFs.
- Stream LLM responses via Server-Sent Events (SSE) for lower perceived latency.
