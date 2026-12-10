"""Application entry point and HTTP API routes for Mini RAG."""

from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from document_processor import (
    DocumentProcessingError,
    chunk_document,
    extract_text_from_file,
)
from embeddings import EmbeddingError, EmbeddingService
from llm_service import LLMService, LLMServiceError
from reranker import CohereReranker, RerankError
from retriever import RetrieverError, VectorRetriever
from vector_store import VectorStoreError, create_vector_store

app = FastAPI(title="Mini RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=r"https://[a-zA-Z0-9-]+\.vercel\.app",
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_service = EmbeddingService()
vector_store = create_vector_store()
retriever = VectorRetriever(embedding_service, vector_store)
reranker = CohereReranker()
llm_service = LLMService()


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question about uploaded documents.")
    document_id: str | None = Field(
        default=None,
        description="Optional document identifier to scope retrieval.",
    )


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "environment": settings.app_env,
        "providers": {
            "embeddings_configured": embedding_service.is_configured(),
            "vector_store_configured": vector_store.is_configured(),
            "vector_store_provider": vector_store.provider_name if vector_store.is_configured() else None,
            "reranker_configured": reranker.is_configured(),
            "llm_configured": llm_service.is_configured(),
            "llm_provider": llm_service.resolve_provider(),
        },
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    file_bytes = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_size_mb} MB upload limit.",
        )

    try:
        extracted = extract_text_from_file(file_bytes, file.filename or "")
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunks = chunk_document(
        extracted,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )

    if not embedding_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="Embedding provider is not configured. Set GEMINI_API_KEY in backend/.env.",
        )

    if not vector_store.is_configured():
        raise HTTPException(
            status_code=503,
            detail="Hosted vector database is not configured. Set PINECONE_API_KEY (or QDRANT_URL and QDRANT_API_KEY) in backend/.env.",
        )

    try:
        vectors = embedding_service.embed_texts([chunk.text for chunk in chunks])
        indexed_count = vector_store.upsert_chunks(chunks, vectors)
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "document_id": extracted.document_id,
        "filename": extracted.document_name,
        "file_type": extracted.file_type,
        "pages_extracted": len(extracted.sections),
        "total_characters": extracted.total_characters,
        "chunks_created": len(chunks),
        "chunks_indexed": indexed_count,
        "indexed": True,
        "message": f"Successfully extracted, embedded, and indexed {indexed_count} chunk(s).",
    }


@app.post("/query")
def query_documents(payload: QueryRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if not embedding_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="Embedding provider is not configured. Set GEMINI_API_KEY in backend/.env.",
        )

    if not vector_store.is_configured():
        raise HTTPException(
            status_code=503,
            detail="Hosted vector database is not configured. Set PINECONE_API_KEY (or QDRANT_URL and QDRANT_API_KEY) in backend/.env.",
        )

    if not llm_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="LLM provider is not configured. Set GROQ_API_KEY or GEMINI_API_KEY in backend/.env.",
        )

    try:
        retrieved_chunks = retriever.retrieve(
            query=question,
            top_k=settings.retrieval_top_k,
            document_id=payload.document_id,
        )
    except RetrieverError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not retrieved_chunks:
        generated = llm_service.generate_answer(question, [])
        return {
            "question": question,
            "answer": generated.answer,
            "citations": [],
            "has_answer": False,
            "retrieved_count": 0,
            "reranked": False,
            "rerank_fallback_reason": None,
            "provider_used": None,
        }

    try:
        rerank_result = reranker.rerank(
            query=question,
            chunks=retrieved_chunks,
            top_n=settings.rerank_top_n,
        )
    except RerankError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        generated = llm_service.generate_answer(question, rerank_result.chunks)
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "question": question,
        "answer": generated.answer,
        "citations": [citation.to_dict() for citation in generated.citations],
        "has_answer": generated.has_answer,
        "retrieved_count": len(retrieved_chunks),
        "reranked": rerank_result.reranked,
        "rerank_fallback_reason": rerank_result.fallback_reason,
        "provider_used": generated.provider_used,
    }


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
