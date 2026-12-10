"""Evaluation runner for Mini RAG retrieval, reranking, citations, and no-answer handling."""

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import settings
from document_processor import chunk_document, extract_text_from_file
from embeddings import EmbeddingService
from llm_service import LLMService
from reranker import CohereReranker
from retriever import VectorRetriever
from vector_store import create_vector_store


def compute_metrics(results: list[dict]) -> dict:
    answerable = [r for r in results if r["expect_answer"]]
    unanswerable = [r for r in results if not r["expect_answer"]]

    retrieval_recalls = [1.0 if r["relevant_retrieved"] else 0.0 for r in answerable]
    retrieval_precisions = [r["precision_at_k"] for r in answerable]
    keyword_hits = [r["keyword_match_ratio"] for r in answerable]
    citation_ok = [1.0 if r["citation_valid"] else 0.0 for r in answerable]
    no_answer_ok = [1.0 if not r["has_answer"] else 0.0 for r in unanswerable]

    def avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "retrieval_recall_at_k": avg(retrieval_recalls),
        "retrieval_precision_at_k": avg(retrieval_precisions),
        "answer_keyword_match": avg(keyword_hits),
        "citation_correctness": avg(citation_ok),
        "no_answer_accuracy": avg(no_answer_ok),
    }


def run_offline_check(dataset: list[dict], sample_bytes: bytes) -> int:
    extracted = extract_text_from_file(sample_bytes, "sample_doc.txt")
    chunks = chunk_document(
        extracted,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    all_text = " ".join(chunk.text for chunk in chunks).lower()

    for item in dataset:
        if item["expect_answer"]:
            sub = item["expected_text_substring"].lower()
            assert sub in all_text, f"Expected substring missing from chunks: {sub}"

    print(
        json.dumps(
            {
                "mode": "offline-check",
                "dataset_size": len(dataset),
                "sample_chunks": len(chunks),
                "providers_configured": {
                    "embeddings": EmbeddingService().is_configured(),
                    "vector_store": create_vector_store().is_configured(),
                    "reranker": CohereReranker().is_configured(),
                    "llm": LLMService().is_configured(),
                },
                "note": "Dataset and chunking verified offline. Add API keys to backend/.env and run with --live to execute live RAG evaluation.",
            },
            indent=2,
        )
    )
    return 0


def run_live_evaluation(dataset: list[dict], sample_bytes: bytes) -> int:
    embedder = EmbeddingService()
    store = create_vector_store()
    reranker = CohereReranker()
    llm = LLMService()

    missing = []
    if not embedder.is_configured():
        missing.append("GEMINI_API_KEY")
    if not store.is_configured():
        missing.append("PINECONE_API_KEY (or QDRANT_URL / QDRANT_API_KEY)")
    if not llm.is_configured():
        missing.append("GROQ_API_KEY or GEMINI_API_KEY")

    if missing:
        print(f"Cannot run --live evaluation; missing configuration: {', '.join(missing)}")
        return 1

    extracted = extract_text_from_file(sample_bytes, "sample_doc.txt")
    chunks = chunk_document(
        extracted,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    vectors = embedder.embed_texts([c.text for c in chunks])
    store.upsert_chunks(chunks, vectors)

    retriever = VectorRetriever(embedder, store, default_top_k=settings.retrieval_top_k)
    results: list[dict] = []

    for item in dataset:
        retrieved = retriever.retrieve(item["question"], document_id=extracted.document_id)
        reranked = reranker.rerank(item["question"], retrieved, top_n=settings.rerank_top_n)
        generated = llm.generate_answer(item["question"], reranked.chunks)

        expected_sub = item["expected_text_substring"].lower()
        if item["expect_answer"]:
            relevant_hits = [c for c in reranked.chunks if expected_sub in c.text.lower()]
            relevant_retrieved = len(relevant_hits) > 0
            precision_at_k = len(relevant_hits) / max(1, len(reranked.chunks))

            lower_ans = (
                generated.answer.lower()
                .replace("\u2011", "-")
                .replace("\u202f", " ")
                .replace("\u00a0", " ")
                .replace(",", "")
            )
            keywords = item["expected_answer_keywords"]
            matched_kw = sum(1 for kw in keywords if kw.lower() in lower_ans)
            keyword_ratio = matched_kw / max(1, len(keywords))

            citation_valid = bool(generated.citations) and all(
                f"[{c.index}]" in generated.answer for c in generated.citations
            )
        else:
            relevant_retrieved = False
            precision_at_k = 0.0
            keyword_ratio = 0.0
            citation_valid = not generated.has_answer and len(generated.citations) == 0

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expect_answer": item["expect_answer"],
                "has_answer": generated.has_answer,
                "reranked": reranked.reranked,
                "relevant_retrieved": relevant_retrieved,
                "precision_at_k": precision_at_k,
                "keyword_match_ratio": keyword_ratio,
                "citation_valid": citation_valid,
                "answer": generated.answer,
                "citations_count": len(generated.citations),
            }
        )

    summary = compute_metrics(results)
    print(json.dumps({"mode": "live", "summary": summary, "results": results}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mini RAG pipeline.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run end-to-end evaluation against configured Gemini, Qdrant Cloud, Cohere, and Groq/Gemini APIs.",
    )
    args = parser.parse_args()

    dataset = json.loads((EVAL_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
    sample_bytes = (EVAL_DIR / "sample_doc.txt").read_bytes()

    if args.live:
        return run_live_evaluation(dataset, sample_bytes)
    return run_offline_check(dataset, sample_bytes)


if __name__ == "__main__":
    raise SystemExit(main())
