"""Reranking service integration for retrieved document chunks."""

from dataclasses import dataclass, replace
import logging
import cohere

from config import settings
from vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankError(RuntimeError):
    """Raised when reranking fails and fallback is disabled."""


@dataclass
class RerankResult:
    chunks: list[RetrievedChunk]
    reranked: bool
    fallback_reason: str | None = None


class CohereReranker:
    """Reranks candidate chunks using Cohere's Rerank API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        default_top_n: int | None = None,
        allow_fallback: bool | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.cohere_api_key).strip()
        self.model = (model or settings.cohere_rerank_model).strip()
        self.default_top_n = default_top_n or settings.rerank_top_n
        self.allow_fallback = (
            settings.allow_rerank_fallback if allow_fallback is None else allow_fallback
        )
        self._client: cohere.ClientV2 | None = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> cohere.ClientV2:
        if not self.api_key:
            raise RerankError(
                "COHERE_API_KEY is not configured. Set it in backend/.env to enable reranking."
            )
        if self._client is None:
            self._client = cohere.ClientV2(api_key=self.api_key)
        return self._client

    def _fallback(self, chunks: list[RetrievedChunk], top_n: int, reason: str) -> RerankResult:
        if not self.allow_fallback:
            raise RerankError(reason)
        logger.warning("Reranking fallback activated: %s", reason)
        return RerankResult(
            chunks=chunks[:top_n],
            reranked=False,
            fallback_reason=reason,
        )

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> RerankResult:
        """Rerank retrieved chunks and return the top N most relevant chunks."""
        if not chunks:
            return RerankResult(chunks=[], reranked=False, fallback_reason=None)

        limit = max(1, min(top_n or self.default_top_n, len(chunks)))

        if not self.is_configured():
            return self._fallback(
                chunks,
                limit,
                "COHERE_API_KEY is not configured; returning vector similarity order.",
            )

        try:
            client = self._get_client()
            response = client.rerank(
                model=self.model,
                query=query,
                documents=[chunk.text for chunk in chunks],
                top_n=limit,
            )
            reranked_chunks: list[RetrievedChunk] = []
            for item in response.results:
                original = chunks[item.index]
                reranked_chunks.append(
                    replace(original, score=float(item.relevance_score))
                )
            reranked_chunks.sort(key=lambda c: c.score, reverse=True)
            return RerankResult(chunks=reranked_chunks, reranked=True, fallback_reason=None)
        except Exception as exc:
            return self._fallback(
                chunks,
                limit,
                f"Cohere rerank API error ({exc}); fell back to vector similarity order.",
            )
