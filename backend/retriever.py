"""Vector similarity retrieval (top-K) for user queries."""

from config import settings
from embeddings import EmbeddingError, EmbeddingService
from vector_store import QdrantVectorStore, RetrievedChunk, VectorStoreError


class RetrieverError(RuntimeError):
    """Raised when query embedding or vector similarity retrieval fails."""


class VectorRetriever:
    """Embeds a user query and retrieves the top-K chunks from Qdrant Cloud."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: QdrantVectorStore,
        default_top_k: int | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k or settings.retrieval_top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-K semantically similar chunks for a user question."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise RetrieverError("Query text cannot be empty.")

        limit = top_k or self.default_top_k
        try:
            query_vector = self.embedding_service.embed_query(cleaned_query)
            chunks = self.vector_store.search(
                query_vector=query_vector,
                top_k=limit,
                document_id=document_id,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            raise RetrieverError(str(exc)) from exc

        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)
