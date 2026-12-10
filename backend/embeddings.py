"""Embedding generation using Google Gemini Embeddings API."""

from google import genai
from google.genai import types

from config import settings


class EmbeddingError(RuntimeError):
    """Raised when embedding configuration or API calls fail."""


class EmbeddingService:
    """Wrapper around Google Gemini's embed_content API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model = (model or settings.gemini_embedding_model).strip()
        self.dimensions = dimensions or settings.embedding_dimensions
        self._client: genai.Client | None = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise EmbeddingError(
                "GEMINI_API_KEY is not configured. Set it in backend/.env to generate embeddings."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 50,
    ) -> list[list[float]]:
        """Generate embedding vectors for a list of text chunks."""
        if not texts:
            return []

        client = self._get_client()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )
            except Exception as exc:
                raise EmbeddingError(f"Gemini embedding request failed: {exc}") from exc

            if not response.embeddings or len(response.embeddings) != len(batch):
                raise EmbeddingError("Gemini embedding API returned an unexpected number of vectors.")

            for item in response.embeddings:
                vectors.append(list(item.values))

        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a user search query."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError("Cannot embed an empty query.")
        vectors = self.embed_texts([cleaned], task_type="RETRIEVAL_QUERY", batch_size=1)
        return vectors[0]
