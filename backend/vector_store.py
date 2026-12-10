"""Hosted vector database clients (Pinecone and Qdrant Cloud) and chunk upsert/search operations."""

from dataclasses import dataclass
import time
from pinecone import Pinecone, ServerlessSpec
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from config import settings
from document_processor import DocumentChunk


class VectorStoreError(RuntimeError):
    """Raised when the hosted vector database is unconfigured or fails."""


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    document_id: str
    document_name: str
    source: str
    page_number: int | None
    section: str
    chunk_index: int
    score: float


class QdrantVectorStore:
    """Client wrapper for Qdrant Cloud vector storage and similarity search."""

    provider_name = "qdrant"

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
    ) -> None:
        self.url = (url if url is not None else settings.qdrant_url).strip()
        self.api_key = (api_key if api_key is not None else settings.qdrant_api_key).strip()
        self.collection_name = (
            collection_name or settings.qdrant_collection_name
        ).strip()
        self.vector_size = vector_size or settings.embedding_dimensions
        self._client: QdrantClient | None = None
        self._collection_verified = False

    def is_configured(self) -> bool:
        return bool(self.url and self.api_key)

    def _get_client(self) -> QdrantClient:
        if not self.url or not self.api_key:
            raise VectorStoreError(
                "Hosted vector database is not configured. Set QDRANT_URL and QDRANT_API_KEY in backend/.env."
            )
        if self._client is None:
            self._client = QdrantClient(url=self.url, api_key=self.api_key, timeout=30)
        return self._client

    def ensure_collection(self) -> None:
        """Create or validate the target Qdrant collection and payload index."""
        if self._collection_verified:
            return

        client = self._get_client()
        try:
            exists = client.collection_exists(self.collection_name)
            if not exists:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE,
                    ),
                )
            else:
                info = client.get_collection(self.collection_name)
                vectors_cfg = info.config.params.vectors
                existing_size = getattr(vectors_cfg, "size", None)
                if existing_size is not None and existing_size != self.vector_size:
                    raise VectorStoreError(
                        f"Qdrant collection '{self.collection_name}' has dimension {existing_size}, "
                        f"expected {self.vector_size}."
                    )

            client.create_payload_index(
                collection_name=self.collection_name,
                field_name="document_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            self._collection_verified = True
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to verify Qdrant collection '{self.collection_name}': {exc}") from exc

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Upsert chunk embeddings and metadata into Qdrant Cloud."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("Mismatch between number of chunks and embedding vectors.")
        if not chunks:
            return 0

        self.ensure_collection()
        client = self._get_client()

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=chunk.to_metadata(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        try:
            for start in range(0, len(points), batch_size):
                client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,
                )
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks to Qdrant Cloud: {exc}") from exc

        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search Qdrant Cloud for the top-K most similar chunks."""
        self.ensure_collection()
        client = self._get_client()

        query_filter = None
        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )

        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant similarity search failed: {exc}") from exc

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id") or point.id),
                    text=str(payload.get("text", "")),
                    document_id=str(payload.get("document_id", "")),
                    document_name=str(payload.get("document_name", "Unknown")),
                    source=str(payload.get("source", "Unknown")),
                    page_number=payload.get("page_number"),
                    section=str(payload.get("section", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    score=float(point.score or 0.0),
                )
            )
        return results


class PineconeVectorStore:
    """Client wrapper for Pinecone serverless hosted vector storage and search."""

    provider_name = "pinecone"

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        vector_size: int | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.pinecone_api_key).strip()
        self.index_name = (index_name or settings.pinecone_index_name).strip()
        self.cloud = (cloud or settings.pinecone_cloud).strip()
        self.region = (region or settings.pinecone_region).strip()
        self.vector_size = vector_size or settings.embedding_dimensions
        self._client: Pinecone | None = None
        self._index = None
        self._index_verified = False

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> Pinecone:
        if not self.api_key:
            raise VectorStoreError(
                "Pinecone is not configured. Set PINECONE_API_KEY in backend/.env."
            )
        if self._client is None:
            self._client = Pinecone(api_key=self.api_key)
        return self._client

    def ensure_collection(self) -> None:
        """Create or validate the target Pinecone serverless index."""
        if self._index_verified and self._index is not None:
            return

        client = self._get_client()
        try:
            existing_names = set(client.list_indexes().names())
            if self.index_name not in existing_names:
                client.create_index(
                    name=self.index_name,
                    dimension=self.vector_size,
                    metric="cosine",
                    spec=ServerlessSpec(cloud=self.cloud, region=self.region),
                )
                for _ in range(30):
                    desc = client.describe_index(self.index_name)
                    if getattr(desc, "status", None) and desc.status.get("ready"):
                        break
                    time.sleep(1)
            else:
                desc = client.describe_index(self.index_name)
                existing_dim = getattr(desc, "dimension", None)
                if existing_dim is not None and existing_dim != self.vector_size:
                    raise VectorStoreError(
                        f"Pinecone index '{self.index_name}' has dimension {existing_dim}, "
                        f"expected {self.vector_size}."
                    )

            self._index = client.Index(self.index_name)
            self._index_verified = True
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to verify Pinecone index '{self.index_name}': {exc}"
            ) from exc

    @staticmethod
    def _sanitize_metadata(chunk: DocumentChunk) -> dict:
        metadata = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "source": chunk.source,
            "section": chunk.section,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "text": chunk.text,
        }
        if chunk.page_number is not None:
            metadata["page_number"] = chunk.page_number
        return metadata

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Upsert chunk embeddings and metadata into Pinecone."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("Mismatch between number of chunks and embedding vectors.")
        if not chunks:
            return 0

        self.ensure_collection()
        records = [
            {
                "id": chunk.chunk_id,
                "values": vector,
                "metadata": self._sanitize_metadata(chunk),
            }
            for chunk, vector in zip(chunks, vectors)
        ]

        try:
            for start in range(0, len(records), batch_size):
                self._index.upsert(vectors=records[start : start + batch_size])
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks to Pinecone: {exc}") from exc

        return len(records)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Query Pinecone for the top-K most similar chunks."""
        self.ensure_collection()
        query_filter = {"document_id": {"$eq": document_id}} if document_id else None

        try:
            response = self._index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True,
                filter=query_filter,
            )
        except Exception as exc:
            raise VectorStoreError(f"Pinecone similarity search failed: {exc}") from exc

        matches = getattr(response, "matches", None) or response.get("matches", [])
        results: list[RetrievedChunk] = []
        for match in matches:
            metadata = getattr(match, "metadata", None) or match.get("metadata") or {}
            match_id = getattr(match, "id", None) or match.get("id", "")
            match_score = getattr(match, "score", None)
            if match_score is None:
                match_score = match.get("score", 0.0)
            raw_page = metadata.get("page_number")
            page_number = int(raw_page) if raw_page is not None else None

            results.append(
                RetrievedChunk(
                    chunk_id=str(metadata.get("chunk_id") or match_id),
                    text=str(metadata.get("text", "")),
                    document_id=str(metadata.get("document_id", "")),
                    document_name=str(metadata.get("document_name", "Unknown")),
                    source=str(metadata.get("source", "Unknown")),
                    page_number=page_number,
                    section=str(metadata.get("section", "")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=float(match_score or 0.0),
                )
            )
        return results


def create_vector_store() -> PineconeVectorStore | QdrantVectorStore:
    """Select the configured hosted vector database (Pinecone or Qdrant Cloud)."""
    provider = settings.vector_db_provider
    if provider == "pinecone":
        return PineconeVectorStore()
    if provider == "qdrant":
        return QdrantVectorStore()
    if settings.pinecone_api_key:
        return PineconeVectorStore()
    if settings.qdrant_url and settings.qdrant_api_key:
        return QdrantVectorStore()
    return PineconeVectorStore()
