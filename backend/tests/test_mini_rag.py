"""End-to-end unit and API contract tests for Mini RAG (offline-safe with mocked external APIs)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from document_processor import DocumentProcessingError, chunk_document, extract_text_from_file
from embeddings import EmbeddingError, EmbeddingService
from llm_service import LLMService, LLMServiceError, NO_ANSWER_MESSAGE
from main import app
from reranker import CohereReranker, RerankError
from retriever import RetrieverError, VectorRetriever
from vector_store import PineconeVectorStore, QdrantVectorStore, RetrievedChunk, VectorStoreError


def build_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestDocumentProcessor(unittest.TestCase):
    def test_extracts_multipage_pdf_and_skips_blank_pages(self) -> None:
        pdf_bytes = build_pdf(["", "Page two content.", "Page three content."])
        doc = extract_text_from_file(pdf_bytes, "report.pdf")
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(len(doc.sections), 2)
        self.assertEqual(doc.sections[0].page_number, 2)
        self.assertEqual(doc.sections[1].page_number, 3)

    def test_decodes_cp1252_txt(self) -> None:
        raw = "Café overview — Mini RAG".encode("cp1252")
        doc = extract_text_from_file(raw, "notes.txt")
        self.assertIn("Café", doc.sections[0].text)
        self.assertIsNone(doc.sections[0].page_number)

    def test_rejects_corrupt_pdf_binary_txt_and_unsupported_ext(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            extract_text_from_file(b"%PDF-not-valid", "broken.pdf")
        with self.assertRaises(DocumentProcessingError):
            extract_text_from_file(b"abc\x00def", "binary.txt")
        with self.assertRaises(DocumentProcessingError):
            extract_text_from_file(b"hello", "slides.pptx")
        with self.assertRaises(DocumentProcessingError):
            extract_text_from_file(build_pdf([""]), "blank.pdf")

    def test_chunk_overlap_and_metadata(self) -> None:
        text = " ".join(f"Sentence {i} discusses vector search." for i in range(400))
        doc = extract_text_from_file(text.encode("utf-8"), "long.txt")
        chunks = chunk_document(doc, chunk_size_tokens=1000, overlap_tokens=120)
        self.assertGreaterEqual(len(chunks), 3)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.document_id, doc.document_id)
            self.assertEqual(chunk.document_name, "long.txt")
            self.assertEqual(chunk.section, "Full Document")


class TestServices(unittest.TestCase):
    def test_embedding_and_vector_store_require_config(self) -> None:
        embedder = EmbeddingService(api_key="")
        with self.assertRaises(EmbeddingError):
            embedder.embed_texts(["hello"])

        store = QdrantVectorStore(url="", api_key="")
        with self.assertRaises(VectorStoreError):
            store.ensure_collection()

        pc_store = PineconeVectorStore(api_key="")
        with self.assertRaises(VectorStoreError):
            pc_store.ensure_collection()

    def test_pinecone_auto_create_upsert_and_search(self) -> None:
        pc_store = PineconeVectorStore(
            api_key="pcsk_test",
            index_name="mini-rag-chunks",
            vector_size=768,
        )
        mock_pc = MagicMock()
        mock_pc.list_indexes.return_value = SimpleNamespace(names=lambda: [])
        mock_pc.describe_index.return_value = SimpleNamespace(
            status={"ready": True}, dimension=768
        )
        mock_index = MagicMock()
        mock_index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="c-1",
                    score=0.93,
                    metadata={
                        "chunk_id": "c-1",
                        "document_id": "doc-1",
                        "document_name": "notes.txt",
                        "source": "notes.txt",
                        "section": "Full Document",
                        "chunk_index": 0,
                        "text": "Pinecone serverless works.",
                    },
                )
            ]
        )
        mock_pc.Index.return_value = mock_index
        pc_store._client = mock_pc

        doc = extract_text_from_file(b"Pinecone serverless works.", "notes.txt")
        chunks = chunk_document(doc)
        upserted = pc_store.upsert_chunks(chunks, [[0.1] * 768])
        self.assertEqual(upserted, 1)
        mock_pc.create_index.assert_called_once()
        mock_index.upsert.assert_called_once()

        hits = pc_store.search([0.1] * 768, top_k=5, document_id=doc.document_id)
        self.assertEqual(len(hits), 1)
        self.assertIsNone(hits[0].page_number)
        self.assertEqual(hits[0].text, "Pinecone serverless works.")

    def test_retriever_and_reranker_fallback_and_strict_mode(self) -> None:
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 768
        sample = [
            RetrievedChunk(
                chunk_id=f"c-{i}",
                text=f"Chunk {i}",
                document_id="d1",
                document_name="doc.pdf",
                source="doc.pdf",
                page_number=i + 1,
                section=f"Page {i + 1}",
                chunk_index=i,
                score=0.9 - i * 0.05,
            )
            for i in range(5)
        ]
        mock_store = MagicMock()
        mock_store.search.return_value = sample

        retriever = VectorRetriever(mock_embedder, mock_store, default_top_k=10)
        with self.assertRaises(RetrieverError):
            retriever.retrieve("   ")
        hits = retriever.retrieve("question")
        self.assertEqual(len(hits), 5)

        reranker = CohereReranker(api_key="key", default_top_n=3, allow_fallback=True)
        reranker._client = MagicMock()
        reranker._client.rerank.side_effect = RuntimeError("API down")
        fallback = reranker.rerank("question", hits)
        self.assertFalse(fallback.reranked)
        self.assertEqual(len(fallback.chunks), 3)
        self.assertIn("API down", fallback.fallback_reason or "")

        strict = CohereReranker(api_key="key", default_top_n=3, allow_fallback=False)
        strict._client = reranker._client
        with self.assertRaises(RerankError):
            strict.rerank("question", hits)

    def test_llm_out_of_range_citation_and_no_answer(self) -> None:
        svc = LLMService(provider="groq", groq_api_key="k", gemini_api_key="")
        chunk = RetrievedChunk(
            chunk_id="c-0",
            text="FastAPI powers the backend.",
            document_id="d1",
            document_name="arch.pdf",
            source="arch.pdf",
            page_number=4,
            section="Page 4",
            chunk_index=0,
            score=0.9,
        )
        svc._groq_client = MagicMock()
        svc._groq_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="FastAPI powers the backend [1] [99].")
                )
            ]
        )
        res = svc.generate_answer("What powers the backend?", [chunk])
        self.assertTrue(res.has_answer)
        self.assertEqual(res.answer, "FastAPI powers the backend [1].")
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.citations[0].page, 4)

        svc._groq_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="FastAPI powers the backend【1†L1-L3】.")
                )
            ]
        )
        lenticular_res = svc.generate_answer("What powers the backend?", [chunk])
        self.assertTrue(lenticular_res.has_answer)
        self.assertEqual(lenticular_res.answer, "FastAPI powers the backend[1].")
        self.assertEqual(len(lenticular_res.citations), 1)

        svc._groq_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=NO_ANSWER_MESSAGE))]
        )
        no_ans = svc.generate_answer("Unrelated question?", [chunk])
        self.assertFalse(no_ans.has_answer)
        self.assertEqual(no_ans.citations, [])


class TestAPIEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_frontend_assets(self) -> None:
        health = self.client.get(
            "/health",
            headers={"Origin": "https://assessment-project-backend-seven.vercel.app"},
        )
        self.assertEqual(health.status_code, 200)
        self.assertIn(
            health.headers.get("access-control-allow-origin"),
            {"*", "https://assessment-project-backend-seven.vercel.app"},
        )
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/logo.svg").status_code, 200)

    def test_upload_validation_and_provider_errors(self) -> None:
        r_bad = self.client.post("/upload", files={"file": ("bad.docx", b"123", "application/octet-stream")})
        self.assertEqual(r_bad.status_code, 400)

        with patch("main.embedding_service.is_configured", return_value=True), \
             patch("main.vector_store.is_configured", return_value=False):
            r_no_db = self.client.post("/upload", files={"file": ("ok.txt", b"Hello RAG", "text/plain")})
            self.assertEqual(r_no_db.status_code, 503)

        with patch("main.embedding_service.is_configured", return_value=True), \
             patch("main.embedding_service.embed_texts", side_effect=EmbeddingError("Quota exceeded")), \
             patch("main.vector_store.is_configured", return_value=True):
            r_err = self.client.post("/upload", files={"file": ("ok.txt", b"Hello RAG", "text/plain")})
            self.assertEqual(r_err.status_code, 502)

    def test_query_zero_chunks_and_provider_errors(self) -> None:
        r_empty = self.client.post("/query", json={"question": "   "})
        self.assertEqual(r_empty.status_code, 400)

        with patch("main.embedding_service.is_configured", return_value=True), \
             patch("main.vector_store.is_configured", return_value=True), \
             patch("main.llm_service.is_configured", return_value=True), \
             patch("main.retriever.retrieve", return_value=[]):
            r_none = self.client.post("/query", json={"question": "Anything?"})
            self.assertEqual(r_none.status_code, 200)
            body = r_none.json()
            self.assertFalse(body["has_answer"])
            self.assertEqual(body["citations"], [])


if __name__ == "__main__":
    unittest.main()
