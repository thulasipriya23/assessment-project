"""PDF/TXT text extraction and chunking with metadata."""

from dataclasses import dataclass
from pathlib import Path
import re
import uuid
import pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
WORDS_PER_TOKEN = 0.75  # ~1000 tokens ≈ 750 words for English prose


class DocumentProcessingError(ValueError):
    """Raised when an uploaded file cannot be validated or extracted."""


@dataclass
class ExtractedSection:
    text: str
    document_id: str
    document_name: str
    source: str
    page_number: int | None = None


@dataclass
class ExtractedDocument:
    document_id: str
    document_name: str
    file_type: str
    sections: list[ExtractedSection]
    total_characters: int


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    document_id: str
    document_name: str
    source: str
    page_number: int | None
    section: str
    chunk_index: int
    token_count: int

    def to_metadata(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "source": self.source,
            "page_number": self.page_number,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "text": self.text,
        }


def _decode_text_bytes(file_bytes: bytes) -> str:
    if b"\x00" in file_bytes:
        raise DocumentProcessingError("The TXT file appears to contain binary data.")

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise DocumentProcessingError("Unable to decode text file with supported encodings.")


def _extract_txt(file_bytes: bytes, document_id: str, filename: str) -> list[ExtractedSection]:
    raw_text = _decode_text_bytes(file_bytes).strip()
    if not raw_text:
        raise DocumentProcessingError("The uploaded TXT file is empty or contains only whitespace.")

    return [
        ExtractedSection(
            text=raw_text,
            document_id=document_id,
            document_name=filename,
            source=filename,
            page_number=None,
        )
    ]


def _extract_pdf(file_bytes: bytes, document_id: str, filename: str) -> list[ExtractedSection]:
    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentProcessingError(f"Could not open PDF file '{filename}': {exc}") from exc

    sections: list[ExtractedSection] = []
    try:
        if pdf_doc.needs_pass:
            raise DocumentProcessingError(
                f"The PDF file '{filename}' is password-protected and cannot be read."
            )

        for page_index in range(len(pdf_doc)):
            page = pdf_doc.load_page(page_index)
            page_text = page.get_text("text").strip()
            if page_text:
                sections.append(
                    ExtractedSection(
                        text=page_text,
                        document_id=document_id,
                        document_name=filename,
                        source=filename,
                        page_number=page_index + 1,
                    )
                )
    finally:
        pdf_doc.close()

    if not sections:
        raise DocumentProcessingError(
            f"No extractable text found in '{filename}'. Empty or scanned image-only PDFs are not supported."
        )

    return sections


def extract_text_from_file(file_bytes: bytes, filename: str) -> ExtractedDocument:
    """Validate and extract text with metadata from a PDF or TXT upload."""
    clean_name = Path(filename or "").name.strip()
    if not clean_name:
        raise DocumentProcessingError("Uploaded file must have a valid filename.")

    extension = Path(clean_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file format '{extension or 'unknown'}'. Only .pdf and .txt files are supported."
        )

    if not file_bytes:
        raise DocumentProcessingError(f"The uploaded file '{clean_name}' is empty.")

    document_id = str(uuid.uuid4())
    if extension == ".pdf":
        sections = _extract_pdf(file_bytes, document_id, clean_name)
    else:
        sections = _extract_txt(file_bytes, document_id, clean_name)

    total_characters = sum(len(section.text) for section in sections)
    return ExtractedDocument(
        document_id=document_id,
        document_name=clean_name,
        file_type=extension.lstrip("."),
        sections=sections,
        total_characters=total_characters,
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count from whitespace-delimited words."""
    word_count = len(text.split())
    if word_count == 0:
        return 0
    return max(1, round(word_count / WORDS_PER_TOKEN))


def _split_text_with_overlap(
    text: str,
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    words = normalized.split(" ")
    max_words = max(1, int(chunk_size_tokens * WORDS_PER_TOKEN))
    overlap_words = max(0, min(max_words - 1, int(overlap_tokens * WORDS_PER_TOKEN)))

    if len(words) <= max_words:
        return [normalized]

    chunks: list[str] = []
    start = 0
    step = max(1, max_words - overlap_words)

    while start < len(words):
        end = min(len(words), start + max_words)

        # Prefer ending on a sentence boundary near the end of the window.
        if end < len(words):
            search_floor = start + int(max_words * 0.7)
            for idx in range(end - 1, search_floor - 1, -1):
                if words[idx].endswith((".", "!", "?")):
                    end = idx + 1
                    break

        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= len(words):
            break

        next_start = end - overlap_words
        if next_start <= start:
            next_start = start + step
        start = next_start

    return chunks


def chunk_document(
    extracted: ExtractedDocument,
    chunk_size_tokens: int = 1000,
    overlap_tokens: int = 120,
) -> list[DocumentChunk]:
    """Split an extracted document into overlapping chunks while preserving metadata."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than chunk_size_tokens.")

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section in extracted.sections:
        section_label = (
            f"Page {section.page_number}"
            if section.page_number is not None
            else "Full Document"
        )
        text_parts = _split_text_with_overlap(
            section.text,
            chunk_size_tokens=chunk_size_tokens,
            overlap_tokens=overlap_tokens,
        )
        for part in text_parts:
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{extracted.document_id}:{chunk_index}"))
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=part,
                    document_id=extracted.document_id,
                    document_name=extracted.document_name,
                    source=section.source,
                    page_number=section.page_number,
                    section=section_label,
                    chunk_index=chunk_index,
                    token_count=estimate_tokens(part),
                )
            )
            chunk_index += 1

    return chunks
