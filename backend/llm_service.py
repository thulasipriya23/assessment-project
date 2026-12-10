"""Grounded LLM answer generation with inline citations."""

from dataclasses import dataclass
import re

from google import genai
from google.genai import types
from groq import Groq

from config import settings
from vector_store import RetrievedChunk

NO_ANSWER_MESSAGE = (
    "The uploaded documents do not contain enough information to answer this question."
)

SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. "
    "Answer the user's question using ONLY the provided numbered context excerpts. "
    "Do not use outside knowledge or invent any facts. "
    "Keep your answer concise, direct, and accurate. "
    "Cite every claim inline using plain ASCII square brackets like [1] or [2] (never use 【1】 or line ranges). "
    f"If the provided context does not contain sufficient information to answer the question, "
    f'respond strictly with: "{NO_ANSWER_MESSAGE}"'
)


class LLMServiceError(RuntimeError):
    """Raised when LLM configuration or generation fails."""


@dataclass
class Citation:
    index: int
    document_name: str
    source: str
    page: int | None
    section: str
    snippet: str
    score: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "document_name": self.document_name,
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "snippet": self.snippet,
            "score": round(self.score, 4),
        }


@dataclass
class GeneratedAnswer:
    answer: str
    citations: list[Citation]
    has_answer: bool
    provider_used: str | None = None


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        location = f"Page {chunk.page_number}" if chunk.page_number is not None else chunk.section
        header = f"[{idx}] Source: {chunk.document_name}"
        if location:
            header += f" ({location})"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def _normalize_citations(raw_answer: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation], bool]:
    cleaned = raw_answer.strip()
    # Normalize lenticular citation markers (e.g. 【1†L2-L4】 or 【1】) into [1].
    cleaned = re.sub(r"【(\d+)(?:†[^】]*)?】", r"[\1]", cleaned)
    if not cleaned or NO_ANSWER_MESSAGE.lower() in cleaned.lower():
        return NO_ANSWER_MESSAGE, [], False

    # Find valid referenced chunk indices in order of first appearance.
    referenced_numbers: list[int] = []
    for match in re.finditer(r"\[(\d+)\]", cleaned):
        num = int(match.group(1))
        if 1 <= num <= len(chunks) and num not in referenced_numbers:
            referenced_numbers.append(num)

    # If the model answered without brackets, include all context chunks with original numbering.
    if not referenced_numbers:
        citations = [
            Citation(
                index=idx,
                document_name=chunk.document_name,
                source=chunk.source,
                page=chunk.page_number,
                section=chunk.section,
                snippet=chunk.text,
                score=chunk.score,
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]
        return cleaned, citations, True

    # Renumber cited chunks sequentially ([3] -> [1]) so inline badges match the Sources list.
    remap = {old_num: new_num for new_num, old_num in enumerate(referenced_numbers, start=1)}

    def _replace_marker(match: re.Match) -> str:
        old_num = int(match.group(1))
        if old_num in remap:
            return f"[{remap[old_num]}]"
        return ""

    normalized_answer = re.sub(r"\[(\d+)\]", _replace_marker, cleaned)
    normalized_answer = re.sub(r"\s{2,}", " ", normalized_answer)
    normalized_answer = re.sub(r"\s+([.,;:!?])", r"\1", normalized_answer).strip()

    citations = []
    for old_num in referenced_numbers:
        chunk = chunks[old_num - 1]
        citations.append(
            Citation(
                index=remap[old_num],
                document_name=chunk.document_name,
                source=chunk.source,
                page=chunk.page_number,
                section=chunk.section,
                snippet=chunk.text,
                score=chunk.score,
            )
        )

    return normalized_answer, citations, True


class LLMService:
    """Generates grounded answers with inline citations via Groq or Gemini."""

    def __init__(
        self,
        provider: str | None = None,
        groq_api_key: str | None = None,
        groq_model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
    ) -> None:
        self.provider = (provider or settings.llm_provider).strip().lower()
        self.groq_api_key = (
            groq_api_key if groq_api_key is not None else settings.groq_api_key
        ).strip()
        self.groq_model = (groq_model or settings.groq_model).strip()
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else settings.gemini_api_key
        ).strip()
        self.gemini_model = (gemini_model or settings.gemini_llm_model).strip()
        self._groq_client: Groq | None = None
        self._gemini_client: genai.Client | None = None

    def resolve_provider(self) -> str | None:
        if self.provider == "groq":
            return "groq" if self.groq_api_key else None
        if self.provider == "gemini":
            return "gemini" if self.gemini_api_key else None
        if self.groq_api_key:
            return "groq"
        if self.gemini_api_key:
            return "gemini"
        return None

    def is_configured(self) -> bool:
        return self.resolve_provider() is not None

    def _generate_with_groq(self, user_prompt: str) -> str:
        if self._groq_client is None:
            self._groq_client = Groq(api_key=self.groq_api_key)
        response = self._groq_client.chat.completions.create(
            model=self.groq_model,
            temperature=0.1,
            max_tokens=700,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    def _generate_with_gemini(self, user_prompt: str) -> str:
        if self._gemini_client is None:
            self._gemini_client = genai.Client(api_key=self.gemini_api_key)
        response = self._gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                max_output_tokens=700,
            ),
        )
        return response.text or ""

    def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GeneratedAnswer:
        """Generate a grounded answer from retrieved chunks with inline citations."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise LLMServiceError("Question cannot be empty.")

        if not chunks:
            return GeneratedAnswer(
                answer=NO_ANSWER_MESSAGE,
                citations=[],
                has_answer=False,
                provider_used=None,
            )

        active_provider = self.resolve_provider()
        if active_provider is None:
            raise LLMServiceError(
                "No LLM provider is configured. Set GROQ_API_KEY or GEMINI_API_KEY in backend/.env."
            )

        context_block = _format_context(chunks)
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Answer with inline citations:"
        )

        try:
            if active_provider == "groq":
                raw_answer = self._generate_with_groq(user_prompt)
            else:
                raw_answer = self._generate_with_gemini(user_prompt)
        except Exception as exc:
            raise LLMServiceError(f"LLM generation failed ({active_provider}): {exc}") from exc

        answer_text, citations, has_answer = _normalize_citations(raw_answer, chunks)
        return GeneratedAnswer(
            answer=answer_text,
            citations=citations,
            has_answer=has_answer,
            provider_used=active_provider,
        )
