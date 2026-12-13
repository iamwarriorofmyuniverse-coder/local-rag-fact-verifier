"""Local RAG retriever and strict citation / contradiction fact-verification engine."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from ingest import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    EmbedFn,
    OllamaEmbedder,
    get_chroma_client,
    get_or_create_collection,
)

load_dotenv()

DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2").strip() or "llama3.2"
CITATION_PATTERN = re.compile(r"\[([^,\[\]]+),\s*((?:Page|Lines?)\s*\d+(?:-\d+)?)\]")

ChatFn = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


class OllamaChatError(RuntimeError):
    """Raised when the local Ollama chat LLM fails or returns invalid structured output."""


class RetrievedChunk(BaseModel):
    """Chunk returned from ChromaDB with formatted citation metadata."""

    chunk_id: str
    text: str
    filename: str
    source_path: str
    location: str
    citation: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContradictionFlag(BaseModel):
    """Structured contradiction detected between two document sources."""

    topic: str = Field(description="Topic or parameter where sources disagree.")
    source_a: str = Field(description="Exact citation [Filename, Page/Line] for first statement.")
    claim_a: str = Field(description="Value or claim stated in source_a.")
    source_b: str = Field(description="Exact citation [Filename, Page/Line] for conflicting statement.")
    claim_b: str = Field(description="Conflicting value or claim stated in source_b.")
    explanation: str = Field(description="Clear summary of the contradiction.")


class LLMFactPayload(BaseModel):
    """Structured response schema enforced on the local Ollama verifier."""

    answer: str = Field(
        description=(
            "Fact-checked response. Every factual sentence MUST end with or contain an exact "
            "citation formatted [Filename, Page/Line]."
        )
    )
    contradictions: list[ContradictionFlag] = Field(
        default_factory=list,
        description="Explicit list of every contradiction found between different documents or sources.",
    )
    insufficient_evidence: bool = Field(
        default=False,
        description="True if the retrieved chunks lack evidence to answer the query.",
    )


class VerificationResult(BaseModel):
    """Complete output returned to CLI, tests, and Streamlit UI."""

    query: str
    answer: str
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    citations_used: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    ungrounded_claims: list[str] = Field(default_factory=list)
    citation_compliant: bool = True
    insufficient_evidence: bool = False
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    model: str = DEFAULT_CHAT_MODEL


VERIFIER_SYSTEM_PROMPT = """You are a strict local Fact-Verification & Cross-Reference Engine.
You MUST ground every statement strictly in the provided retrieved document chunks.

MANDATORY RULES:
1. CITATION RULE: Every factual claim or bullet point in `answer` MUST include an exact inline citation formatted `[Filename, Page/Line]` (for example `[sample_specs.txt, Lines 12-20]` or `[manual.pdf, Page 3]`) matching one of the provided chunk headers.
2. CONTRADICTION RULE: Compare facts across different documents carefully (numbers, limits, dates, policies, hardware specs). Whenever two documents or chunks disagree, explicitly flag EVERY conflict in `contradictions` AND mention the conflict clearly in `answer` citing both sources.
3. NO EXTRAPOLATION: If the retrieved chunks do not contain the answer, set `insufficient_evidence` to true and explain what is missing without guessing.
4. Return strictly valid JSON matching the schema.
"""


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise OllamaChatError("Ollama returned an empty response.")

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise OllamaChatError(f"Could not find JSON object in Ollama response: {text[:240]}")

    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    loaded = json.loads(text[start : idx + 1])
                    if isinstance(loaded, dict):
                        return loaded
                except json.JSONDecodeError as exc:
                    raise OllamaChatError(f"Invalid JSON from Ollama: {exc}") from exc

    raise OllamaChatError(f"Malformed JSON from Ollama: {text[:240]}")


class OllamaChatClient:
    """Calls local Ollama /api/chat with structured JSON enforcement."""

    def __init__(
        self,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def __call__(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.generate_json(system_prompt, user_prompt, schema=schema)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Request structured JSON output from the local Ollama chat model."""
        client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        formats_to_try: list[Any] = [schema, "json"] if schema else ["json"]
        last_error: Exception | None = None

        with httpx.Client(**client_kwargs) as client:
            for fmt in formats_to_try:
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": fmt,
                    "stream": False,
                    "options": {"temperature": 0.0},
                }
                try:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    if resp.status_code == 400 and fmt != "json":
                        continue
                    if resp.status_code == 404:
                        raise OllamaChatError(
                            f"Ollama model '{self.model}' not found. Run `ollama pull {self.model}`."
                        )
                    resp.raise_for_status()
                    content = resp.json().get("message", {}).get("content", "")
                    return _extract_json_dict(content)
                except httpx.ConnectError as exc:
                    raise OllamaChatError(
                        f"Cannot connect to Ollama at {self.base_url}. "
                        f"Start Ollama (`ollama serve`) and pull `{self.model}`."
                    ) from exc
                except OllamaChatError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    last_error = exc

        raise OllamaChatError(f"Ollama chat generation failed: {last_error}")


def list_ollama_chat_models(base_url: str = DEFAULT_OLLAMA_URL) -> list[str]:
    """Return locally pulled Ollama chat model tags, excluding embedding-only models."""
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            models = [str(m.get("name")) for m in resp.json().get("models", []) if m.get("name")]
            return [m for m in models if "embed" not in m.lower()]
    except Exception:  # noqa: BLE001
        return []


def format_citation(filename: str, location: str) -> str:
    """Format canonical citation bracket `[Filename, Page/Line]`."""
    return f"[{filename}, {location}]"


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _normalize_citation(raw_citation: str) -> str:
    match = CITATION_PATTERN.search(raw_citation.strip())
    if not match:
        return raw_citation.strip()
    return format_citation(_clean_ws(match.group(1)), _clean_ws(match.group(2)))


def _split_claim_segments(answer: str) -> list[str]:
    """Split answer into verifiable sentence/bullet lines."""
    segments: list[str] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        # Remove leading markdown bullet prefix before sentence splitting.
        cleaned = re.sub(r"^[-*•]\s+", "", line)
        cleaned = re.sub(r"^\d+\.\s+", "", cleaned)
        # Split sentences carefully without breaking decimal numbers or abbreviations.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", cleaned)
        for part in parts:
            item = part.strip()
            if item:
                segments.append(item)
    return segments


def enforce_citation_rules(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    strict_annotate: bool = True,
) -> dict[str, Any]:
    """Verify every claim cites a real retrieved `[Filename, Page/Line]` tag."""
    allowed_citations = {chunk.citation for chunk in retrieved_chunks}
    found_matches = CITATION_PATTERN.findall(answer or "")

    citations_used: list[str] = []
    invalid_citations: list[str] = []
    for fname, loc in found_matches:
        normalized = format_citation(fname.strip(), re.sub(r"\s+", " ", loc.strip()))
        if normalized in allowed_citations:
            if normalized not in citations_used:
                citations_used.append(normalized)
        else:
            if normalized not in invalid_citations:
                invalid_citations.append(normalized)

    ungrounded_claims: list[str] = []
    annotated_lines: list[str] = []

    for raw_line in (answer or "").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            annotated_lines.append(raw_line)
            continue

        line_segments = _split_claim_segments(stripped)
        line_has_ungrounded = False
        for seg in line_segments:
            lowered = seg.lower()
            if any(
                phrase in lowered
                for phrase in (
                    "insufficient evidence",
                    "no contradictions",
                    "not enough information",
                    "cannot verify",
                )
            ):
                continue
            seg_cites = [
                format_citation(f.strip(), re.sub(r"\s+", " ", l.strip()))
                for f, l in CITATION_PATTERN.findall(seg)
            ]
            valid_in_seg = [c for c in seg_cites if c in allowed_citations]
            if not valid_in_seg:
                ungrounded_claims.append(seg)
                line_has_ungrounded = True

        if strict_annotate and line_has_ungrounded:
            annotated_lines.append(f"{raw_line} [UNVERIFIED: Missing Valid Source Citation]")
        else:
            annotated_lines.append(raw_line)

    compliant = (len(ungrounded_claims) == 0) and (len(invalid_citations) == 0)
    return {
        "answer": "\n".join(annotated_lines).strip(),
        "citations_used": citations_used,
        "invalid_citations": invalid_citations,
        "ungrounded_claims": ungrounded_claims,
        "citation_compliant": compliant,
    }


def _build_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Group retrieved chunks by document filename to make cross-document conflicts obvious."""
    grouped: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.filename, []).append(chunk)

    sections: list[str] = []
    for filename, doc_chunks in grouped.items():
        sections.append(f"=== DOCUMENT: {filename} ===")
        for chunk in doc_chunks:
            sections.append(
                f"SOURCE HEADER: {chunk.citation} (similarity={chunk.score:.3f})\n"
                f"{chunk.text}\n"
            )
    return "\n".join(sections)


class FactVerifier:
    """Retrieves top-k chunks from ChromaDB and verifies answers via local Ollama LLM."""

    def __init__(
        self,
        chroma_dir: str | Path = "./chroma_db",
        collection_name: str = DEFAULT_COLLECTION_NAME,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        chat_model: str = DEFAULT_CHAT_MODEL,
        embed_fn: EmbedFn | None = None,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.embed_fn = embed_fn or OllamaEmbedder(model=embed_model, base_url=ollama_url)
        self.chat_fn = chat_fn or OllamaChatClient(model=chat_model, base_url=ollama_url)

    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        """Embed query and retrieve top-k relevant chunks with exact source metadata."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")

        client = get_chroma_client(self.chroma_dir)
        collection = get_or_create_collection(client, collection_name=self.collection_name)
        count = collection.count()
        if count == 0:
            return []

        query_vec = self.embed_fn([clean_query])[0]
        n_results = max(1, min(top_k, count))
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for idx, doc_text in enumerate(docs):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            filename = str(meta.get("filename") or "unknown")
            location = str(meta.get("location") or "Unknown")
            source_path = str(meta.get("source_path") or filename)
            dist = float(distances[idx]) if idx < len(distances) else 1.0
            similarity = max(0.0, min(1.0, 1.0 - dist))
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(ids[idx]) if idx < len(ids) else f"chunk_{idx}",
                    text=str(doc_text),
                    filename=filename,
                    source_path=source_path,
                    location=location,
                    citation=format_citation(filename, location),
                    score=similarity,
                    metadata=dict(meta),
                )
            )
        return chunks

    def verify(
        self,
        query: str,
        top_k: int = 6,
        strict_annotate: bool = True,
    ) -> VerificationResult:
        """Retrieve relevant chunks, generate a cited answer, and flag contradictions."""
        chunks = self.retrieve(query=query, top_k=top_k)
        if not chunks:
            return VerificationResult(
                query=query,
                answer=(
                    "Insufficient evidence in indexed documents: the ChromaDB index is currently empty. "
                    "Add documents to ./data or upload files to index them first."
                ),
                insufficient_evidence=True,
                citation_compliant=True,
                retrieved_chunks=[],
                model=self.chat_model,
            )

        distinct_docs = sorted({chunk.filename for chunk in chunks})
        context_block = _build_context_block(chunks)
        allowed_list = "\n".join(f"- {chunk.citation}" for chunk in chunks)

        user_prompt = (
            f"USER QUESTION / CLAIM TO VERIFY:\n{query.strip()}\n\n"
            f"DISTINCT DOCUMENTS IN CONTEXT ({len(distinct_docs)}): {', '.join(distinct_docs)}\n\n"
            f"ALLOWED CITATIONS (USE EXACTLY AS WRITTEN):\n{allowed_list}\n\n"
            f"RETRIEVED DOCUMENT CHUNKS:\n{context_block}\n\n"
            "Instructions:\n"
            "1. Answer the user's question or verify the claim using ONLY the retrieved chunks.\n"
            "2. End EVERY factual sentence or bullet in `answer` with `[Filename, Page/Line]`.\n"
            "3. Carefully cross-check facts across different documents and report EVERY contradiction in `contradictions`.\n"
            "Return valid JSON now."
        )

        raw_payload = self.chat_fn(
            VERIFIER_SYSTEM_PROMPT,
            user_prompt,
            LLMFactPayload.model_json_schema(),
        )
        llm_output = LLMFactPayload.model_validate(raw_payload)

        enforced = enforce_citation_rules(
            answer=llm_output.answer,
            retrieved_chunks=chunks,
            strict_annotate=strict_annotate,
        )

        # Normalize contradiction source tags cleanly.
        validated_contradictions: list[ContradictionFlag] = []
        for conflict in llm_output.contradictions:
            validated_contradictions.append(
                ContradictionFlag(
                    topic=conflict.topic,
                    source_a=_normalize_citation(conflict.source_a),
                    claim_a=conflict.claim_a,
                    source_b=_normalize_citation(conflict.source_b),
                    claim_b=conflict.claim_b,
                    explanation=conflict.explanation,
                )
            )

        return VerificationResult(
            query=query.strip(),
            answer=enforced["answer"],
            contradictions=validated_contradictions,
            citations_used=enforced["citations_used"],
            invalid_citations=enforced["invalid_citations"],
            ungrounded_claims=enforced["ungrounded_claims"],
            citation_compliant=enforced["citation_compliant"],
            insufficient_evidence=llm_output.insufficient_evidence,
            retrieved_chunks=chunks,
            model=self.chat_model,
        )
