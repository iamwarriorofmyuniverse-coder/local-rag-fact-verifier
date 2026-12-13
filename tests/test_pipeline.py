"""End-to-end verification tests for ingestion, ChromaDB storage, retrieval, and fact-checking."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Sequence

import chromadb
import httpx
import pymupdf as fitz
import pytest

from ingest import (
    DEFAULT_COLLECTION_NAME,
    OllamaEmbedder,
    clear_index,
    get_index_stats,
    ingest_directory,
)
from verifier import (
    FactVerifier,
    OllamaChatClient,
    enforce_citation_rules,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SPECS = PROJECT_ROOT / "data" / "sample_specs.txt"


def deterministic_embed_fn(texts: Sequence[str], dims: int = 64) -> list[list[float]]:
    """Deterministic keyword-hashed normalized vectors so ChromaDB cosine search ranks semantically."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dims
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            vec[0] = 1.0
        for token in tokens:
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dims
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def test_ingest_sample_specs_and_chromadb_persistence(tmp_path: Path) -> None:
    """Ingesting data/sample_specs.txt stores chunks with exact line metadata in persistent ChromaDB."""
    assert SAMPLE_SPECS.exists(), "data/sample_specs.txt must exist out of the box."

    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma_db"
    data_dir.mkdir()
    shutil.copy2(SAMPLE_SPECS, data_dir / "sample_specs.txt")

    summary = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
    )
    assert summary.files_scanned == 1
    assert summary.files_indexed == 1
    assert summary.files_skipped == 0
    assert summary.chunks_stored >= 2
    assert summary.total_collection_chunks == summary.chunks_stored

    # Re-running without edits skips already-indexed files.
    second_run = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
    )
    assert second_run.files_indexed == 0
    assert second_run.files_skipped == 1

    # Verify fresh PersistentClient reads stored chunks and line metadata from disk.
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(DEFAULT_COLLECTION_NAME)
    assert collection.count() == summary.chunks_stored

    stored = collection.get(include=["metadatas", "documents"])
    for meta in stored["metadatas"]:
        assert meta["filename"] == "sample_specs.txt"
        assert str(meta["location"]).startswith("Line")
        assert int(meta["line_start"]) >= 1
        assert int(meta["line_end"]) >= int(meta["line_start"])


def test_multiformat_pdf_md_py_chunking_and_clear_rebuild(tmp_path: Path) -> None:
    """Ingests .pdf (via PyMuPDF), .md, .txt, and .py files, then clears and rebuilds index."""
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma_db"
    data_dir.mkdir()

    # Create a 2-page PDF with PyMuPDF.
    pdf_path = data_dir / "architecture.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "AetherNode X1 PDF Manual Page One: nominal input voltage is 24V DC.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "AetherNode X1 PDF Manual Page Two: peak inference power is 32W.")
    doc.save(pdf_path)
    doc.close()

    (data_dir / "notes.md").write_text(
        "# Deployment Notes\nAir-gapped mode disables all cloud telemetry.\n",
        encoding="utf-8",
    )
    (data_dir / "helper.py").write_text(
        '"""Rate limit constants."""\nMAX_REQUESTS_PER_MINUTE = 120\n',
        encoding="utf-8",
    )
    shutil.copy2(SAMPLE_SPECS, data_dir / "sample_specs.txt")

    summary = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
    )
    assert summary.files_scanned == 4
    assert summary.files_indexed == 4

    stats = get_index_stats(chroma_dir=chroma_dir)
    assert stats["total_chunks"] == summary.total_collection_chunks
    assert set(stats["files"].keys()) == {"architecture.pdf", "helper.py", "notes.md", "sample_specs.txt"}

    # Verify PDF chunks carry Page 1 / Page 2 metadata.
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(DEFAULT_COLLECTION_NAME)
    pdf_rows = collection.get(where={"filename": "architecture.pdf"}, include=["metadatas"])
    pdf_locations = {m["location"] for m in pdf_rows["metadatas"]}
    assert {"Page 1", "Page 2"}.issubset(pdf_locations)

    # Clear and verify empty, then rebuild cleanly.
    clear_index(chroma_dir=chroma_dir)
    assert get_index_stats(chroma_dir=chroma_dir)["total_chunks"] == 0

    rebuilt = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
        rebuild=True,
    )
    assert rebuilt.files_indexed == 4
    assert rebuilt.total_collection_chunks == summary.total_collection_chunks


def test_retrieval_logic_and_contradiction_verification(tmp_path: Path) -> None:
    """Tests ChromaDB top-k retrieval, citation enforcement, and cross-document contradiction flagging."""
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma_db"
    data_dir.mkdir()
    shutil.copy2(SAMPLE_SPECS, data_dir / "sample_specs.txt")

    # Add a second document that intentionally contradicts battery holdover and API rate limit.
    (data_dir / "field_override.md").write_text(
        "# Field Deployment Override (Rev 2.5)\n"
        "- Internal Holdover Battery runtime is capped at 20 minutes under field load.\n"
        "- Local REST/gRPC API Rate Limit is reduced to 60 requests per minute.\n",
        encoding="utf-8",
    )

    ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
    )

    def mock_chat(system_prompt: str, user_prompt: str, schema: dict | None) -> dict:
        assert "sample_specs.txt" in user_prompt
        assert "field_override.md" in user_prompt
        # Extract exact citations from the prompt so citations match indexed chunks.
        spec_cite = re.search(r"\[(sample_specs\.txt,\s*Lines\s*\d+-\d+)\]", user_prompt)
        override_cite = re.search(r"\[(field_override\.md,\s*Lines\s*\d+-\d+)\]", user_prompt)
        assert spec_cite and override_cite
        c_spec = f"[{spec_cite.group(1)}]"
        c_over = f"[{override_cite.group(1)}]"
        return {
            "answer": (
                f"The baseline specification lists 45 minutes of battery holdover runtime {c_spec}. "
                f"However, the field override caps battery holdover at 20 minutes {c_over}."
            ),
            "contradictions": [
                {
                    "topic": "Internal Holdover Battery Runtime",
                    "source_a": c_spec,
                    "claim_a": "45 minutes of graceful shutdown runtime at 12 W standby load.",
                    "source_b": c_over,
                    "claim_b": "Capped at 20 minutes under field load.",
                    "explanation": "sample_specs.txt specifies 45 minutes whereas field_override.md caps it at 20 minutes.",
                }
            ],
            "insufficient_evidence": False,
        }

    verifier = FactVerifier(
        chroma_dir=chroma_dir,
        embed_fn=deterministic_embed_fn,
        chat_fn=mock_chat,
    )

    retrieved = verifier.retrieve("What is the holdover battery runtime and API rate limit?", top_k=5)
    assert len(retrieved) >= 2
    filenames = {c.filename for c in retrieved}
    assert "sample_specs.txt" in filenames
    assert "field_override.md" in filenames

    result = verifier.verify("Check holdover battery runtime across all documents.", top_k=6)
    assert result.citation_compliant is True
    assert len(result.citations_used) == 2
    assert result.invalid_citations == []
    assert result.ungrounded_claims == []
    assert len(result.contradictions) == 1
    assert result.contradictions[0].topic == "Internal Holdover Battery Runtime"


def test_enforce_citation_rules_flags_ungrounded_and_fake_citations() -> None:
    """Programmatic citation guardrail flags missing citations and hallucinated sources."""
    from verifier import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            text="Peak power draw is 32 W.",
            filename="sample_specs.txt",
            source_path="sample_specs.txt",
            location="Lines 10-18",
            citation="[sample_specs.txt, Lines 10-18]",
            score=0.92,
        )
    ]

    bad_answer = (
        "Peak power draw is 32 W [sample_specs.txt, Lines 10-18].\n"
        "The enclosure is waterproof to IP68 depth.\n"
        "Clock speed reaches 5.0 GHz [invented_file.pdf, Page 9]."
    )
    checked = enforce_citation_rules(bad_answer, chunks, strict_annotate=True)
    assert checked["citation_compliant"] is False
    assert "[sample_specs.txt, Lines 10-18]" in checked["citations_used"]
    assert "[invented_file.pdf, Page 9]" in checked["invalid_citations"]
    assert len(checked["ungrounded_claims"]) == 2
    assert "[UNVERIFIED: Missing Valid Source Citation]" in checked["answer"]


def test_ollama_embedder_and_chat_client_http_handling() -> None:
    """Verify Ollama HTTP payload formatting and /api/embeddings fallback via MockTransport."""

    def embed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path == "/api/embeddings":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "nomic-embed-text"
            return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        return httpx.Response(500)

    embedder = OllamaEmbedder(transport=httpx.MockTransport(embed_handler))
    vectors = embedder.embed_texts(["hello world"])
    assert vectors == [[0.1, 0.2, 0.3]]

    def chat_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "llama3.2"
        if isinstance(body["format"], dict):
            return httpx.Response(400, json={"error": "schema unsupported"})
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "answer": "Verified [sample_specs.txt, Lines 1-5].",
                            "contradictions": [],
                            "insufficient_evidence": False,
                        }
                    )
                }
            },
        )

    chat_client = OllamaChatClient(transport=httpx.MockTransport(chat_handler))
    parsed = chat_client.generate_json("sys", "usr", schema={"type": "object"})
    assert parsed["answer"] == "Verified [sample_specs.txt, Lines 1-5]."


def test_ui_module_imports_and_renders_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm ui.py imports and executes cleanly via Streamlit AppTest."""
    import ast
    import importlib

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHROMA_DB_DIR", str(tmp_path / "chroma_db"))

    ui_path = PROJECT_ROOT / "ui.py"
    ast.parse(ui_path.read_text(encoding="utf-8"))
    mod = importlib.import_module("ui")
    assert hasattr(mod, "main")

    at = AppTest.from_file(str(ui_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Local RAG & Fact-Verification Engine" in t.value for t in at.title)
