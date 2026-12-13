"""Local document ingestion pipeline using PyMuPDF, Ollama embeddings, and ChromaDB."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import chromadb
import httpx
import pymupdf as fitz  # PyMuPDF
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".py"}
DEFAULT_COLLECTION_NAME = "local_rag_documents"
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip() or "nomic-embed-text"

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


class OllamaEmbedError(RuntimeError):
    """Raised when Ollama embedding generation fails or Ollama is unreachable."""


class DocumentChunk(BaseModel):
    """Single text chunk annotated with exact source filename and page/line coordinates."""

    chunk_id: str
    text: str
    filename: str
    source_path: str
    file_type: str
    location: str
    page: int = 0
    line_start: int = 0
    line_end: int = 0
    chunk_index: int = 0
    file_hash: str

    def to_chroma_metadata(self) -> dict[str, str | int | float | bool]:
        """Convert chunk metadata into Chroma-compatible scalar types."""
        return {
            "filename": self.filename,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "location": self.location,
            "page": self.page,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "chunk_index": self.chunk_index,
            "file_hash": self.file_hash,
        }


class IngestSummary(BaseModel):
    """Summary returned after scanning and indexing a data directory."""

    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    chunks_stored: int = 0
    total_collection_chunks: int = 0
    indexed_files: list[str] = Field(default_factory=list)


class OllamaEmbedder:
    """Calls local Ollama embedding endpoints (defaulting to nomic-embed-text)."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = 60.0,
        batch_size: int = 16,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)
        self.transport = transport

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_texts(texts)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate dense embedding vectors for a sequence of texts."""
        items = [str(t) for t in texts]
        if not items:
            return []

        embeddings: list[list[float]] = []
        client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        with httpx.Client(**client_kwargs) as client:
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                embeddings.extend(self._embed_batch(client, batch))
        return embeddings

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        try:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
            )
            if resp.status_code == 404:
                # Check if older Ollama only supports /api/embeddings, or model is missing.
                legacy_vectors = self._embed_legacy_fallback(client, batch)
                if legacy_vectors is not None:
                    return legacy_vectors
                raise OllamaEmbedError(
                    f"Ollama model '{self.model}' was not found. Run `ollama pull {self.model}`."
                )
            resp.raise_for_status()
            data = resp.json()
            vectors = data.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(batch):
                raise OllamaEmbedError("Unexpected response format from Ollama /api/embed.")
            return [[float(v) for v in vec] for vec in vectors]
        except httpx.ConnectError as exc:
            raise OllamaEmbedError(
                f"Cannot connect to Ollama at {self.base_url}. "
                f"Start Ollama (`ollama serve`) and ensure `{self.model}` is pulled."
            ) from exc
        except OllamaEmbedError:
            raise
        except httpx.HTTPStatusError as exc:
            raise OllamaEmbedError(
                f"Ollama embedding HTTP {exc.response.status_code}: {exc.response.text[:250]}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise OllamaEmbedError(f"Ollama embedding failed: {exc}") from exc

    def _embed_legacy_fallback(
        self,
        client: httpx.Client,
        batch: list[str],
    ) -> list[list[float]] | None:
        vectors: list[list[float]] = []
        for text in batch:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            if not isinstance(vec, list):
                raise OllamaEmbedError("Unexpected response format from Ollama /api/embeddings.")
            vectors.append([float(v) for v in vec])
        return vectors


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _make_chunk_id(source_path: str, chunk_index: int, file_hash: str) -> str:
    raw = f"{source_path}:{file_hash[:12]}:{chunk_index}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _format_line_location(line_start: int, line_end: int) -> str:
    if line_start == line_end:
        return f"Line {line_start}"
    return f"Lines {line_start}-{line_end}"


def chunk_text_with_lines(
    text: str,
    filename: str,
    source_path: str,
    file_type: str,
    file_hash: str,
    max_chars: int = 850,
    overlap_lines: int = 3,
) -> list[DocumentChunk]:
    """Chunk line-oriented files (.txt, .md, .py) while tracking exact 1-based line ranges."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[DocumentChunk] = []
    idx = 0
    total_lines = len(lines)

    while idx < total_lines:
        # Skip leading blank lines for cleaner chunks while preserving exact 1-based indices.
        while idx < total_lines and not lines[idx].strip():
            idx += 1
        if idx >= total_lines:
            break

        start_idx = idx
        char_count = 0
        end_idx = idx

        while end_idx < total_lines:
            candidate_line = lines[end_idx]
            projected = char_count + len(candidate_line) + (1 if end_idx > start_idx else 0)
            if end_idx > start_idx and projected > max_chars:
                break
            char_count = projected
            end_idx += 1

        chunk_body = "\n".join(lines[start_idx:end_idx]).strip()
        if chunk_body:
            line_start = start_idx + 1
            line_end = end_idx
            chunk_idx = len(chunks)
            chunks.append(
                DocumentChunk(
                    chunk_id=_make_chunk_id(source_path, chunk_idx, file_hash),
                    text=chunk_body,
                    filename=filename,
                    source_path=source_path,
                    file_type=file_type,
                    location=_format_line_location(line_start, line_end),
                    page=0,
                    line_start=line_start,
                    line_end=line_end,
                    chunk_index=chunk_idx,
                    file_hash=file_hash,
                )
            )

        if end_idx >= total_lines:
            break

        # Advance with bounded overlap while guaranteeing strict forward progress.
        next_idx = max(start_idx + 1, end_idx - overlap_lines)
        idx = next_idx

    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    source_path: str,
    file_hash: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Extract and chunk text per page from a PDF file using PyMuPDF (fitz)."""
    chunks: list[DocumentChunk] = []
    filename = pdf_path.name

    with fitz.open(pdf_path) as doc:
        for page_offset in range(len(doc)):
            page_num = page_offset + 1
            page_text = (doc[page_offset].get_text("text") or "").strip()
            if not page_text:
                continue

            start = 0
            text_len = len(page_text)
            while start < text_len:
                end = min(text_len, start + max_chars)
                if end < text_len:
                    split_at = page_text.rfind("\n", start, end)
                    if split_at <= start + (max_chars // 3):
                        split_at = page_text.rfind(" ", start, end)
                    if split_at > start + (max_chars // 3):
                        end = split_at

                piece = page_text[start:end].strip()
                if piece:
                    chunk_idx = len(chunks)
                    chunks.append(
                        DocumentChunk(
                            chunk_id=_make_chunk_id(source_path, chunk_idx, file_hash),
                            text=piece,
                            filename=filename,
                            source_path=source_path,
                            file_type=".pdf",
                            location=f"Page {page_num}",
                            page=page_num,
                            line_start=0,
                            line_end=0,
                            chunk_index=chunk_idx,
                            file_hash=file_hash,
                        )
                    )

                if end >= text_len:
                    break
                start = max(start + 1, end - overlap_chars)

    return chunks


def load_and_chunk_file(file_path: Path, data_dir: Path) -> list[DocumentChunk]:
    """Read a supported file and split it into metadata-rich DocumentChunks."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return []

    rel_path = file_path.relative_to(data_dir).as_posix()
    file_hash = compute_file_hash(file_path)

    if ext == ".pdf":
        return extract_pdf_chunks(file_path, source_path=rel_path, file_hash=file_hash)

    text = file_path.read_text(encoding="utf-8", errors="replace")
    return chunk_text_with_lines(
        text=text,
        filename=file_path.name,
        source_path=rel_path,
        file_type=ext,
        file_hash=file_hash,
    )


def scan_data_directory(data_dir: Path) -> list[Path]:
    """Recursively collect supported files (.pdf, .md, .txt, .py) inside data_dir."""
    if not data_dir.exists():
        return []
    files = [
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.as_posix().lower())


def get_chroma_client(chroma_dir: str | Path) -> chromadb.ClientAPI:
    """Create a persistent ChromaDB client backed by chroma_dir."""
    resolved = Path(chroma_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(resolved))


def get_or_create_collection(
    client: chromadb.ClientAPI,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> chromadb.Collection:
    """Open or create the vector collection configured with cosine similarity."""
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def clear_index(
    chroma_dir: str | Path = "./chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Delete and recreate the ChromaDB collection cleanly."""
    client = get_chroma_client(chroma_dir)
    existing = {c.name for c in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(name=collection_name)
    get_or_create_collection(client, collection_name=collection_name)


def get_index_stats(
    chroma_dir: str | Path = "./chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, Any]:
    """Return total chunk count and indexed file metadata from ChromaDB."""
    client = get_chroma_client(chroma_dir)
    collection = get_or_create_collection(client, collection_name=collection_name)
    total = collection.count()
    if total == 0:
        return {"total_chunks": 0, "files": {}}

    payload = collection.get(include=["metadatas"])
    files: dict[str, dict[str, Any]] = {}
    for meta in payload.get("metadatas") or []:
        if not meta:
            continue
        src = str(meta.get("source_path") or meta.get("filename") or "unknown")
        entry = files.setdefault(
            src,
            {
                "filename": str(meta.get("filename") or src),
                "file_type": str(meta.get("file_type") or ""),
                "chunks": 0,
                "file_hash": str(meta.get("file_hash") or ""),
            },
        )
        entry["chunks"] += 1

    return {"total_chunks": total, "files": files}


def ingest_directory(
    data_dir: str | Path = "./data",
    chroma_dir: str | Path = "./chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embed_fn: EmbedFn | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    embed_model: str = DEFAULT_EMBED_MODEL,
    rebuild: bool = False,
) -> IngestSummary:
    """Scan data_dir, chunk documents with page/line metadata, embed, and store in ChromaDB."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    if rebuild:
        clear_index(chroma_dir=chroma_dir, collection_name=collection_name)

    client = get_chroma_client(chroma_dir)
    collection = get_or_create_collection(client, collection_name=collection_name)
    embedder = embed_fn or OllamaEmbedder(model=embed_model, base_url=ollama_url)

    # Track already-indexed hashes by source_path so unchanged files are skipped.
    existing_hashes: dict[str, str] = {}
    if collection.count() > 0:
        existing_meta = collection.get(include=["metadatas"]).get("metadatas") or []
        for meta in existing_meta:
            if meta and meta.get("source_path") and meta.get("file_hash"):
                existing_hashes[str(meta["source_path"])] = str(meta["file_hash"])

    discovered_files = scan_data_directory(data_path)
    discovered_rel_paths = {f.relative_to(data_path).as_posix() for f in discovered_files}

    # Remove stale vectors for files deleted from ./data.
    for old_source in set(existing_hashes.keys()) - discovered_rel_paths:
        collection.delete(where={"source_path": old_source})

    summary = IngestSummary(files_scanned=len(discovered_files))

    for file_path in discovered_files:
        rel_path = file_path.relative_to(data_path).as_posix()
        current_hash = compute_file_hash(file_path)

        if not rebuild and existing_hashes.get(rel_path) == current_hash:
            summary.files_skipped += 1
            continue

        # Delete stale chunks if file was modified before re-adding.
        if rel_path in existing_hashes:
            collection.delete(where={"source_path": rel_path})

        chunks = load_and_chunk_file(file_path, data_dir=data_path)
        if not chunks:
            summary.files_skipped += 1
            continue

        vectors = embedder([chunk.text for chunk in chunks])
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.to_chroma_metadata() for chunk in chunks],
        )

        summary.files_indexed += 1
        summary.chunks_stored += len(chunks)
        summary.indexed_files.append(rel_path)

    summary.total_collection_chunks = collection.count()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local documents into ChromaDB via Ollama embeddings.")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "./data"), help="Source directory to scan.")
    parser.add_argument("--chroma-dir", default=os.getenv("CHROMA_DB_DIR", "./chroma_db"), help="ChromaDB path.")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--rebuild", action="store_true", help="Clear and rebuild index from scratch.")
    parser.add_argument("--clear", action="store_true", help="Clear the ChromaDB index and exit.")
    args = parser.parse_args()

    if args.clear:
        clear_index(chroma_dir=args.chroma_dir)
        print(f"Cleared ChromaDB index at {args.chroma_dir}.")
        return

    result = ingest_directory(
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
        ollama_url=args.ollama_url,
        embed_model=args.embed_model,
        rebuild=args.rebuild,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
