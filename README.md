# Local RAG & Fact-Verification Engine

A 100% local Retrieval-Augmented Generation (RAG) and Fact-Verification Engine built with **Ollama**, **ChromaDB**, **PyMuPDF (`fitz`)**, and **Streamlit**.

## Features

- **Multi-Format Ingestion (`ingest.py`)**: Scans `./data` for `.pdf`, `.md`, `.txt`, and `.py` files, splits content into overlapping chunks annotated with exact `[Filename, Page]` or `[Filename, Lines X-Y]` metadata, embeds with Ollama (`nomic-embed-text`), and persists vectors in `./chroma_db`.
- **Strict Fact-Verification (`verifier.py`)**: Retrieves top-k relevant chunks from ChromaDB, calls a local Ollama chat model (`llama3.2` by default), validates that every claim cites `[Filename, Page/Line]`, flags ungrounded sentences, and explicitly highlights cross-document contradictions.
- **Interactive Streamlit UI (`ui.py`)**:
  - Drag-and-drop file upload with automatic indexing
  - **Fact-Check & Cross-Reference** chat mode displaying exact source snippets alongside answers and contradiction alerts
  - Buttons to sync, clear, or rebuild the ChromaDB vector index
- **Out-of-the-Box Sample Data**: Includes `data/sample_specs.txt` so ingestion and verification work immediately.

---

## Setup Instructions

### 1. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Start Ollama & Pull Models

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

---

## Usage

### Run CLI Ingestion
```bash
python ingest.py --data-dir ./data --chroma-dir ./chroma_db
```

### Launch the Streamlit Web UI
```bash
streamlit run ui.py
```

### Run Automated Tests
```bash
pytest -v
```
