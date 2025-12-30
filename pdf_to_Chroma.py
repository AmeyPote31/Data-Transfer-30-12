#!/usr/bin/env python3
"""
ingest_documents_to_chroma.py

Enterprise-grade ingestion pipeline for the eAssessment RAG chatbot.
Compatible with Chatbot2_rag_improved.py retrieval logic.

Supports:
- PDF / DOCX / TXT / HTML
- Semantic chunking with overlap
- Canonical Q/A boosting
- Safe upsert into ChromaDB
- Offline execution

Authoritative metadata schema:
module, feature, action, aliases, canonical_question, canonical_answer
"""

import os
import re
import json
import math
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

import chromadb
from sentence_transformers import SentenceTransformer

# -------- File readers --------
import pdfplumber
import fitz  # PyMuPDF
from docx import Document
from bs4 import BeautifulSoup

# -------- Text chunking --------
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(os.environ.get("BASE_DIR", "."))
DOCS_DIR = Path(os.environ.get("DOCS_DIR", BASE_DIR / "docs"))

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chatbot_chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "chatbot_qp_set")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "./models/multi-qa-MiniLM-L6-cos-v1")

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "50"))

UPSERT = os.environ.get("UPSERT", "true").lower() in ("1", "true", "yes")

# ============================================================
# Utilities
# ============================================================

_ws_re = re.compile(r"\s+")

def clean_text(text: str) -> str:
    return _ws_re.sub(" ", (text or "")).strip()

def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

# ============================================================
# Document readers
# ============================================================

def read_pdf(path: Path) -> str:
    text = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    text.append(t)
    except Exception:
        # fallback PyMuPDF
        doc = fitz.open(path)
        for page in doc:
            text.append(page.get_text())
    return "\n".join(text)

def read_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    return soup.get_text(separator=" ")

def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    if path.suffix.lower() in (".docx",):
        return read_docx(path)
    if path.suffix.lower() in (".html", ".htm"):
        return read_html(path)
    return read_text_file(path)

# ============================================================
# Chunking logic (semantic + overlap)
# ============================================================

def chunk_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)

# ============================================================
# Metadata builder (aligned with chatbot backend)
# ============================================================

def build_metadata(
    source: Path,
    module: str,
    feature: str,
    action: str,
    aliases: List[str],
    canonical_q: str = "",
    canonical_a: str = ""
) -> Dict[str, Any]:

    return {
        "module": module,
        "feature": feature,
        "action": action,
        "aliases": ", ".join(aliases),
        "aliases_raw": json.dumps(aliases, ensure_ascii=False),
        "canonical_question": canonical_q,
        "canonical_answer": canonical_a,
        "summary": canonical_q or "",
        "source": source.name,
        "last_indexed": now_iso(),
        "created_by": "doc_ingestion"
    }

# ============================================================
# Main ingestion
# ============================================================

def main():
    print("Starting smart ingestion pipeline...")
    print("Docs directory:", DOCS_DIR)
    print("Chroma path:", CHROMA_PATH)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    embedder = SentenceTransformer(EMBED_MODEL)

    all_docs = list(DOCS_DIR.rglob("*"))
    all_docs = [p for p in all_docs if p.suffix.lower() in (".pdf", ".docx", ".txt", ".html", ".htm")]

    print(f"Found {len(all_docs)} document(s).")

    ids, documents, metadatas, embeddings = [], [], [], []

    for doc_path in all_docs:
        print("Processing:", doc_path.name)

        raw_text = clean_text(load_document(doc_path))
        if not raw_text:
            continue

        chunks = chunk_text(raw_text)

        # Example metadata inference (customize per folder or filename)
        module = doc_path.parent.name
        feature = doc_path.stem
        action = "info"

        aliases = [feature.replace("_", " "), module]

        for i, chunk in enumerate(chunks):
            cid = f"{slugify(doc_path.stem)}_{i:04d}"

            meta = build_metadata(
                source=doc_path,
                module=module,
                feature=feature,
                action=action,
                aliases=aliases
            )

            embed_text = (
                f"module: {module} | feature: {feature} | action: {action} | "
                f"aliases: {'; '.join(aliases)} | content: {chunk}"
            )

            emb = embedder.encode(embed_text, convert_to_numpy=True).tolist()

            ids.append(cid)
            documents.append(chunk)
            metadatas.append(meta)
            embeddings.append(emb)

    if not ids:
        print("No content to ingest.")
        return

    print(f"Inserting {len(ids)} chunks into Chroma...")

    if UPSERT:
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
    else:
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

    print("✅ Ingestion completed successfully.")

if __name__ == "__main__":
    main()
