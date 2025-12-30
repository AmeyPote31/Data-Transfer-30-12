#!/usr/bin/env python3

import os
import json
import re
import math
from pathlib import Path
from typing import Any, Dict, List
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# Configuration (edit or set via env vars)
# -----------------------------
BASE_DIR = Path(os.environ.get("BASE_DIR", "."))  # base path for files and DB
MASTER_FILE = Path(os.environ.get("MASTER_FILE", BASE_DIR / "master.json"))
DB_PATH = Path(os.environ.get("DB_PATH", BASE_DIR / "chatbot_chroma_db"))
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "chatbot_qp_set")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "./models/multi-qa-MiniLM-L6-cos-v1")

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "512"))
RECREATE_COLLECTION = os.environ.get("RECREATE_COLLECTION", "True").lower() in ("1", "true", "yes")

# -----------------------------
# Helpers
# -----------------------------
_ws_re = re.compile(r"\s+")
def clean_text(text: str) -> str:
    return _ws_re.sub(" ", (text or "").strip())

def lower_if_str(x):
    return x.lower() if isinstance(x, str) else x

def normalize_record(record: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """
    Normalize a single master.json record and return a dict with:
      - id (generated if missing)
      - document text (cleaned)
      - metadata (coerced to primitives acceptable by Chroma)
      - embed_text (meta+text string used to create embeddings)
    """
    rec = dict(record)  # shallow copy
    # ID - generate if missing
    rid = rec.get("id") or f"auto_{idx:06d}"
    rid = str(rid)

    # Text
    raw_text = rec.get("text", "") or ""
    doc_text = clean_text(raw_text)

    # Metadata (keep original for auditing)
    raw_meta = rec.get("metadata", {}) or {}
    # normalize some field names and values
    # controlled vocabulary fixes
    normalized_meta = dict(raw_meta)  # shallow copy
    # normalize keys typically used
    for fld in ("type", "feature", "action"):
        if fld in normalized_meta:
            normalized_meta[fld] = lower_if_str(normalized_meta[fld])

    # aliases: ensure both versions exist
    aliases_val = normalized_meta.get("aliases", [])
    if isinstance(aliases_val, str):
        # try to split on comma/newline if user passed a big string
        parts = [a.strip() for a in re.split(r"[,;\n]+", aliases_val) if a.strip()]
        aliases_list = parts
    elif isinstance(aliases_val, list):
        aliases_list = [str(a).strip() for a in aliases_val if a is not None and str(a).strip()]
    else:
        aliases_list = []

    # put back normalized aliases (short list) and also store raw JSON string
    normalized_meta["aliases"] = ", ".join(aliases_list) if aliases_list else ""
    try:
        normalized_meta["aliases_raw"] = json.dumps(aliases_list, ensure_ascii=False)
    except Exception:
        normalized_meta["aliases_raw"] = "[]"

    # preserve original metadata for debugging/trace (as JSON string)
    try:
        normalized_meta["original_metadata"] = json.dumps(raw_meta, ensure_ascii=False)
    except Exception:
        normalized_meta["original_metadata"] = "{}"

    # ensure summary/canonical keys exist (if not, leave empty)
    for k in ("summary", "canonical_question", "canonical_answer", "created_by", "last_indexed"):
        v = normalized_meta.get(k)
        if v is None:
            # fill reasonable defaults for created_by/last_indexed
            if k == "created_by":
                normalized_meta[k] = normalized_meta.get("created_by", "doc_team")
            elif k == "last_indexed":
                normalized_meta[k] = normalized_meta.get("last_indexed", datetime.utcnow().isoformat() + "Z")
            else:
                normalized_meta[k] = normalized_meta.get(k, "")

    # Build embed text: include short metadata fields + aliases_raw + canonical question/answer + main text
    embed_parts = []
    for fld in ("module", "feature", "action"):
        val = normalized_meta.get(fld, "")
        if val:
            embed_parts.append(f"{fld}: {val}")
    if aliases_list:
        embed_parts.append(f"aliases: {'; '.join(aliases_list)}")
    # include canonical Q/A to boost definition matching
    if normalized_meta.get("canonical_question"):
        embed_parts.append(f"canonical_q: {normalized_meta.get('canonical_question')}")
    if normalized_meta.get("canonical_answer"):
        embed_parts.append(f"canonical_a: {normalized_meta.get('canonical_answer')}")
    embed_parts.append(f"content: {doc_text}")

    embed_text = " | ".join(embed_parts)

    # coerce metadata to Chroma-friendly primitives
    meta_for_chroma = coerce_metadata_primitives(normalized_meta)

    return {
        "id": rid,
        "document": doc_text,
        "metadata": meta_for_chroma,
        "embed_text": embed_text
    }

def coerce_metadata_primitives(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Coerce metadata values to primitives accepted by Chroma (str|int|float|bool|None).
    Lists -> comma-joined strings, dicts -> JSON strings.
    """
    coerced: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            coerced[k] = None
        elif isinstance(v, (str, int, float, bool)):
            coerced[k] = v
        elif isinstance(v, list):
            coerced[k] = ", ".join(map(lambda x: str(x) if x is not None else "", v))
        elif isinstance(v, dict):
            try:
                coerced[k] = json.dumps(v, ensure_ascii=False)
            except Exception:
                coerced[k] = str(v)
        else:
            coerced[k] = str(v)
    return coerced

# -----------------------------
# Main insertion routine
# -----------------------------
def main():
    print("Insert_data_into_chroma_improved.py starting...")
    print(f"MASTER_FILE: {MASTER_FILE}")
    print(f"DB_PATH: {DB_PATH}")
    print(f"COLLECTION_NAME: {COLLECTION_NAME}")
    print(f"EMBED_MODEL: {EMBED_MODEL}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"RECREATE_COLLECTION: {RECREATE_COLLECTION}")

    if not MASTER_FILE.exists():
        raise FileNotFoundError(f"Master file not found: {MASTER_FILE}")

    with MASTER_FILE.open("r", encoding="utf-8") as fh:
        raw_chunks = json.load(fh)
    if not isinstance(raw_chunks, list):
        raise ValueError("master.json must be a JSON array of records")

    n_total = len(raw_chunks)
    print(f"Loaded {n_total} records from master file.")

    # init chroma client and collection
    client = chromadb.PersistentClient(path=str(DB_PATH))

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        if RECREATE_COLLECTION:
            print(f"Deleting existing collection '{COLLECTION_NAME}' (RECREATE_COLLECTION=True)")
            client.delete_collection(name=COLLECTION_NAME)
        else:
            print(f"Will reuse existing collection '{COLLECTION_NAME}' (RECREATE_COLLECTION=False)")

    # create or get collection
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        collection = client.get_collection(COLLECTION_NAME)
    else:
        collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    print("Chroma collection ready.")

    # load embedder
    print("Loading embedder model:", EMBED_MODEL)
    embedder = SentenceTransformer(EMBED_MODEL)

    # Normalize records & prepare arrays
    normalized_records = []
    for i, rec in enumerate(raw_chunks, start=1):
        try:
            nr = normalize_record(rec, i)
            normalized_records.append(nr)
        except Exception as e:
            print(f"Warning: failed to normalize record index {i} id={rec.get('id')} error={e}")

    print(f"Prepared {len(normalized_records)} normalized records for embedding.")

    # Embedding in batches, then insert in same batches
    total = len(normalized_records)
    n_batches = math.ceil(total / BATCH_SIZE)
    print(f"Embedding + inserting in {n_batches} batch(es) (batch_size={BATCH_SIZE})...")

    for b in range(n_batches):
        start = b * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)
        batch = normalized_records[start:end]

        ids = [r["id"] for r in batch]
        documents = [r["document"] for r in batch]
        metadatas = [r["metadata"] for r in batch]
        embed_texts = [r["embed_text"] for r in batch]

        # create embeddings
        print(f"[batch {b+1}/{n_batches}] Encoding {len(batch)} records...")
        embeddings = embedder.encode(embed_texts, convert_to_numpy=True).tolist()

        # Add or upsert
        try:
            # if collection already has ids and user set RECREATE_COLLECTION=False we do an upsert
            if not RECREATE_COLLECTION:
                print(f"[batch {b+1}] upserting into collection (upsert fallback)")
                collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
            else:
                print(f"[batch {b+1}] adding into collection")
                collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        except Exception as e:
            # fallback attempt: try upsert if add failed (common when some ids already exist)
            print(f"[batch {b+1}] primary add failed with error: {e}. Attempting upsert...")
            try:
                collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
            except Exception as e2:
                print(f"[batch {b+1}] upsert also failed: {e2}. Aborting.")
                raise

        print(f"[batch {b+1}/{n_batches}] Inserted records {start+1}-{end}.")

    print(f"✅ Successfully inserted/updated {total} records into collection '{COLLECTION_NAME}'.")
    print("Done.")

if __name__ == "__main__":
    main()
