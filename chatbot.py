#!/usr/bin/env python3
"""Chatbot using local SentenceTransformer + ChromaDB + Ollama HTTP (no llama_cpp)."""

import os
import re
import threading
import logging
from collections import deque, defaultdict
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# models / infra
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

# ---------------------------
# Config
# ---------------------------
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chatbot_chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "chatbot_qp_set")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "./models/multi-qa-MiniLM-L6-cos-v1")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3")  # change as needed

TOP_K = int(os.environ.get("TOP_K", "10"))
SCORE_CUTOFF = float(os.environ.get("SCORE_CUTOFF", "0.10"))
MAX_CANDIDATES = TOP_K * 4
HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "1"))
MAX_HISTORY_MESSAGES = HISTORY_TURNS * 2

LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "512"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.0"))

# Logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("chatbot_offline")

# ---------------------------
# Initialize ChromaDB and embedder
# ---------------------------
try:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(name=COLLECTION_NAME)
    log.info("ChromaDB collection ready: %s", COLLECTION_NAME)
except Exception as e:
    log.exception("Failed to initialize ChromaDB: %s", e)
    raise

try:
    embedder = SentenceTransformer(EMBED_MODEL)
    log.info("Loaded embedder model from: %s", EMBED_MODEL)
except Exception as e:
    log.exception("Failed to load embedder model from %s: %s", EMBED_MODEL, e)
    raise

# Test Ollama connectivity flag (we still try per-call)
def ollama_available() -> bool:
    try:
        # quick ping using the Python client (it will call local http)
        # not all versions have ping; use a small call
        _ = ollama.get_models()  # returns list/dict
        return True
    except Exception:
        return False

# ---------------------------
# Utilities & memory
# ---------------------------
_ws_re = re.compile(r"\s+")


def normalize_ws(s: str) -> str:
    return _ws_re.sub(" ", (s or "").strip())


def is_greeting(q: str) -> bool:
    ql = (q or "").strip().lower()
    return any(ql == g or ql.startswith(g + " ") for g in {"hello", "hi", "hey", "good morning", "good evening"})


MEMORY: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_MESSAGES))
MEM_LOCK = threading.Lock()


def get_session_id(req) -> str:
    data = req.get_json(silent=True) or {}
    sid = (data.get("session_id")
           or req.headers.get("X-Session-Id")
           or req.cookies.get("session_id")
           or req.remote_addr
           or "default")
    return str(sid)


def serialize_history(history: deque) -> str:
    lines = []
    for m in history:
        role = m.get("role", "user")
        content = normalize_ws(m.get("content", ""))
        if not content:
            continue
        prefix = "User" if role == "user" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def get_relevant_assistant_tail(history: deque) -> str:
    for m in reversed(history):
        if m.get("role") == "assistant":
            txt = normalize_ws(m.get("content", ""))
            if len(txt.split()) <= 40:
                return txt
    return ""

# ---------------------------
# Boost map (unchanged)
# ---------------------------
BOOST_MAP = {
    "add": ("action", 0.20),
    "create": ("action", 0.20),
    "submit": ("action", 0.18),
    "publish": ("action", 0.30),
    "publish qp": ("feature", 0.40),
    "blueprint": ("module", 0.25),
    "preview": ("feature", 0.18),
    "edit": ("action", 0.15),
    "bulk": ("feature", 0.18),
    "upload": ("action", 0.18),
    "deactivate": ("action", 0.20),
    "copy": ("action", 0.16),
    "view": ("action", 0.12),
    "question bank": ("module", 0.30),
    "qp set": ("module", 0.30),
}

# ---------------------------
# Retrieval & rerank
# ---------------------------
def retrieve_chunks(query: str, top_k: int = TOP_K):
    query_norm = normalize_ws(query).lower()
    q_emb = embedder.encode([query_norm], convert_to_numpy=True)

    try:
        results = collection.query(
            query_embeddings=q_emb.tolist(),
            n_results=min(MAX_CANDIDATES, 200)
        )
    except Exception as e:
        log.exception("ChromaDB query failed: %s", e)
        return [], []

    candidates = []
    if results and results.get("documents"):
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metadatas, dists):
            try:
                sim = 1.0 / (1.0 + float(dist))
            except Exception:
                sim = 0.0
            text = normalize_ws(doc)
            candidates.append({
                "text": text,
                "meta": meta or {},
                "base_score": sim,
                "score": sim,
                "extra": 0.0,
            })

    q_words = set(re.findall(r"\w+", query_norm))
    q_phrase = query_norm
    for c in candidates:
        meta_text = " ".join([str(c["meta"].get(k, "")) for k in ("module", "feature", "action", "aliases")]).lower()
        match_bonus = sum(0.02 for w in q_words if w in meta_text)
        for kw, (meta_field, boost_val) in BOOST_MAP.items():
            if kw in q_phrase or any(kw == w for w in q_words):
                val = str(c["meta"].get(meta_field, "")).lower()
                if kw in val or kw.split()[0] in val:
                    match_bonus += boost_val
        aliases = str(c["meta"].get("aliases", "")).lower()
        if aliases and query_norm in aliases:
            match_bonus += 0.30

        c["extra"] = match_bonus
        c["score"] = max(0.0, c["base_score"] + match_bonus)

    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]
    chunks = [r["text"] for r in ranked]
    scores = [r["score"] for r in ranked]
    return chunks, scores

# ---------------------------
# Generation: call Ollama HTTP, fallback to KB
# ---------------------------
def generate_answer(query: str, context_chunks: list[str], history_str: str) -> str:
    system = (
        "You are a polite, professional assistant for the eAssessment application. "
        "Answer using the provided context. Explain in detail. Use short sentences and bullet points if necessary."
    )

    if not context_chunks:
        return "I couldn't find authoritative steps in the knowledge base for that exact question."

    # Build user prompt with context
    context_str = "\n".join([f"- {normalize_ws(c)}" for c in context_chunks])
    user = (
        f"Conversation so far:\n{history_str}\n\n"
        f"Knowledge base context:\n{context_str}\n\n"
        f"User question: {query}\n\n"
        "Answer clearly and concisely. If the context contains an exact answer, prefer it."
    )

    # Try Ollama (HTTP via ollama client). If it fails, return synthesized KB snippets.
    try:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            # timeout may be supported depending on client version
        )
        # Robust extraction of content across versions
        content = None
        if isinstance(resp, dict):
            content = resp.get("message", {}).get("content") or resp.get("content") or resp.get("result")
        if not content:
            # try attribute access (older/newer client variants)
            try:
                content = resp["message"]["content"]
            except Exception:
                content = str(resp)
        if not content:
            raise Exception("Empty response from Ollama")
        return normalize_ws(content.strip())
    except Exception as e:
        log.info("Falling back to synthesized context snippet (LLM missing or failed). %s", str(e))
        synthesized = "\n".join([normalize_ws(c) for c in context_chunks[:3]])
        return f"I couldn't run the local LLM. Relevant KB excerpts:\n{synthesized}"

# ---------------------------
# Flask API
# ---------------------------
app = Flask(__name__)
CORS(app)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    question = normalize_ws(data.get("question", ""))
    if not question:
        return jsonify({"error": "Question is required"}), 400

    session_id = get_session_id(request)
    with MEM_LOCK:
        history = MEMORY[session_id]

    if is_greeting(question):
        answer = "Hello! How can I help you in the eAssessment app?"
        with MEM_LOCK:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
        return jsonify({"answer": answer, "session_id": session_id})

    assistant_tail = get_relevant_assistant_tail(history)
    expanded_query = f"{assistant_tail} {question}".strip() if assistant_tail else question

    context_chunks, scores = retrieve_chunks(expanded_query, top_k=TOP_K)
    mean_score = float(np.mean(scores)) if scores else 0.0
    log.info("Retrieved %d chunks, mean_score=%.4f", len(scores), mean_score)

    answer = None
    if context_chunks and mean_score < SCORE_CUTOFF:
        try:
            results = collection.query(query_embeddings=embedder.encode([expanded_query], convert_to_numpy=True).tolist(), n_results=10)
            metadatas = results.get("metadatas", [[]])[0]
            for m in metadatas:
                if isinstance(m, dict) and m.get("canonical_answer"):
                    candidate = m.get("canonical_answer")
                    answer = f"I found a short, authoritative answer in the docs: {candidate}"
                    break
        except Exception:
            answer = None

    if not context_chunks:
        answer = answer or "I couldn't find steps in the knowledge base."
    elif answer is None:
        history_str = serialize_history(history)
        answer = generate_answer(question, context_chunks, history_str)

    with MEM_LOCK:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

    return jsonify({"answer": answer, "session_id": session_id})


@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id") or get_session_id(request)
    with MEM_LOCK:
        if session_id in MEMORY:
            MEMORY[session_id].clear()
    return jsonify({"ok": True, "session_id": session_id})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "ollama_available": ollama_available()
    })


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    app.run(host=host, port=port, debug=False)
