#!/usr/bin/env python3
"""
Chatbot2_rag_improved.py

Improved RAG chatbot for the eAssessment application (ChromaDB + SentenceTransformers + CrossEncoder + Ollama).

Key features:
 - canonical QA shortcut (fast exact/near-exact answers)
 - module-aware metadata filtering (boost precision)
 - combined scoring: dense similarity + alias/keyword bonus + reranker
 - robust Ollama invocation (handles clients that reject temperature / max_tokens kwargs)
 - returns provenance (sources) with answers
 - debug endpoint to inspect retrieval internals
"""

import os
import re
import json
import math
from typing import List, Tuple, Dict, Any
from collections import deque, defaultdict
import threading

from flask import Flask, request, jsonify
from flask_cors import CORS

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
import ollama
from datetime import datetime

# ---------------------------
# Config (env overrides allowed)
# ---------------------------
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chatbot_chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "chatbot_qp_set")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "./models/multi-qa-MiniLM-L6-cos-v1")
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "./models/ms-marco-MiniLM-L-6-v2")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3")

TOP_K = int(os.environ.get("TOP_K", "20"))
FETCH_FACTOR = int(os.environ.get("FETCH_FACTOR", "10"))
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "0.05"))
BATCH_RERANK = int(os.environ.get("BATCH_RERANK", "20"))

HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "2"))
MAX_HISTORY_MESSAGES = HISTORY_TURNS * 2

# ---------------------------
# Utilities
# ---------------------------
_ws_re = re.compile(r"\s+")
def normalize_ws(s: str) -> str:
    return _ws_re.sub(" ", (s or "")).strip()

def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

MEMORY: Dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_MESSAGES))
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

def expand_query_with_history(question: str, history: deque, max_user_utts: int = 3) -> str:
    recent_user_msgs = [m["content"] for m in list(history) if m.get("role") == "user"]
    tail = " ".join(recent_user_msgs[-max_user_utts:]) if recent_user_msgs else ""
    if tail and tail not in question:
        q = f"{tail} {question}"
    else:
        q = question
    return normalize_ws(q)

def _to_similarity_from_distance(dist: float) -> float:
    try:
        d = float(dist)
        if d <= 0.0:
            return 1.0
        return 1.0 / (1.0 + d)
    except Exception:
        return 0.0

def _keyword_alias_bonus(meta: Dict[str,Any], query_text: str) -> float:
    # small bonus for token overlap with module/feature/action/aliases
    keywords = set(re.findall(r"\w+", query_text.lower()))
    meta_text_parts = []
    for k in ("module","feature","action","aliases","aliases_raw","summary","canonical_question"):
        v = meta.get(k, "")
        if isinstance(v, list):
            meta_text_parts.extend([str(x).lower() for x in v])
        else:
            meta_text_parts.append(str(v).lower())
    meta_text = " ".join(meta_text_parts)
    # count intersection, but cap to avoid huge bonuses
    hits = sum(1 for k in keywords if k in meta_text)
    return min(hits * 0.04, 0.25)   # tuneable

def extract_module_candidates_from_query(query: str, sample_modules: List[str]) -> List[str]:
    """Find module-like words inside query that match known modules (case-insensitive substring)."""
    q = query.lower()
    found = []
    for m in sample_modules:
        if not m:
            continue
        if m.lower() in q or q in m.lower() or re.search(r"\b" + re.escape(m.lower()) + r"\b", q):
            found.append(m)
    return found

# ---------------------------
# Initialize ChromaDB + models
# ---------------------------
print("Initializing chroma client at", CHROMA_PATH)
client = chromadb.PersistentClient(path=CHROMA_PATH)
try:
    collection = client.get_collection(COLLECTION_NAME)
except Exception:
    print("Collection not found. Creating:", COLLECTION_NAME)
    collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space":"cosine"})

print("Loading embedder:", EMBED_MODEL)
embedder = SentenceTransformer(EMBED_MODEL)
print("Loading reranker:", RERANKER_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)

# Attempt to sample known module names from collection metadata (best-effort)
def _sample_modules(limit:int=500) -> List[str]:
    try:
        # Request a slice of metadata to extract module values (Chroma may limit results)
        res = collection.get(include=["metadatas"], ids=[])  # try to get all
        meta_list = []
        if res and "metadatas" in res:
            # res["metadatas"] may be list-of-lists depending on client version
            if isinstance(res["metadatas"], list) and len(res["metadatas"])>0 and isinstance(res["metadatas"][0], list):
                # flatten
                for inner in res["metadatas"]:
                    for m in inner:
                        meta_list.append(m)
            else:
                meta_list = res.get("metadatas", [])
        modules = []
        for m in meta_list:
            try:
                mod = m.get("module") if isinstance(m, dict) else None
                if mod and isinstance(mod, str) and mod.strip():
                    modules.append(mod.strip())
            except Exception:
                continue
        # dedupe & return
        uniq = list(dict.fromkeys(modules))
        return uniq[:limit]
    except Exception:
        # fallback common modules from your schema
        return ["Question_Bank","Blueprint","Question_Paper_Set","Question_Paper","Bulk_Upload"]

SAMPLED_MODULES = _sample_modules()

# ---------------------------
# Retrieval pipeline
# ---------------------------
def retrieve_chunks(query: str, top_k: int = TOP_K) -> Tuple[List[str], List[float], List[Dict[str,Any]]]:
    q_text = normalize_ws(query)
    q_emb = embedder.encode([q_text], convert_to_numpy=True).tolist()
    fetch_n = max(top_k * FETCH_FACTOR, top_k + 10)
    # try to detect module mention and apply metadata filter when found
    module_candidates = extract_module_candidates_from_query(q_text, SAMPLED_MODULES)
    query_kwargs = {"query_embeddings": q_emb, "n_results": fetch_n}
    # If module mention found, pick first candidate and add a where clause (improves precision)
    if module_candidates:
        # prefer exact match of metadata 'module' field
        chosen = module_candidates[0]
        # Chroma expects exact metadata match; try to match both original and lowercase
        query_kwargs["where"] = {"module": chosen}
        # if that yields poor results, fallback will occur below (no hard failure)
    try:
        results = collection.query(**query_kwargs)
    except Exception:
        # fallback: query without filters
        results = collection.query(query_embeddings=q_emb, n_results=fetch_n)

    if not results or not results.get("documents"):
        return [], [], []

    docs = results["documents"][0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0] if results.get("distances") else [0.0] * len(docs)

    candidates = []
    for doc, meta, dist in zip(docs, metadatas, distances):
        sim = _to_similarity_from_distance(dist)
        text = normalize_ws(doc)
        meta = meta or {}
        bonus = _keyword_alias_bonus(meta, q_text)
        base_score = (0.75 * sim) + (0.25 * bonus)
        candidates.append({"id": meta.get("id") or meta.get("qid") or meta.get("question_id") or "",
                           "text": text, "meta": meta, "similarity": sim, "score": base_score})

    # quick canonical-question exact/substring match: if found return it immediately
    canonical_matches = []
    q_low = q_text.lower()
    for c in candidates:
        mq = str(c["meta"].get("canonical_question","") or "").strip().lower()
        ca = str(c["meta"].get("canonical_answer","") or "").strip()
        if mq:
            # exact match (case-insensitive) OR user query contains canonical question OR vice-versa
            if mq == q_low or mq in q_low or q_low in mq:
                canonical_matches.append((c, ca))
    if canonical_matches:
        # pick best similarity among canonical matches
        best = sorted(canonical_matches, key=lambda x: x[0]["similarity"], reverse=True)[0]
        c_rec, canonical_answer = best
        # return the canonical answer as high-confidence single-source response
        tag = {"text": c_rec["text"], "meta": c_rec["meta"], "score": c_rec["score"], "similarity": c_rec["similarity"]}
        # Provide the canonical answer as a chunk and sources list
        chunk_text = f"{canonical_answer} (canonical answer from module={c_rec['meta'].get('module')}, feature={c_rec['meta'].get('feature')})"
        return [chunk_text], [c_rec["score"]], [tag]

    # Build alias tail to improve reranker context
    prelim_sorted = sorted(candidates, key=lambda x: x["score"], reverse=True)
    alias_terms = []
    for m in (c["meta"] for c in prelim_sorted[: max(8, top_k)]):
        aliases = m.get("aliases") or m.get("aliases_raw") or ""
        if isinstance(aliases, str):
            alias_terms.extend([a.strip() for a in re.split(r"[,\n;]+", aliases) if a.strip()])
        elif isinstance(aliases, list):
            alias_terms.extend([str(a).strip() for a in aliases if a])
    alias_tail = " ".join(alias_terms[:12]).strip()
    q_for_rerank = normalize_ws(f"{q_text} {alias_tail}") if alias_tail else q_text

    # prepare rerank pool
    rerank_pool = prelim_sorted[: max(BATCH_RERANK, top_k * 3)]
    if len(rerank_pool) > 1:
        try:
            # prepare pairs (query, candidate_text_with_meta)
            pair_texts = []
            for c in rerank_pool:
                meta = c.get("meta", {})
                # include a short summary / canonical question to help the reranker
                extra = []
                if meta.get("summary"):
                    extra.append(str(meta.get("summary")))
                if meta.get("canonical_question"):
                    extra.append(f"Q: {meta.get('canonical_question')}")
                # build candidate text for reranker
                candidate_for_rerank = " ".join(extra + [c["text"]])
                pair_texts.append((q_for_rerank, candidate_for_rerank))
            rr_scores = reranker.predict(pair_texts)  # higher = more relevant
            rr_min, rr_max = float(np.min(rr_scores)), float(np.max(rr_scores))
            if rr_max - rr_min > 1e-6:
                rr_norm = [(s - rr_min) / (rr_max - rr_min) for s in rr_scores]
            else:
                rr_norm = [0.5 for _ in rr_scores]
            # blend reranker into final score
            for i, c in enumerate(rerank_pool):
                c["score"] = (0.55 * c["score"]) + (0.45 * rr_norm[i])
        except Exception as e:
            print("Reranker failed:", e)

    ranked = sorted(rerank_pool, key=lambda x: x["score"], reverse=True)
    if not ranked or ranked[0]["score"] < MIN_CONFIDENCE:
        print(f"retrieve_chunks -> Top candidate below MIN_CONFIDENCE ({MIN_CONFIDENCE}). top_score={ranked[0]['score'] if ranked else 'n/a'}")
        return [], [], []

    # produce final chunks with provenance tag
    chunks, scores, full_candidates = [], [], []
    seen_texts = set()
    for r in ranked:
        if r["text"] in seen_texts:
            continue
        seen_texts.add(r["text"])
        m = r.get("meta") or {}
        tag = {"module": m.get("module"), "feature": m.get("feature"), "action": m.get("action"), "id": m.get("id") or ""}
        chunks.append(f"{r['text']} (Module: {m.get('module')}, Feature: {m.get('feature')})")
        scores.append(r["score"])
        full_candidates.append({"text": r["text"], "meta": m, "score": r["score"], "similarity": r["similarity"]})
        if len(chunks) >= top_k:
            break

    print(f"retrieve_chunks -> Found {len(chunks)} chunks. top_score={scores[0] if scores else None}")
    return chunks, scores, full_candidates

# ---------------------------
# Ollama generation (robust)
# ---------------------------
def _extract_ollama_content(resp) -> str:
    if resp is None:
        return ""
    try:
        if isinstance(resp, dict):
            # new style: {"message": {"role":"assistant","content":"..."}}
            msg = resp.get("message") or {}
            if isinstance(msg, dict):
                return msg.get("content", "") or ""
            if "choices" in resp and isinstance(resp["choices"], list) and resp["choices"]:
                cmsg = resp["choices"][0].get("message", {})
                return (cmsg or {}).get("content", "") or ""
        if hasattr(resp, "message") and getattr(resp, "message") is not None:
            try:
                return getattr(resp.message, "content", "") or ""
            except Exception:
                return (resp.message.get("content") if isinstance(resp.message, dict) else "") or ""
    except Exception:
        pass
    try:
        return str(resp)
    except Exception:
        return ""

def generate_answer(query: str, context_chunks: List[str], history_str: str, sources: List[Dict[str,Any]]) -> Tuple[str, List[Dict[str,Any]]]:
    system = (
        "You are a concise, professional assistant for the eAssessment application. "
        "Use the provided context chunks when they are relevant. "
        "If the question is general conversation or unrelated to the context, answer naturally. "
        "Explain in detail. "
        "Use short, clear sentences, bullet points if necessary."
    )

    # Build context
    context_lines = []
    for i, c in enumerate(context_chunks):
        context_lines.append(f"[{i+1}] {normalize_ws(c)}")

    prompt = (
        f"{system}\n\nContext:\n" + "\n".join(context_lines) +
        f"\n\nUser question: {normalize_ws(query)}\n\nConversation so far:\n{history_str}\n\nAnswer:"
    )

    # ---- FIX: Call Ollama with ONLY model + messages ----
    try:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        print("Ollama chat error:", e)
        return ("I ran into an issue while generating the answer. Please try again.", sources)

    content = _extract_ollama_content(resp).strip()
    if not content:
        return ("I'm sorry — I couldn't generate an appropriate answer from the context.", sources)

    # Build provenance
    provenance = []
    for s in sources[:5]:
        provenance.append({
            "id": s.get("meta", {}).get("id") or "",
            "module": s.get("meta", {}).get("module"),
            "feature": s.get("meta", {}).get("feature"),
            "score": s.get("score")
        })

    return content, provenance


# ---------------------------
# Flask API
# ---------------------------
app = Flask(__name__)
CORS(app)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error":"Question is required"}), 400

    session_id = get_session_id(request)
    with MEM_LOCK:
        history = MEMORY[session_id]

    expanded_query = expand_query_with_history(question, history, max_user_utts=3)

    # canonical/pre-check: if user asks a short explicit question, try to find canonical QA match in metadata quickly
    context_chunks, scores, full_candidates = retrieve_chunks(expanded_query, top_k=TOP_K)
    if not context_chunks:
        answer_text = ("I couldn’t find specific steps or definitions for that request. "
                       "Try rephrasing or include exact module/feature names (e.g., 'Question_Bank > create').")
        with MEM_LOCK:
            history.append({"role":"user", "content":question})
            history.append({"role":"assistant", "content":answer_text})
        return jsonify({"answer":answer_text, "session_id":session_id, "sources":[]})

    history_str = serialize_history(history)
    # call generator
    answer_text, provenance = generate_answer(question, context_chunks, history_str, full_candidates)

    # add to history (user + assistant)
    with MEM_LOCK:
        history.append({"role":"user","content":question})
        history.append({"role":"assistant","content":answer_text})

    return jsonify({"answer": answer_text, "sources": provenance, "session_id": session_id})

@app.route("/debug_retrieve", methods=["POST"])
def debug_retrieve():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400
    session_id = get_session_id(request)
    with MEM_LOCK:
        history = MEMORY[session_id]
    expanded_query = expand_query_with_history(question, history, max_user_utts=5)
    # request a larger pool for debugging
    chunks, scores, full_candidates = retrieve_chunks(expanded_query, top_k=max(TOP_K, 12))
    return jsonify({
        "query": expanded_query,
        "chunks": chunks,
        "scores": scores,
        "candidates": full_candidates,
        "sampled_modules": SAMPLED_MODULES[:20]
    })

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id") or get_session_id(request)
    with MEM_LOCK:
        if session_id in MEMORY:
            MEMORY[session_id].clear()
    return jsonify({"ok": True, "session_id": session_id})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "collection": COLLECTION_NAME,
        "embed_model": EMBED_MODEL,
        "reranker": RERANKER_MODEL,
        "ollama": OLLAMA_MODEL
    })

if __name__ == "__main__":
    print("Starting improved RAG chatbot on 127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT","5000")), debug=False)
