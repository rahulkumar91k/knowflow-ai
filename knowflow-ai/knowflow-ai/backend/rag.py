"""The RAG core: local embeddings, ChromaDB storage, and vector / hybrid retrieval."""
import re

import numpy as np

from . import config

_model = None
_collection = None


# ---------- embeddings ----------
def embed(texts):
    """Embed texts with Sentence Transformers. Vectors are L2-normalised, so dot product = cosine."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


# ---------- vector store ----------
def collection():
    global _collection
    if _collection is None:
        import chromadb

        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _collection = client.get_or_create_collection("knowflow", metadata={"hnsw:space": "cosine"})
    return _collection


def count() -> int:
    return collection().count()


def add_chunks(doc_id: str, filename: str, chunks, uploaded_at: str = "") -> None:
    if not chunks:
        return
    collection().add(
        ids=[f"{doc_id}:{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embed([c["text"] for c in chunks]),
        metadatas=[
            {"document_id": doc_id, "filename": filename, "page": c["page"],
             "chunk_index": i, "uploaded_at": uploaded_at}
            for i, c in enumerate(chunks)
        ],
    )


def delete_document(doc_id: str) -> None:
    collection().delete(where={"document_id": doc_id})


def _where(doc_ids):
    return {"document_id": {"$in": list(doc_ids)}} if doc_ids else None


def _chunk(cid, text, meta, score):
    return {"id": cid, "text": text, "filename": meta["filename"], "document_id": meta["document_id"],
            "page": meta.get("page") or None, "score": score}


# ---------- search ----------
def vector_search(qvec, k, doc_ids=None):
    col = collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(query_embeddings=[qvec], n_results=min(k, total), where=_where(doc_ids),
                    include=["documents", "metadatas", "distances"])
    return [_chunk(i, t, m, 1 - d) for i, t, m, d in
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def keyword_search(query, k, doc_ids=None):
    """BM25 keyword search over the (filtered) chunks. Rebuilt per query, fine for small corpora."""
    from rank_bm25 import BM25Okapi

    data = collection().get(where=_where(doc_ids), include=["documents", "metadatas"])
    if not data["ids"]:
        return []
    scores = BM25Okapi([_tokens(t) for t in data["documents"]]).get_scores(_tokens(query))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [_chunk(data["ids"][i], data["documents"][i], data["metadatas"][i], None)
            for i in order if scores[i] > 0]


def _rrf(*ranked_lists, k=60):
    """Reciprocal Rank Fusion: merge several rankings without having to compare their scores."""
    scores, items = {}, {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (k + rank + 1)
            items.setdefault(chunk["id"], chunk)
    return [items[i] for i in sorted(scores, key=scores.get, reverse=True)]


def _fill_missing_scores(chunks, qvec):
    """Chunks found only by BM25 have no cosine score yet; compute it so every hit can be gated."""
    missing = [c["id"] for c in chunks if c["score"] is None]
    if not missing:
        return
    got = collection().get(ids=missing, include=["embeddings"])
    sims = {cid: float(np.dot(qvec, emb)) for cid, emb in zip(got["ids"], got["embeddings"])}
    for c in chunks:
        if c["score"] is None:
            c["score"] = sims.get(c["id"], 0.0)


def retrieve(query, doc_ids=None, mode="hybrid", top_k=None, min_score=None):
    """Return up to top_k chunks whose cosine similarity is at least min_score."""
    top_k = top_k or config.TOP_K
    min_score = config.MIN_SCORE if min_score is None else min_score
    qvec = embed([query])[0]
    pool = max(top_k * 4, 20)
    ranked = vector_search(qvec, pool, doc_ids)
    if mode == "hybrid":
        ranked = _rrf(ranked, keyword_search(query, pool, doc_ids))
    ranked = ranked[:top_k]
    _fill_missing_scores(ranked, qvec)
    return [c for c in ranked if c["score"] >= min_score]
