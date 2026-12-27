"""Steps 4-5 - Embeddings (sentence-transformers) stored in a persistent ChromaDB collection.

Indexing is idempotent: a fingerprint of (PDF bytes + chunking settings + embedding model) is
stored on the collection. If nothing changed, the existing index is reused; if a PDF or a setting
changed, the collection is rebuilt. Embeddings are never recomputed per question.
"""
import hashlib
import json

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, DATA_DIR, EMBEDDING_MODEL, VECTOR_DIR

_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return _embedder


def corpus_fingerprint() -> str:
    h = hashlib.sha256()
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        h.update(pdf.name.encode()); h.update(pdf.read_bytes())
    h.update(f"{CHUNK_SIZE}|{CHUNK_OVERLAP}|{EMBEDDING_MODEL}|v3".encode())
    return h.hexdigest()[:16]


def _client():
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(VECTOR_DIR))


def get_collection():
    return _client().get_or_create_collection(
        COLLECTION, embedding_function=embedder(), metadata={"hnsw:space": "cosine"})


def ensure_index(build_chunks) -> tuple:
    """Return (collection, chunks, rebuilt). `build_chunks` is called only if a rebuild is needed."""
    client = _client()
    fp = corpus_fingerprint()
    col = client.get_or_create_collection(COLLECTION, embedding_function=embedder(),
                                          metadata={"hnsw:space": "cosine"})
    if col.count() and (col.metadata or {}).get("fingerprint") == fp:
        data = col.get(include=["documents", "metadatas"])
        chunks = [{"id": i, "text": d, "metadata": m} for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]
        return col, sorted(chunks, key=lambda c: (c["metadata"]["source"], c["metadata"]["chunk_index"])), False

    client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, embedding_function=embedder(),
                                   metadata={"hnsw:space": "cosine", "fingerprint": fp})
    chunks = build_chunks()
    for start in range(0, len(chunks), 128):                # batch inserts
        batch = chunks[start:start + 128]
        col.add(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch])
    return col, chunks, True


def describe(col) -> str:
    return json.dumps({"collection": COLLECTION, "count": col.count(), "embedding_model": EMBEDDING_MODEL})
