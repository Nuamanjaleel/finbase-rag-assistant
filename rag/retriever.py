"""Step 6 - Hybrid retrieval: vector search + BM25, merged with Reciprocal Rank Fusion (RRF),
plus a relevance gate so irrelevant context never reaches the LLM."""
from .bm25 import BM25
from .config import CANDIDATES, MAX_DISTANCE, RRF_K, TOP_K


class Retriever:
    def __init__(self, collection, chunks: list[dict]):
        self.col = collection
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        self.bm25 = BM25([c["text"] for c in chunks])

    def _vector(self, query: str, n: int) -> list[tuple[str, float]]:
        res = self.col.query(query_texts=[query], n_results=n)
        return list(zip(res["ids"][0], res["distances"][0]))

    def retrieve(self, query: str, k: int = TOP_K, mode: str = "hybrid") -> dict:
        """Return {"chunks": [...], "best_distance": float, "relevant": bool}.
        mode: "vector", "bm25" or "hybrid"."""
        vec = self._vector(query, CANDIDATES)
        best_distance = vec[0][1] if vec else 1.0
        distances = dict(vec)

        if mode == "vector":
            ranked = [cid for cid, _ in vec]
        else:
            kw = [(self.chunks[i]["id"], s) for i, s in self.bm25.top(query, CANDIDATES)]
            if mode == "bm25":
                ranked = [cid for cid, _ in kw]
            else:  # Reciprocal Rank Fusion: score = sum 1 / (RRF_K + rank)
                fused = {}
                for lst in (vec, kw):
                    for rank, (cid, _) in enumerate(lst, 1):
                        fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
                ranked = sorted(fused, key=lambda c: -fused[c])

        out = []
        for rank, cid in enumerate(ranked[:k], 1):
            c = self.by_id[cid]
            out.append({**c, "rank": rank, "distance": round(distances[cid], 4) if cid in distances else None})
        return {"chunks": out, "best_distance": round(best_distance, 4),
                "relevant": best_distance <= MAX_DISTANCE}
