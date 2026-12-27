"""End-to-end RAG pipeline used by the Streamlit UI, the FastAPI API and the evaluation script.

question -> (follow-up rewrite) -> hybrid retrieval -> relevance gate -> grounded LLM answer
         -> citations built from the retrieved chunks' real metadata (never from LLM text)
"""
import logging
import time

from .chunking import chunk_all
from .config import HISTORY_TURNS, TOP_K
from .llm import NOT_FOUND, generate_answer, rewrite_followup
from .loader import load_all
from .retriever import Retriever
from .vector_store import ensure_index

log = logging.getLogger("finbase")


class RAGPipeline:
    def __init__(self):
        t0 = time.time()
        self.collection, self.chunks, rebuilt = ensure_index(lambda: chunk_all(load_all()))
        self.retriever = Retriever(self.collection, self.chunks)
        log.info("Index ready: %d chunks (%s) in %.1fs", len(self.chunks),
                 "rebuilt" if rebuilt else "reused", time.time() - t0)

    @staticmethod
    def _citation(c: dict) -> dict:
        m = c["metadata"]
        return {"document": m["source"], "category": m["category_label"], "section": m["section"],
                "subsection": m.get("subsection", ""), "page": m["page"], "clauses": m.get("clauses", "")}

    def ask(self, question: str, history: list[dict] | None = None, k: int = TOP_K, mode: str = "hybrid") -> dict:
        t0 = time.time()
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty.")
        history = (history or [])[-HISTORY_TURNS:]
        standalone = rewrite_followup(question, history)
        ret = self.retriever.retrieve(standalone, k=k, mode=mode)
        chunks = ret["chunks"]

        if not ret["relevant"] or not chunks:     # safeguard 1: nothing relevant -> do not call the LLM
            result = {"answer": NOT_FOUND, "grounded": False, "sources": [], "used": []}
        else:
            result = generate_answer(standalone, chunks)
            if not result["grounded"]:
                result["answer"], result["used"] = NOT_FOUND, []

        seen, sources = set(), []
        for i in result["used"]:                 # citations only for passages the answer used
            cit = self._citation(chunks[i - 1])
            key = (cit["document"], cit["section"], cit["subsection"])
            if key not in seen:
                seen.add(key); sources.append(cit)

        confidence = max(0.0, min(1.0, 1 - ret["best_distance"]))
        out = {
            "question": question, "standalone_question": standalone,
            "answer": result["answer"], "grounded": result["grounded"], "sources": sources,
            "confidence": round(confidence, 3),
            "retrieved": [{"rank": c["rank"], "distance": c["distance"], **self._citation(c), "text": c["text"]} for c in chunks],
            "latency_ms": int((time.time() - t0) * 1000),
        }
        log.info("q=%r grounded=%s sources=%d best_dist=%.3f %dms", standalone, out["grounded"],
                 len(sources), ret["best_distance"], out["latency_ms"])
        return out
