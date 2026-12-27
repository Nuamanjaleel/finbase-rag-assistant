"""Keyword retrieval (Okapi BM25), implemented directly to avoid another dependency.

Why: embeddings capture meaning but can miss exact tokens such as '3.49%', 'T+2', 'CIBIL' or
'15G'. BM25 rewards exact term overlap, so combining both (hybrid search) is more robust.
"""
import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?|₹")
STOP = set("a an the of to for in on is are and or my i me can what how do does when which with be by at it this that from as if".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s, dl = 0.0, len(d)
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        sc = self.scores(query)
        idx = sorted(range(len(sc)), key=lambda i: -sc[i])[:n]
        return [(i, sc[i]) for i in idx if sc[i] > 0]
