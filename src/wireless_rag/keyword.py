"""Okapi BM25 keyword scoring over the chunk texts, for hybrid search.

Plan names like "Elite 2.0" or "T-Mix More" are exact strings a customer types,
which keyword matching catches even when the embedding ranks a similar plan higher.
"""
import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9&+.]+")


def tokenize(text: str):
    return [t.strip(".") for t in TOKEN.findall(text.lower()) if t.strip(".")]


class BM25:
    def __init__(self, ids, texts, k1: float = 1.5, b: float = 0.75):
        self.ids = list(ids)
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        self.lengths = [len(d) for d in docs]
        self.avgdl = sum(self.lengths) / len(docs)
        self.tfs = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.index = {cid: i for i, cid in enumerate(self.ids)}

    def score(self, query: str, candidate_ids):
        terms = tokenize(query)
        out = {}
        for cid in candidate_ids:
            i = self.index[cid]
            tf, dl = self.tfs[i], self.lengths[i]
            out[cid] = sum(
                self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                for t in terms
            )
        return out
