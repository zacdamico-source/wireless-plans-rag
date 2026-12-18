"""An in-memory stand-in for the Chroma collection, for keyword (BM25) search with no index (milestone 8).

The demo runs in places where the vector index can't be built: a hosted copy, or a laptop
that hasn't run scripts/build_index.py yet. This store reads data/processed/rag_chunks.jsonl
straight into memory and answers the one Chroma call that BM25 search needs,
`collection.get(include=..., where=...)`, including the same `where` filters (carrier,
network, plan type, no phones, glossary always allowed). So retrieve(..., mode="bm25",
collection=ChunkStore()) runs the exact rules, comparison split and fill-up step that the
eval scores, with keyword ranking only.

It has no embeddings, so it can't do vector or hybrid search.
"""
import json
from functools import lru_cache

from . import config


def chroma_metadata(chunk):
    """Same metadata build_index.py stores in Chroma: blanks dropped, chunk type added."""
    meta = {k: v for k, v in chunk["metadata"].items() if v not in (None, "")}
    meta["type"] = chunk["type"]
    return meta


def matches(meta: dict, where) -> bool:
    """Evaluate the subset of Chroma's `where` syntax that retrieve.Filters.to_where() produces:
    $or, $and, {"field": {"$in": [...]}}, {"field": {"$ne": v}}, {"field": {"$eq": v}} and {"field": v}."""
    if where is None:
        return True
    if "$or" in where:
        return any(matches(meta, w) for w in where["$or"])
    if "$and" in where:
        return all(matches(meta, w) for w in where["$and"])
    for field, cond in where.items():
        value = meta.get(field)
        if isinstance(cond, dict):
            for op, arg in cond.items():
                if op == "$in" and value not in arg:
                    return False
                if op == "$nin" and value in arg:
                    return False
                if op == "$ne" and value == arg:
                    return False
                if op == "$eq" and value != arg:
                    return False
                if op not in ("$in", "$nin", "$ne", "$eq"):
                    raise ValueError(f"memstore doesn't support {op}")
        elif value != cond:
            return False
    return True


class ChunkStore:
    """Chroma-shaped, read-only, in memory."""

    name = "memory::rag_chunks"

    def __init__(self, path=config.RAG_CHUNKS):
        with open(path, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
        self.ids = [c["id"] for c in chunks]
        self.documents = [c["text"] for c in chunks]
        self.metadatas = [chroma_metadata(c) for c in chunks]

    def count(self):
        return len(self.ids)

    def get(self, include=None, where=None, ids=None):
        include = include or ["metadatas", "documents"]
        keep = [i for i, cid in enumerate(self.ids)
                if (ids is None or cid in ids) and matches(self.metadatas[i], where)]
        out = {"ids": [self.ids[i] for i in keep]}
        if "documents" in include:
            out["documents"] = [self.documents[i] for i in keep]
        if "metadatas" in include:
            out["metadatas"] = [self.metadatas[i] for i in keep]
        if "embeddings" in include:
            out["embeddings"] = None  # retrieve._search asks for them but uses none in mode="bm25"
        return out


@lru_cache(maxsize=1)
def chunk_store():
    return ChunkStore()
