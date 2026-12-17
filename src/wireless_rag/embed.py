"""Embeds passages and queries with the configured model.

Two backends:
- any sentence-transformers model name (default BAAI/bge-small-en-v1.5), downloaded from Hugging Face;
- "all-MiniLM-L6-v2", using Chroma's bundled ONNX copy (no Hugging Face download).
Embeddings are L2-normalized so cosine distance in Chroma ranks them correctly.
"""
from functools import lru_cache

import numpy as np

from . import config


@lru_cache(maxsize=4)
def _backend(model_name: str):
    if model_name == config.MINILM:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        ef = DefaultEmbeddingFunction()
        return lambda texts: np.asarray(ef(list(texts)), dtype=np.float32)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    return lambda texts: model.encode(list(texts), batch_size=32)


def _normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def query_instruction(model_name: str) -> str:
    return config.BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""


def embed_passages(texts, model_name: str = config.EMBEDDING_MODEL):
    return _normalize(_backend(model_name)(list(texts))).tolist()


def embed_queries(texts, model_name: str = config.EMBEDDING_MODEL):
    prefix = query_instruction(model_name)
    return _normalize(_backend(model_name)([prefix + t for t in texts])).tolist()
