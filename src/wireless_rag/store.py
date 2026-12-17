"""Opens the persistent Chroma collection for an embedding model."""
import re

import chromadb
from chromadb.config import Settings

from . import config


def collection_name(model_name: str) -> str:
    """One collection per embedding model, since vectors from different models can't be mixed."""
    return "chunks__" + re.sub(r"[^A-Za-z0-9]+", "-", model_name).strip("-").lower()


def get_collection(model_name: str = config.EMBEDDING_MODEL, path=config.VECTOR_STORE_DIR):
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(name=collection_name(model_name), metadata={"hnsw:space": "cosine"})
