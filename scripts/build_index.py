"""Embed data/processed/rag_chunks.jsonl into the local Chroma store.

Upserts by chunk id and deletes ids that are no longer in the chunks file, so
old prices never linger after a refresh. Rerunning on unchanged data is safe.

    python scripts/build_index.py                         # default model (bge-small-en-v1.5)
    python scripts/build_index.py --model all-MiniLM-L6-v2
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wireless_rag import config  # noqa: E402
from wireless_rag.embed import embed_passages  # noqa: E402
from wireless_rag.store import collection_name, get_collection  # noqa: E402


def load_chunks(path=config.RAG_CHUNKS):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chroma_metadata(chunk):
    """Chroma takes str/int/float/bool values only, so drop blanks and add the chunk type."""
    meta = {k: v for k, v in chunk["metadata"].items() if v not in (None, "")}
    meta["type"] = chunk["type"]
    return meta


def build(model_name: str = config.EMBEDDING_MODEL, quiet: bool = False):
    chunks = load_chunks()
    ids = [c["id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise SystemExit("Duplicate chunk ids in rag_chunks.jsonl")

    start = time.time()
    embeddings = embed_passages((c["text"] for c in chunks), model_name)
    collection = get_collection(model_name)
    collection.upsert(
        ids=ids,
        documents=[c["text"] for c in chunks],
        metadatas=[chroma_metadata(c) for c in chunks],
        embeddings=embeddings,
    )
    stale = sorted(set(collection.get(include=[])["ids"]) - set(ids))
    if stale:
        collection.delete(ids=stale)
    if not quiet:
        print(
            f"Indexed {len(ids)} chunks with {model_name} in {time.time() - start:.1f}s; "
            f"removed {len(stale)} stale ids; collection {collection_name(model_name)} "
            f"in {config.VECTOR_STORE_DIR.relative_to(config.REPO_ROOT)}/"
        )
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    build(parser.parse_args().model)
