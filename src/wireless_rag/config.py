"""Central settings: paths, embedding model and retrieval settings."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "vector_store"  # gitignored, rebuilt by scripts/build_index.py
EVAL_DIR = REPO_ROOT / "eval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

PLANS_CSV = RAW_DIR / "plans.csv"
PLAN_PRICING_CSV = RAW_DIR / "plan_pricing.csv"
DEVICES_CSV = RAW_DIR / "devices.csv"
RAG_CHUNKS = PROCESSED_DIR / "rag_chunks.jsonl"

DATA_AS_OF = "2026-12-17"

# Retrieval (milestone 5)
# Default embedding model, downloaded from Hugging Face on first use.
# "all-MiniLM-L6-v2" is the smaller alternative; it uses Chroma's built-in ONNX copy,
# so it needs no Hugging Face download. Override either way with --model or the
# WIRELESS_RAG_EMBEDDING environment variable.
EMBEDDING_MODEL = os.environ.get("WIRELESS_RAG_EMBEDDING", "BAAI/bge-small-en-v1.5")
MINILM = "all-MiniLM-L6-v2"
# bge v1.5 models retrieve better when the query (not the passage) carries this prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
TOP_K = 5
USE_FILTERS = True  # rule-based metadata filter before search
# v1: carrier, network, prepaid/postpaid. v2 adds: phone chunks only when a phone is named,
# and each side of a comparison searched on its own. Recorded with every eval run.
FILTER_RULES = "v2"
SEARCH_MODE = "hybrid"  # "vector", "bm25" or "hybrid" (vector + BM25 keywords, rank fusion)
SPLIT_COMPARISONS = True  # "X vs Y" questions search each side separately

# Answer step (milestone 6)
ANSWER_MODEL = None  # a local Ollama model, set when the answer step is built
