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
# The answer model is a free local model served by Ollama (https://ollama.com). Change this
# one line, or set WIRELESS_RAG_ANSWER_MODEL, to try another model you've pulled.
# qwen2.5:7b scored best on 17 Dec 2026 (19/21; see README) and is a ~4.7 GB download that
# wants about 16 GB of RAM. On a smaller laptop use llama3.2:3b (~2 GB, 17/21).
ANSWER_MODEL = os.environ.get("WIRELESS_RAG_ANSWER_MODEL", "qwen2.5:7b")
# "ollama" (default), "anthropic" (optional Claude Haiku comparison run, needs ANTHROPIC_API_KEY)
# or "stub" (no model; a canned answer for testing the code path).
ANSWER_BACKEND = os.environ.get("WIRELESS_RAG_BACKEND", "ollama")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_NUM_CTX = 8192  # Ollama's default context is too short for 5 plan chunks plus the rules
ANSWER_TIMEOUT_S = 300  # a 3B model on a laptop CPU can take a minute on the first call
HAIKU_MODEL = os.environ.get("WIRELESS_RAG_HAIKU_MODEL", "claude-haiku-5-5")  # optional comparison only

# Price math (milestone 7)
# The router sends price questions to the price calculator (pricing.py), feature questions to
# search, and mixed ones to both. Set False (or run with --no-router) for milestone 6's search-only answers.
USE_ROUTER = os.environ.get("WIRELESS_RAG_ROUTER", "on").lower() not in ("off", "0", "false", "no")
ROUTER_RULES = "v1"  # keyword rules in router.py; recorded with every eval run
