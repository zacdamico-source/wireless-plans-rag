"""Central settings: paths now, model names and retrieval settings in later milestones."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "vector_store"

PLANS_CSV = RAW_DIR / "plans.csv"
PLAN_PRICING_CSV = RAW_DIR / "plan_pricing.csv"
DEVICES_CSV = RAW_DIR / "devices.csv"
RAG_CHUNKS = PROCESSED_DIR / "rag_chunks.jsonl"

DATA_AS_OF = "2026-12-17"

# Filled in at milestones 5 and 6.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5
ANSWER_MODEL = None  # set when the answer step is built
