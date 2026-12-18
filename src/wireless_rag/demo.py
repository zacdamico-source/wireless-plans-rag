"""Demo logic (milestone 8), kept apart from the Streamlit page so it can be tested and scored
without a browser.

One question goes through the same steps as scripts/ask.py:

    question (+ sidebar settings) -> router -> price calculator and/or search -> numbered sources
                                                                              -> local model answer (optional)

Two things change with where it runs:

- Search: hybrid search (vector + BM25) when a Chroma index from scripts/build_index.py is on
  this machine, otherwise keyword search (BM25) over the chunks file, which needs no index,
  no embedding model and no download. Set WIRELESS_RAG_DEMO_SEARCH=bm25 to force keyword search.
- Answers: written by the local Ollama model when it's running with the model pulled.
  Without it (for example on a hosted copy) the demo shows the sources and price tables only.
  Set WIRELESS_RAG_DEMO_SOURCES_ONLY=1 to keep a public copy sources-only even when Ollama runs
  on the same machine: the model is never checked or called, and the answer switch stays off.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field, replace
from functools import lru_cache

from . import config
from .answer import Answer, number_sources, ollama_base
from .pricing import PRICE_ASK, PriceQuery, PriceResult, _norm, load_tables, parse_query
from .retrieve import PREPAID_TYPES, Filters, retrieve
from .router import CALCULATOR_ID, Route, route, routed_hits

PLAN_TYPES = {"Any": [], "Postpaid": ["Postpaid"], "Prepaid": list(PREPAID_TYPES)}

EXAMPLES = [
    "How much hotspot do I get on AT&T Unlimited Premium 2.0?",
    "What's the cheapest plan for 4 lines with AutoPay that includes at least 50 GB of hotspot?",
    "Verizon Unlimited Plus vs T-Mobile T-Mix More for a family of 3?",
]


# ---------- sidebar settings ----------

@dataclass
class Settings:
    """Sidebar choices. Each one fills in only what the question leaves out."""
    carriers: list = field(default_factory=list)
    plan_type: str = "Any"  # a key of PLAN_TYPES
    lines: int | None = None
    autopay: bool | None = None  # None: whatever the question says (AutoPay on by default)

    @property
    def brand_types(self):
        return PLAN_TYPES.get(self.plan_type, [])

    def search_defaults(self) -> Filters | None:
        if not (self.carriers or self.brand_types):
            return None
        return Filters(carriers=list(self.carriers), brand_types=list(self.brand_types))

    def is_empty(self):
        return not (self.carriers or self.brand_types or self.lines or self.autopay is not None)

    def describe(self):
        bits = []
        if self.carriers:
            bits.append(", ".join(self.carriers))
        if self.brand_types:
            bits.append(self.plan_type.lower())
        if self.lines:
            bits.append(f"{self.lines} line" + ("s" if self.lines > 1 else ""))
        if self.autopay is not None:
            bits.append("AutoPay on" if self.autopay else "AutoPay off")
        return "; ".join(bits) or "none"


@lru_cache(maxsize=1)
def carrier_names():
    plans, _ = load_tables()
    return sorted(plans["carrier"].unique().tolist())


def apply_settings(pq: PriceQuery, s: Settings) -> PriceQuery:
    """The price query with sidebar settings filling in what the question didn't say."""
    if s.is_empty() or pq.out_of_scope:
        return pq
    pq = replace(pq, lines=list(pq.lines), carriers=list(pq.carriers), brand_types=list(pq.brand_types))
    if not pq.lines and s.lines:
        pq.lines = [s.lines]
    if pq.autopay is None and s.autopay is not None:
        pq.autopay = s.autopay
    if not (pq.carriers or pq.networks) and s.carriers:
        pq.carriers = list(s.carriers)
    if not pq.brand_types and s.brand_types:
        pq.brand_types = list(s.brand_types)
    # "How much is it for 2 lines?" with a carrier picked in the sidebar: list that carrier's plans.
    if (pq.intent is None and not pq.ambiguous and (pq.carriers or pq.brand_types)
            and re.search(PRICE_ASK, _norm(pq.question))):
        pq.intent = "price_list"
    return pq


# ---------- what's available on this machine ----------

@dataclass
class SearchEngine:
    mode: str  # "hybrid" or "bm25"
    model_name: str  # embedding model of the index ("" for keyword search)
    collection: object
    label: str
    note: str = ""  # why it fell back to keyword search, if it did


def _keyword_engine(note=""):
    from .memstore import chunk_store

    return SearchEngine("bm25", "", chunk_store(), "Keyword search (BM25), no index needed", note)


def find_search_engine() -> SearchEngine:
    """Hybrid search on the local Chroma index if it exists and its embedding model loads,
    otherwise keyword search over the chunks file."""
    if os.environ.get("WIRELESS_RAG_DEMO_SEARCH", "").lower() == "bm25":
        return _keyword_engine("Keyword search was chosen with WIRELESS_RAG_DEMO_SEARCH=bm25.")
    if not config.VECTOR_STORE_DIR.exists():
        return _keyword_engine("No search index on this machine yet (run scripts/build_index.py for hybrid search).")
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        from .embed import embed_queries
        from .store import collection_name
    except ImportError as e:
        return _keyword_engine(f"The search packages aren't installed ({e.name}), so hybrid search is off.")
    client = chromadb.PersistentClient(path=str(config.VECTOR_STORE_DIR),
                                       settings=ChromaSettings(anonymized_telemetry=False))
    problems = []
    for model in dict.fromkeys([config.EMBEDDING_MODEL, config.MINILM]):
        try:
            col = client.get_collection(collection_name(model))
            if col.count() == 0:
                continue
            embed_queries(["test"], model)  # loads the model now, so the first question isn't slow
        except Exception as e:  # noqa: BLE001 - missing collection, missing package, no download
            problems.append(f"{model}: {type(e).__name__}")
            continue
        short = model.split("/")[-1]
        return SearchEngine("hybrid", model, col, f"Hybrid search (vector + BM25), {short}")
    why = "; ".join(problems) or "the index is empty"
    return _keyword_engine(f"Hybrid search isn't available here ({why}). Run scripts/build_index.py.")


SOURCES_ONLY_MESSAGE = "This public copy shows sources and price tables only. Model answers are turned off."


def sources_only() -> bool:
    """True when WIRELESS_RAG_DEMO_SOURCES_ONLY is set to 1/true/yes/on (for public copies)."""
    return os.environ.get("WIRELESS_RAG_DEMO_SOURCES_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}


def ollama_status(model: str = config.ANSWER_MODEL, timeout: float = 1.5):
    """(ready, message): is Ollama running here with `model` pulled?

    Always (False, SOURCES_ONLY_MESSAGE) when sources_only() is on, without contacting Ollama.
    """
    if sources_only():
        return False, SOURCES_ONLY_MESSAGE
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local, so skip any proxy
    try:
        with opener.open(ollama_base() + "/api/tags", timeout=timeout) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
    except Exception:  # noqa: BLE001
        return False, "No local model is running here, so the demo shows sources and price tables only."
    wanted = {model, model if ":" in model else model + ":latest"}
    if wanted & set(names):
        return True, f"Local model {model} is running."
    return False, f"Ollama is running, but {model} isn't pulled (run: ollama pull {model})."


# ---------- one question ----------

@dataclass
class DemoResult:
    question: str
    settings: Settings
    route: Route
    hits: list  # what the answer step would be handed, in order
    sources: list  # the same, numbered (answer.Source)
    search_mode: str
    search_ran: bool = False
    search_filters: str = ""  # what retrieve() filtered on
    answer: Answer | None = None
    answer_error: str = ""
    seconds: float = 0.0

    @property
    def price(self) -> PriceResult | None:
        return self.route.result if self.route.kind in ("price", "both") else None

    def price_rows(self):
        """The calculator's rows, formatted for a table."""
        if not self.price or not self.price.quotes:
            return []
        rows = []
        for r in self.price.table():
            rows.append({
                "Plan": r["plan"],
                "Lines": r["lines"],
                "Total a month": f"${r['total']:,.2f}",
                "Per line": f"${r['per_line']:,.2f}",
                "AutoPay": r["autopay"],
                "Note": r["note"],
                "Taxes and fees": r["taxes_and_fees"],
                "Checked": r["date_checked"],
                "Source": r["source"],
            })
        return rows

    def found_chunk_ids(self):
        """Chunk ids behind the sources, counting the plans the calculator priced."""
        out = []
        for s in self.sources:
            for cid in [s.id, *s.covers]:
                if cid != CALCULATOR_ID and cid not in out:
                    out.append(cid)
        return out


ROUTE_LABELS = {"price": "Price math", "search": "Search", "both": "Price math + search"}


def run(question: str, settings: Settings | None = None, engine: SearchEngine | None = None,
        answer_backend: str | None = None, answer_model: str | None = None) -> DemoResult:
    """Route, search and (if answer_backend is given) answer one question.

    answer_backend None means sources only: no model is called. So does
    WIRELESS_RAG_DEMO_SOURCES_ONLY=1, whatever answer_backend says."""
    settings = settings or Settings()
    engine = engine or find_search_engine()
    start = time.perf_counter()

    r = route(question, apply_settings(parse_query(question), settings))
    searched = {}

    def search(q):
        hits, plan = retrieve(q, model_name=engine.model_name or config.EMBEDDING_MODEL,
                              collection=engine.collection, mode=engine.mode,
                              defaults=settings.search_defaults())
        searched["filters"] = plan.describe()
        return hits

    used = routed_hits(question, r, search)
    result = DemoResult(question, settings, r, used, number_sources(used), engine.mode,
                        bool(searched), searched.get("filters", ""))

    if answer_backend and used and not sources_only():
        from .answer import answer

        try:
            result.answer = answer(question, hits=used, backend=answer_backend, model=answer_model,
                                       use_router=False, route_override=r.kind,
                                       comparison=r.kind == "both"
                                       and sum(1 for h in used if h.id.startswith("plan::")) >= 2)
        except Exception as e:  # noqa: BLE001 - show the problem in the page instead of crashing
            result.answer_error = str(e)
    result.seconds = time.perf_counter() - start
    return result
