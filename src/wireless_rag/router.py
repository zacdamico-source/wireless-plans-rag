"""Router (milestone 7): send a question to price math, search, or both.

Price math (pricing.py) is exact but only knows the price tables. Search (retrieve.py) finds the
plan, phone and glossary chunks that explain features, terms and fine print. The router picks:

- "price": the question is about money only (how much, cheapest, under $X, how much cheaper).
  The answer is built from the calculator's figures and the chunks of the plans it priced.
- "both": the question asks about money and something else (hotspot, perks, "is it worth it"),
  or it compares plans without asking about price. Search runs as usual and the calculator's
  figures are added as the first source.
- "search": everything else, including phones, glossary terms and plans the data doesn't cover.

The rules are plain keyword rules (ROUTER_RULES = "v1" in config.py), checked in tests/test_pricing.py
and scored by `python eval/run_eval.py --pricing`.
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from . import config
from .pricing import PriceResult, calculate, parse_query
from .retrieve import Hit

# Words that make a question about money. "How much hotspot/data" is about an allowance, not a price.
PRICE_WORDS = re.compile(
    r"\bhow much(?! (?:more |premium |high[- ]speed )?(?:hotspot|data|gb|gigs?)\b)|\bcosts?\b|\bprices?\b|\bpricing\b"
    r"|\btotal\b|\bmonthly\b|\bper month\b|\ba month\b|/mo\b|\bper line\b|\bcheap(?:er|est)?\b|\bexpensive\b"
    r"|\bsave\b|\bsavings?\b|\bbudget\b|\bafford|\b(?:under|less than|below|at most|up to) \$|\bbill\b(?! (?:always|more))",
    re.I)
# Words that ask about something the price tables don't hold.
FEATURE_WORDS = re.compile(
    r"\bhotspot\b|\bdata\b|\bstream|\b4k\b|\bhd\b|\binternational\b|\bpicks?\b|\bperks?\b|\bfees?\b|\btax(?:es)?\b"
    r"|\bnetwork\b|\bprice lock\b|\block\b|\binclude[sd]?\b|\bcome with\b|\bmean\b|\bwhat(?: is|'s) an?\b|\bexplain"
    r"|\bdifference\b|\bworth\b|\bbesides\b|\bspeed\b|\bthrottl|\bslow|\bbetter\b|\bwhy would\b|\bnetflix\b"
    r"|\bhbo\b|\bhulu\b|\bdisney\b|\bapple tv\b|\bperk|\bdiscount\b|\bupgrade\b|\bpriority\b|\bdeprioriti",
    re.I)
# Phrases the calculator itself filters on, so they don't make a question about features.
FILTER_PHRASES = re.compile(
    r"(?:with |that has |and )?at least \d+\s*(?:gb|gigs?)(?: of)?(?: high[- ]speed)? hotspot"
    r"|(?:on |using )?(?:the )?[\w&+. -]{2,20}?'?s? network\b"
    r"|\bhotspot of at least \d+\s*(?:gb|gigs?)",
    re.I)


@dataclass
class Route:
    kind: str  # "price", "search" or "both"
    reason: str
    result: PriceResult | None = None  # the calculator's answer when kind is "price" or "both"


def route(question: str, query=None) -> Route:
    """Pick the path for a question. Pass `query` (a PriceQuery) to use one already parsed and
    adjusted, as the demo does with its sidebar settings; by default the question is parsed here."""
    query = query or parse_query(question)
    if query.intent is None:
        why = "outside the price tables" if query.out_of_scope else "no price question the calculator can answer"
        return Route("search", why)
    result = calculate(question, query)
    if result is None:
        return Route("search", "the calculator found no price")
    if not result.quotes:
        # e.g. no price for that many lines: say so, and let search add what the plan pages say
        return Route("both", f"the calculator found no matching price ({result.intent})", result)

    rest = FILTER_PHRASES.sub(" ", question)
    price = bool(PRICE_WORDS.search(rest))
    feature = bool(FEATURE_WORDS.search(rest))
    if price and not feature:
        return Route("price", f"price question ({result.intent})", result)
    if price and feature:
        return Route("both", f"price and feature question ({result.intent})", result)
    if query.intent in ("compare", "line_compare", "cheapest", "under_budget", "price_list"):
        return Route("both", f"{result.intent} without a price word", result)
    if (query.lines or query.autopay is not None) and not feature:
        return Route("both", "a plan with lines or AutoPay but no price word", result)
    return Route("search", "a plan is named but nothing asks about price")


# ---------- turning a route into sources for the answer step ----------

CALCULATOR_ID = "pricing::calculator"


@lru_cache(maxsize=1)
def _chunks_by_id():
    with open(config.RAG_CHUNKS, encoding="utf-8") as f:
        return {c["id"]: c for c in (json.loads(line) for line in f if line.strip())}


def plan_hits(plan_ids):
    """The plan chunks for these plans, read straight from the chunks file (no search index needed)."""
    chunks = _chunks_by_id()
    return [Hit(c["id"], 0.0, c["metadata"], c["text"]) for c in (chunks.get(f"plan::{p}") for p in plan_ids) if c]


def calculator_hit(result: PriceResult) -> Hit:
    """The calculator's figures as a source. `covers` names the plan chunks it priced, so citing it
    counts as citing those plans when answers are graded."""
    meta = {"type": "pricing", "covers": [f"plan::{p}" for p in result.plan_ids],
            "intent": result.intent, "date_checked": result.date_checked}
    return Hit(CALCULATOR_ID, 0.0, meta, result.as_source_text())


def routed_hits(question, r: Route, search=None, top_k=config.TOP_K):
    """Sources for a routed question. `search(question)` runs retrieval and is only called when needed.

    - price: the calculator, then the plan chunks of the plans it priced (top_k in all).
    - both: the calculator, the plan chunks it priced, then the search results (top_k in all,
      so the prompt stays about the size milestone 6 used).
    - search: the search results."""
    if r.kind == "search":
        return search(question)
    rest = plan_hits(r.result.plan_ids)
    if r.kind == "both":
        seen = {h.id for h in rest}
        rest += [h for h in search(question) if h.id not in seen and h.id != CALCULATOR_ID]
    return [calculator_hit(r.result), *rest[: max(top_k - 1, 1)]]
