"""Filter, then search: pull carrier, network and prepaid/postpaid from the
question with simple rules, turn them into a Chroma `where` filter, and take
the top k chunks by vector similarity.

Glossary chunks are always allowed through the filter, since a term like
"premium data" applies to every carrier.
"""
import re
from dataclasses import dataclass, field

from . import config
from .embed import embed_queries

BIG_THREE = ["Verizon", "AT&T", "T-Mobile"]
PREPAID_TYPES = ["Prepaid", "Prepaid MVNO"]

# Longest phrases first, so "verizon prepaid" wins over "verizon".
CARRIER_PATTERNS = [
    (r"verizon prepaid", "Verizon Prepaid"),
    (r"(?:at&t|\batt\b) prepaid", "AT&T Prepaid"),
    (r"\bmetro\b", "Metro by T-Mobile"),
    (r"\bcricket\b", "Cricket Wireless"),
    (r"\bmint\b", "Mint Mobile"),
    (r"\bvisible\b", "Visible"),
    (r"\bus mobile\b", "US Mobile"),
    (r"t-?mobile|\bt-mix\b|\btmo\b", "T-Mobile"),
    (r"\bverizon\b", "Verizon"),
    (r"at&t|\batt\b", "AT&T"),
]
NETWORK_PATTERN = r"(verizon|at&t|\batt\b|t-?mobile)(?:'s|’s)?\s+network"
# A question is about a phone only if it names one; otherwise phone chunks are left out,
# since their short texts otherwise outrank long plan chunks on bare plan names.
DEVICE_PATTERN = r"\b(?:iphone|galaxy|pixel|motorola|moto|razr|flip\d*|fold\d*|smartphones?)\b"
NETWORK_NAMES = {"verizon": "Verizon", "at&t": "AT&T", "att": "AT&T", "tmobile": "T-Mobile"}


@dataclass
class Filters:
    carriers: list = field(default_factory=list)
    networks: list = field(default_factory=list)
    brand_types: list = field(default_factory=list)
    exclude_devices: bool = False

    def is_empty(self):
        return not (self.carriers or self.networks or self.brand_types or self.exclude_devices)

    def describe(self):
        parts = []
        if self.carriers:
            parts.append("carrier=" + "|".join(self.carriers))
        if self.networks:
            parts.append("network=" + "|".join(self.networks))
        if self.brand_types:
            parts.append("brand_type=" + "|".join(self.brand_types))
        if self.exclude_devices:
            parts.append("no phones")
        return "; ".join(parts) or "none"

    def to_where(self, include_glossary: bool = True):
        """Chroma filter: (all extracted conditions) OR type == glossary.

        With include_glossary=False (one side of a comparison, which names a plan or a
        phone, not a term), glossary chunks are left out so they can't take its places."""
        if not include_glossary:
            no_glossary = {"type": {"$ne": "glossary"}}
            inner = Filters(self.carriers, self.networks, self.brand_types, self.exclude_devices).to_where()
            return no_glossary if inner is None else {"$and": [inner["$or"][0], no_glossary]}
        if self.is_empty():
            return None
        conditions = []
        if self.exclude_devices:
            conditions.append({"type": {"$ne": "device"}})
        if self.carriers:
            conditions.append({"carrier": {"$in": self.carriers}})
        if self.networks:
            conditions.append({"network": {"$in": self.networks}})
        if self.brand_types:
            conditions.append({"brand_type": {"$in": self.brand_types}})
        matched = conditions[0] if len(conditions) == 1 else {"$and": conditions}
        return {"$or": [matched, {"type": "glossary"}]}


def extract_filters(question: str) -> Filters:
    q = question.lower().replace("’", "'")
    f = Filters()

    # "on the Verizon network" / "T-Mobile's network" is a network filter, not a carrier one.
    for m in re.finditer(NETWORK_PATTERN, q):
        name = NETWORK_NAMES[m.group(1).replace("-", "")]
        if name not in f.networks:
            f.networks.append(name)
    q = re.sub(NETWORK_PATTERN, " ", q)

    if re.search(r"\bbig (?:3|three)\b", q):
        f.carriers.extend(BIG_THREE)
    for pattern, carrier in CARRIER_PATTERNS:
        if re.search(pattern, q):
            if carrier not in f.carriers:
                f.carriers.append(carrier)
            q = re.sub(pattern, " ", q)  # so "verizon prepaid" doesn't also count as "verizon"

    f.exclude_devices = not re.search(DEVICE_PATTERN, question.lower())

    if re.search(r"\bpre-?paid\b", q):
        f.brand_types = list(PREPAID_TYPES)
    elif re.search(r"\bpost-?paid\b", q):
        f.brand_types = ["Postpaid"]
    return f


def fill_filters(f: Filters, defaults: Filters) -> Filters:
    """The question's own filters, with `defaults` filling only the parts it leaves blank.

    A carrier or network named in the question wins over a default carrier, and a
    prepaid/postpaid word in the question wins over a default plan type."""
    out = Filters(list(f.carriers), list(f.networks), list(f.brand_types), f.exclude_devices)
    if not (out.carriers or out.networks) and defaults.carriers:
        out.carriers = list(defaults.carriers)
    if not out.brand_types and defaults.brand_types:
        out.brand_types = list(defaults.brand_types)
    return out


# ---------- comparison questions ----------

# Words that end the second side of "X vs Y ..." / "between X and Y ...".
SIDE_END = r"(?:,|\?|$|\s+(?:for|besides|which|is|on|with)\b)"


def _names_a_brand(text: str) -> bool:
    return any(re.search(p, text.lower()) for p, _ in CARRIER_PATTERNS)


def _is_bare_carrier(text: str) -> bool:
    t = re.sub(r"[^a-z&\- ]", "", text.lower()).strip()
    return any(re.fullmatch(p, t) for p, _ in CARRIER_PATTERNS)


def split_comparison(question: str):
    """Return the two things being compared, or None.

    Rules, in order:
    - "X vs Y" / "X versus Y": always a comparison.
    - "between X and Y": always a comparison.
    - "X or Y": only when both sides name a carrier or brand and they are not just a
      list of carrier names ("Verizon, AT&T or T-Mobile" is a filter, not a comparison).
    Each side runs from the nearest comma (or the start) to the nearest comma, "?" or
    trailing phrase like "for one line".
    """
    q = question.strip()
    m = re.search(r"between\s+(.+?)\s+and\s+(.+?)" + SIDE_END, q, flags=re.I)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    for joiner, needs_brands in ((r"\s+(?:vs\.?|versus)\s+", False), (r"\s+or\s+", True)):
        m = re.search(joiner, q, flags=re.I)
        if not m:
            continue
        left = re.split(r",", q[: m.start()])[-1].strip()
        right_m = re.match(r"(.+?)" + SIDE_END, q[m.end():], flags=re.I)
        right = (right_m.group(1) if right_m else q[m.end():]).strip()
        if not left or not right:
            continue
        if needs_brands:
            if not (_names_a_brand(left) and _names_a_brand(right)):
                continue
            if _is_bare_carrier(left) and _is_bare_carrier(right):
                continue
        return left, right
    return None


# ---------- search ----------

@dataclass
class Hit:
    id: str
    distance: float
    metadata: dict
    text: str


@dataclass
class Plan:
    """What retrieve() did, for printing and for the eval files."""
    filters: list
    sides: list = None

    def describe(self):
        if self.sides:
            return " || ".join(f"[{side}] {f.describe()}" for side, f in zip(self.sides, self.filters))
        return self.filters[0].describe()


_bm25_cache = {}


def _bm25_for(collection):
    key = (collection.name, collection.count())
    if key not in _bm25_cache:
        everything = collection.get(include=["documents"])
        from .keyword import BM25

        _bm25_cache[key] = BM25(everything["ids"], everything["documents"])
    return _bm25_cache[key]


def retrieve(question: str, top_k: int = config.TOP_K, use_filters: bool = config.USE_FILTERS,
             model_name: str = config.EMBEDDING_MODEL, collection=None,
             mode: str = config.SEARCH_MODE, split_comparisons: bool = config.SPLIT_COMPARISONS,
             defaults: "Filters | None" = None):
    """Return (hits, plan).

    mode: "vector" (embedding similarity), "bm25" (keywords) or "hybrid" (reciprocal rank
    fusion of the two). With split_comparisons, an "X vs Y" question runs one search per
    side, each with its own filter and without glossary chunks (a side names a plan or a
    phone), and the two ranked lists are interleaved so both sides get places in the top k.

    defaults (milestone 8 demo sidebar): carrier and plan-type filters that apply only where
    the question (or one side of a comparison) doesn't name its own. Leave None for eval runs.
    """
    if collection is None:
        from .store import get_collection  # imported here so the rules above work without chromadb

        collection = get_collection(model_name)
    sides = split_comparison(question) if split_comparisons else None
    queries = list(sides) if sides else [question]
    filters = [extract_filters(q) if use_filters else Filters() for q in queries]
    if defaults is not None:
        filters = [fill_filters(f, defaults) for f in filters]

    ranked = [_search(collection, q, f.to_where(include_glossary=not sides), top_k, model_name, mode)
              for q, f in zip(queries, filters)]
    if len(ranked) == 1:
        hits = ranked[0]
    else:
        hits, seen = [], set()
        for rank in range(top_k):
            for side_hits in ranked:
                if rank < len(side_hits) and side_hits[rank].id not in seen and len(hits) < top_k:
                    hits.append(side_hits[rank])
                    seen.add(side_hits[rank].id)

    if len(hits) < top_k:  # filter left too few chunks: fill from an unfiltered search
        seen = {h.id for h in hits}
        extra = [h for h in _search(collection, question, None, top_k * 2, model_name, mode) if h.id not in seen]
        hits += extra[: top_k - len(hits)]
    return hits, Plan(filters, list(sides) if sides else None)


def _search(collection, query, where, n, model_name, mode):
    """Exact search over the chunks that pass the filter.

    Chroma's HNSW index is approximate, and with a `where` filter on a store this small
    it returned slightly different top 5s after a rebuild. With about 100 chunks, scoring
    every candidate exactly is instant and makes eval runs repeatable. Switch to
    collection.query() if the store grows to many thousands of chunks."""
    import numpy as np

    kwargs = {"include": ["embeddings", "metadatas", "documents"]}
    if where is not None:
        kwargs["where"] = where
    res = collection.get(**kwargs)
    ids = res["ids"]
    if not ids:
        return []

    sims = np.asarray(res["embeddings"]) @ np.asarray(embed_queries([query], model_name)[0]) if mode != "bm25" else None
    if mode == "vector":
        score = {cid: float(s) for cid, s in zip(ids, sims)}
    else:
        kw = _bm25_for(collection).score(query, ids)
        if mode == "bm25":
            score = kw
        else:  # hybrid: reciprocal rank fusion, k=60 as in the original RRF paper
            vec_rank = {cid: r for r, cid in enumerate(sorted(ids, key=lambda c: -sims[ids.index(c)]))}
            kw_rank = {cid: r for r, cid in enumerate(sorted(ids, key=lambda c: -kw[c]))}
            score = {cid: 1 / (60 + vec_rank[cid]) + 1 / (60 + kw_rank[cid]) for cid in ids}

    order = sorted(range(len(ids)), key=lambda i: (-score[ids[i]], ids[i]))[:n]
    dist = lambda i: float(1 - sims[i]) if sims is not None else float("nan")  # noqa: E731
    return [Hit(ids[i], dist(i), res["metadatas"][i], res["documents"][i]) for i in order]
