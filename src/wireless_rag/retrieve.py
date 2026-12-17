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
from .store import get_collection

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
NETWORK_NAMES = {"verizon": "Verizon", "at&t": "AT&T", "att": "AT&T", "tmobile": "T-Mobile"}


@dataclass
class Filters:
    carriers: list = field(default_factory=list)
    networks: list = field(default_factory=list)
    brand_types: list = field(default_factory=list)

    def is_empty(self):
        return not (self.carriers or self.networks or self.brand_types)

    def describe(self):
        parts = []
        if self.carriers:
            parts.append("carrier=" + "|".join(self.carriers))
        if self.networks:
            parts.append("network=" + "|".join(self.networks))
        if self.brand_types:
            parts.append("brand_type=" + "|".join(self.brand_types))
        return "; ".join(parts) or "none"

    def to_where(self):
        """Chroma filter: (all extracted conditions) OR type == glossary."""
        if self.is_empty():
            return None
        conditions = []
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

    if re.search(r"\bpre-?paid\b", q):
        f.brand_types = list(PREPAID_TYPES)
    elif re.search(r"\bpost-?paid\b", q):
        f.brand_types = ["Postpaid"]
    return f


@dataclass
class Hit:
    id: str
    distance: float
    metadata: dict
    text: str


def retrieve(question: str, top_k: int = config.TOP_K, use_filters: bool = config.USE_FILTERS,
             model_name: str = config.EMBEDDING_MODEL, collection=None):
    """Return (hits, filters). If the filter leaves fewer than top_k chunks,
    the rest are filled from an unfiltered search so the caller always gets top_k."""
    collection = collection or get_collection(model_name)
    query_vec = embed_queries([question], model_name)
    filters = extract_filters(question) if use_filters else Filters()
    where = filters.to_where()

    hits = _query(collection, query_vec, top_k, where)
    if where is not None and len(hits) < top_k:
        seen = {h.id for h in hits}
        extra = [h for h in _query(collection, query_vec, top_k * 2, None) if h.id not in seen]
        hits += extra[: top_k - len(hits)]
    return hits, filters


def _query(collection, query_vec, n, where):
    """Exact cosine search over the chunks that pass the filter.

    Chroma's HNSW index is approximate, and with a `where` filter on a store this small
    it returned slightly different top 5s after a rebuild. With about 100 chunks, scoring
    every candidate exactly is instant and makes eval runs repeatable. Switch to
    collection.query() if the store grows to many thousands of chunks."""
    import numpy as np

    kwargs = {"include": ["embeddings", "metadatas", "documents"]}
    if where is not None:
        kwargs["where"] = where
    res = collection.get(**kwargs)
    if not res["ids"]:
        return []
    sims = np.asarray(res["embeddings"]) @ np.asarray(query_vec[0])
    order = sorted(range(len(sims)), key=lambda i: (-sims[i], res["ids"][i]))[:n]
    return [Hit(res["ids"][i], float(1 - sims[i]), res["metadatas"][i], res["documents"][i]) for i in order]
