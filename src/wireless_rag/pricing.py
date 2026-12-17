"""Price math (milestone 7): exact plan prices from the CSVs, computed with pandas.

The answer model never does arithmetic. This module reads a price question, finds the
plans it names (or the plans that pass its filters), looks up the right rows of
plan_pricing.csv and does the sums: totals by line count, AutoPay on or off,
differences, yearly savings, cheapest and under-a-budget lists. It returns rows and
a short factual summary, not prose; the answer model writes the reply around them.

Pricing conventions (the same ones the test answers use, see eval/README.md):
- "With AutoPay" uses the AutoPay columns. A plan with no AutoPay price shown (most
  prepaid) uses its listed price, and the result says so.
- Verizon myPlan at 3 or 4 lines uses the price after the account credit, since that is
  what the bill shows; the list price is kept beside it.
- Promo rows (price_basis "as_shown_promo") are never used.
- A row whose note says "5-6 lines" covers both counts (AT&T), at the same per-line price.
- When a plan has more than one regular price for the same line count (Mint 12-month vs
  3-month prepay, US Mobile first year vs renewal), every option is listed and the
  lowest one is used for "cheapest" and comparisons.
- Taxes and fees are as the plan states (included, extra, or the page doesn't say).

    from wireless_rag.pricing import calculate
    result = calculate("family of 4 on T-Mix More without autopay?")
    print(result.summary)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from . import config

# Products and discounts the dataset leaves out (see data/README.md). A price question
# about them goes to search, so the answer model can say they're not in the data,
# instead of the calculator quoting a regular plan.
OUT_OF_SCOPE = (r"\b55\s*\+|\bseniors?\b|\bmilitary\b|\bveterans?\b|\bfirst responders?\b|\bstudents?\b"
                r"|\bteachers?\b|\bnurses?\b|\bbusiness\b|\bcompany\b|\bemployees?\b|home internet|\bfiber\b"
                r"|\btablets?\b|\bipad\b|\bwatch(?:es)?\b|\bhotspot device\b|\bjetpack\b|\binternational plan\b")

WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "a single": 1, "single": 1}
NUM = r"(\d+|one|two|three|four|five|six|a single|single)"
PARTNER = r"(?:wife|husband|partner|spouse|girlfriend|boyfriend|fianc[eé]e?|son|daughter|kid|mom|dad|mother|father|brother|sister|roommate)"

# Words that only qualify a plan name, never name one on their own.
GENERIC_TOKENS = {"unlimited", "prepaid", "plan", "5g", "the", "with", "and", "&", "mobile"}


# ---------------------------------------------------------------- data

@lru_cache(maxsize=4)
def load_tables(plans_csv=str(config.PLANS_CSV), pricing_csv=str(config.PLAN_PRICING_CSV)):
    plans = pd.read_csv(plans_csv).set_index("plan_id")
    pricing = pd.read_csv(pricing_csv)
    pricing["pricing_note"] = pricing["pricing_note"].fillna("")
    return plans, pricing


def money(x: float) -> str:
    x = round(float(x), 2)
    return f"${x:,.0f}" if x == int(x) else f"${x:,.2f}"


def display_name(pid: str) -> str:
    """'AT&T Unlimited Premium 2.0', 'T-Mobile T-Mix More', 'Visible+', 'Verizon Prepaid Unlimited'."""
    plans, _ = load_tables()
    brand, plan = plans.loc[pid, "carrier"], plans.loc[pid, "plan_name"]
    if plan.startswith(brand.split()[0]):
        return plan
    if plan.split()[0] in brand.split():
        return f"{brand.split()[0]} {plan}"
    return f"{brand} {plan}"


def hotspot_gb(text) -> float | None:
    """High-speed hotspot in GB from the plan's hotspot field.

    0 for "None ...", None when unknown or when the hotspot is unlimited but speed-capped
    from the first GB ("Unlimited at up to 10 Mbps"), which doesn't count as N GB of
    high-speed hotspot."""
    t = str(text).strip()
    if t.lower().startswith("none"):
        return 0.0
    if t.lower().startswith("unlimited at up to"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*GB", t)
    return float(m.group(1)) if m else None


def taxes_note(pid: str) -> str:
    plans, _ = load_tables()
    v = str(plans.loc[pid, "taxes_fees_included"]).strip().lower()
    return {"yes": "taxes and fees included", "no": "taxes and fees extra"}.get(v, "the price page doesn't say whether taxes and fees are included")


# ---------------------------------------------------------------- price lookup

@dataclass
class Quote:
    plan_id: str
    name: str
    lines: int
    total: float
    per_line: float
    autopay: bool  # which price column the figure comes from
    autopay_shown: bool  # False when AutoPay was wanted but the plan only lists one price
    basis: str
    note: str
    list_total: float | None = None  # before an account credit, when a credit was applied
    options: int = 1  # regular prices this plan has for this line count (terms, first year vs renewal)
    range_note: str = ""  # "5-6 lines" when one row covers several line counts
    taxes: str = ""
    source_url: str = ""
    date_checked: str = ""

    def as_row(self):
        return {"plan": self.name, "lines": self.lines, "total": self.total, "per_line": self.per_line,
                "autopay": "yes" if self.autopay else ("listed price" if not self.autopay_shown else "no"),
                "list_total_before_credit": self.list_total if self.list_total is not None else "",
                "note": self.note, "basis": self.basis, "taxes_and_fees": self.taxes,
                "source": self.source_url, "date_checked": self.date_checked}


def _covers(row, lines: int) -> bool:
    if int(row["lines"]) == lines:
        return True
    m = re.search(r"(\d+)\s*-\s*(\d+) lines", row["pricing_note"])
    return bool(m) and int(m.group(1)) <= lines <= int(m.group(2))


def _is_credit(note: str) -> bool:
    return note.startswith("After $")


def quotes(pid: str, lines: int, autopay: bool = True, credit: bool = True) -> list[Quote]:
    """Every regular price option for `lines` lines, lowest first.

    autopay=True uses the AutoPay price, or the listed price when the plan shows no
    AutoPay price. autopay=False uses the price without AutoPay, and returns nothing
    when the plan shows only an AutoPay price."""
    plans, pricing = load_tables()
    rows = pricing[(pricing.plan_id == pid) & (pricing.price_basis != "as_shown_promo")]
    rows = rows[[_covers(r, lines) for _, r in rows.iterrows()]]
    if rows.empty:
        return []

    def cols(use_autopay):
        return ("price_per_line_autopay", "total_monthly_autopay") if use_autopay else \
               ("price_per_line_no_autopay", "total_monthly_no_autopay")

    use_autopay = autopay
    per_col, tot_col = cols(use_autopay)
    priced = rows.dropna(subset=[per_col])
    autopay_shown = True
    if autopay and priced.empty:  # no AutoPay price on the page: fall back to the listed price
        use_autopay, autopay_shown = False, False
        per_col, tot_col = cols(False)
        priced = rows.dropna(subset=[per_col])
    if priced.empty:
        return []

    credit_rows = priced[priced.pricing_note.map(_is_credit)]
    list_rows = priced[~priced.pricing_note.map(_is_credit)]
    chosen = credit_rows if (credit and not credit_rows.empty) else list_rows

    out = []
    meta = plans.loc[pid]
    for _, r in chosen.iterrows():
        rng = re.search(r"\d+\s*-\s*\d+ lines", r["pricing_note"])
        exact = int(r["lines"]) == lines
        total = float(r[tot_col]) if exact else float(r[per_col]) * lines
        list_total = None
        if _is_credit(r["pricing_note"]) and not list_rows.empty:
            lr = list_rows.iloc[0]
            list_total = float(lr[tot_col]) if int(lr["lines"]) == lines else float(lr[per_col]) * lines
        out.append(Quote(pid, display_name(pid), lines, round(total, 2), round(float(r[per_col]), 2),
                         use_autopay, autopay_shown, str(r["price_basis"]), r["pricing_note"],
                         list_total=list_total, options=len(chosen), range_note=rng.group(0) if rng else "",
                         taxes=taxes_note(pid), source_url=str(meta["source_url"]),
                         date_checked=str(meta["date_checked"])))
    return sorted(out, key=lambda q: (q.total, q.note))


def best_quote(pid: str, lines: int, autopay: bool = True) -> Quote | None:
    qs = quotes(pid, lines, autopay)
    return qs[0] if qs else None


# ---------------------------------------------------------------- finding plans in a question

def _norm(text: str) -> str:
    t = text.lower().replace("’", "'").replace("&amp;", "&")
    t = re.sub(r"(\d)\s+gb\b", r"\1gb", t)  # "6 GB" -> "6gb"
    t = re.sub(r"\bt\s?-?\s?mix\b", "t-mix", t)
    t = re.sub(r"[^a-z0-9&+.$'\- ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=1)
def plan_aliases() -> dict:
    """plan_id -> {name a customer might use for it: True if it only counts with the carrier named}.

    Built from the plan names in plans.csv, not from any test question: the full name
    without parentheses, without a trailing "2.0", and without a leading "Unlimited"
    ("Premium 2.0", "Plus"). One-word names ("Plus") and names made only of generic words
    ("Unlimited 5G", "Prepaid Unlimited") count only when the question also names the
    plan's carrier; see find_plans()."""
    plans, _ = load_tables()
    out = {}
    for pid, row in plans.iterrows():
        base = _norm(re.sub(r"\(.*?\)", " ", row["plan_name"]))
        full = {base, _norm(row["plan_name"]), re.sub(r"\s+2\.0$", "", base)}
        names = set(full)
        for n in full:
            if n.startswith("unlimited "):
                short = n[len("unlimited "):]
                if not set(short.split()) <= GENERIC_TOKENS:  # "Unlimited 5G" -> "5g" names nothing
                    names.add(short)
        out[pid] = {n.strip(): (len(n.split()) == 1 or set(n.split()) <= GENERIC_TOKENS)
                    for n in names if n.strip()}
    return out


def _carriers_named(question: str) -> list:
    from .retrieve import extract_filters

    return extract_filters(question).carriers


def find_plans(question: str):
    """Plans named in the question, in the order they appear.

    Returns (plan_ids, ambiguous), where ambiguous lists the names that fit more than one
    plan even after using the carriers named in the question."""
    plans, _ = load_tables()
    t = _norm(question)
    named_carriers = set(_carriers_named(question))
    found = []  # (start, end, alias, {plan ids})
    spans = {}
    needs_carrier = {}
    for pid, names in plan_aliases().items():
        for alias, needs in names.items():
            needs_carrier[alias] = needs_carrier.get(alias, False) or needs
            for m in re.finditer(r"(?<![a-z0-9+])" + re.escape(alias) + r"(?![a-z0-9+])", t):
                # "Visible plans" means the brand, not the plan named "Visible"
                if re.match(r"\s*plans\b", t[m.end():]):
                    continue
                spans.setdefault((m.start(), m.end(), alias), set()).add(pid)
    # Longest names first; a shorter name inside a longer match doesn't count again.
    taken = []
    for (start, end, alias), pids in sorted(spans.items(), key=lambda kv: (-(kv[0][1] - kv[0][0]), kv[0][0])):
        if any(start < e and end > s for s, e in taken):
            continue
        found.append((start, end, alias, pids))
        taken.append((start, end))

    chosen, ambiguous = [], []
    for start, end, alias, pids in sorted(found):
        short = needs_carrier[alias]
        with_carrier = {p for p in pids if plans.loc[p, "carrier"] in named_carriers}
        if with_carrier:
            pids = with_carrier
        elif short or len(pids) > 1:
            if len(pids) > 1:
                ambiguous.append(alias)
            continue  # a one-word name needs its carrier; a shared name can't be resolved
        if len(pids) > 1:
            ambiguous.append(alias)
            continue
        pid = next(iter(pids))
        if pid not in chosen:
            chosen.append(pid)
    return chosen, ambiguous


# ---------------------------------------------------------------- reading a price question

@dataclass
class PriceQuery:
    question: str
    plans: list = field(default_factory=list)
    ambiguous: list = field(default_factory=list)
    lines: list = field(default_factory=list)  # line counts named, in order
    autopay: bool | None = None  # None: not said
    max_price: float | None = None
    max_inclusive: bool = True
    budget_per_line: bool = False
    min_hotspot_gb: float | None = None
    carriers: list = field(default_factory=list)
    networks: list = field(default_factory=list)
    brand_types: list = field(default_factory=list)
    cheapest: bool = False
    yearly: bool = False
    savings: bool = False
    out_of_scope: bool = False
    intent: str | None = None  # quote, compare, line_compare, autopay_savings, cheapest, under_budget, price_list

    def describe(self):
        bits = [f"intent={self.intent}"]
        if self.plans:
            bits.append("plans=" + "|".join(self.plans))
        if self.lines:
            bits.append("lines=" + "|".join(map(str, self.lines)))
        if self.autopay is not None:
            bits.append(f"autopay={'on' if self.autopay else 'off'}")
        if self.max_price is not None:
            bits.append(f"max={'<=' if self.max_inclusive else '<'}{self.max_price:g}{'/line' if self.budget_per_line else ''}")
        if self.min_hotspot_gb is not None:
            bits.append(f"hotspot>={self.min_hotspot_gb:g}GB")
        for name, vals in (("carrier", self.carriers), ("network", self.networks), ("brand_type", self.brand_types)):
            if vals:
                bits.append(f"{name}=" + "|".join(vals))
        return "; ".join(bits)


def _num(s: str) -> int:
    s = s.strip().lower()
    return WORD_NUMBERS[s] if s in WORD_NUMBERS else int(s)


def parse_lines(q: str) -> list:
    """Line counts named in the question, in order: "4 lines", "family of 4", "me and my wife",
    "just me", and a second count in "with 4 lines than with 1"."""
    found = []

    def add(pos, n):
        if 1 <= n <= 12:
            found.append((pos, n))

    for m in re.finditer(NUM + r"[\s-]+(?:phone\s+)?lines?\b", q):
        add(m.start(), _num(m.group(1)))
    for m in re.finditer(r"\bfamily of " + NUM + r"\b", q):
        add(m.start(), _num(m.group(1)))
    for m in re.finditer(r"\b" + NUM + r" (?:of us|people|phones|users|members)\b", q):
        add(m.start(), _num(m.group(1)))
    for m in re.finditer(r"\b(?:me and (?:my )?" + PARTNER + r"|my " + PARTNER + r" and (?:i|me)|the two of us|both of us|a couple)\b", q):
        add(m.start(), 2)
    for m in re.finditer(r"\b(?:just me|only me|for me alone|by myself|individual plan|single line)\b", q):
        add(m.start(), 1)
    if found:  # "... with 4 lines than with 1" / "... going from 2 to 4 lines"
        for m in re.finditer(r"\bthan (?:with |for |on )?(?:just )?" + NUM + r"\b(?!\s*(?:gb|\$))", q):
            add(m.start(), _num(m.group(1)))
        for m in re.finditer(r"\bfrom " + NUM + r" to " + NUM + r"\b", q):
            add(m.start(), _num(m.group(1)))
            add(m.start() + 1, _num(m.group(2)))
    out = []
    for _, n in sorted(found):
        if n not in out:
            out.append(n)
    return out


AUTOPAY = r"auto[\s-]?pay"
AUTOPAY_OFF = (r"(?:without|w/o|no|not|never|skip|skipping|turn off|off|don'?t|do not|won'?t|wont|aren'?t|isn'?t)"
               r"(?:\s+(?:do|doing|use|using|on|have|having|set up|setting up|want|wanna|with|going to do))?\s+" + AUTOPAY)


def parse_autopay(q: str) -> bool | None:
    if re.search(AUTOPAY_OFF, q) or re.search(AUTOPAY + r"\s+(?:off|isn'?t an option|is not an option)", q):
        return False
    if re.search(AUTOPAY, q):
        return True
    return None


BUDGET = (r"(?P<word>under|less than|below|cheaper than|no more than|not more than|at most|max(?:imum)?(?: of)?|up to|"
          r"within|budget(?: is| of)?(?: around| about)?|can spend|afford)\s*\$\s?(?P<amt>\d+(?:\.\d+)?)")


def parse_budget(q: str):
    m = re.search(BUDGET, q) or re.search(r"\$\s?(?P<amt>\d+(?:\.\d+)?)\s*(?P<word>or less|or under|max|tops|or below)", q)
    if not m:
        return None, True, False
    inclusive = m.group("word") not in ("under", "less than", "below", "cheaper than")
    after = q[m.end(): m.end() + 25]
    per_line = bool(re.match(r"\s*(?:a month\s*)?(?:per|a|each|/)\s*line\b", after)) or \
        bool(re.match(r"\s*(?:/|per |a )(?:line|ln)\b", after))
    return float(m.group("amt")), inclusive, per_line


def parse_hotspot(q: str):
    m = re.search(r"(?:at least|min(?:imum)?(?: of)?|over|more than|\d+\s*\+)\s*(\d+)\s*gb\b[^.?]{0,25}?hot\s?spot", q) \
        or re.search(r"\b(\d+)\s*\+?\s*gb\+? (?:of |worth of )?(?:high[- ]speed )?hot\s?spot", q)
    if m:
        return float(m.group(1))
    # "a plan with hotspot": any high-speed hotspot at all
    if re.search(r"\b(?:with|has|have|having|includes?|including|that has|comes with) (?:a |some |any )?(?:mobile )?hot\s?spot", q):
        return ANY_HOTSPOT
    return None


ANY_HOTSPOT = 0.01  # GB; "with hotspot" and no amount
# A plain question about price, for a carrier with no plan named ("how much is Cricket for 2 lines?").
PRICE_ASK = r"\b(?:how much|cost|costs|price|prices|pricing|monthly|per month|a month|per line|bill|run me|rates?)\b"
CHEAPEST = r"\b(?:cheapest|least expensive|lowest(?: price| cost)?|best (?:price|deal)|most affordable|cheapest way|lowest bill)\b"
YEARLY = r"\b(?:a year|per year|each year|in a year|over a year|yearly|annually|annual(?! plan)|/yr|12 months)\b"
SAVINGS = r"\b(?:save|saving|savings|saves)\b"


def parse_query(question: str) -> PriceQuery:
    from .retrieve import extract_filters

    q = _norm(question)
    pq = PriceQuery(question=question)
    from .retrieve import DEVICE_PATTERN

    # Phones are priced in devices.csv and answered by search; this module prices plans only.
    pq.out_of_scope = bool(re.search(OUT_OF_SCOPE, question.lower()) or re.search(DEVICE_PATTERN, question.lower()))
    pq.plans, pq.ambiguous = find_plans(question)
    pq.lines = parse_lines(q)
    pq.autopay = parse_autopay(q)
    pq.max_price, pq.max_inclusive, pq.budget_per_line = parse_budget(q)
    pq.min_hotspot_gb = parse_hotspot(q)
    f = extract_filters(question)
    pq.carriers, pq.networks, pq.brand_types = f.carriers, f.networks, f.brand_types
    pq.cheapest = bool(re.search(CHEAPEST, q))
    pq.yearly = bool(re.search(YEARLY, q))
    pq.savings = bool(re.search(SAVINGS, q))

    if pq.out_of_scope:
        pq.intent = None
    elif pq.savings and pq.autopay is not None and len(pq.plans) == 1:
        pq.intent = "autopay_savings"
    elif len(pq.plans) >= 2:
        pq.intent = "compare"
    elif len(pq.plans) == 1 and len(pq.lines) >= 2:
        pq.intent = "line_compare"
    elif len(pq.plans) == 1:
        pq.intent = "quote"
    elif pq.ambiguous:
        pq.intent = None  # a plan name fits several plans; let search and the model sort it out
    elif pq.max_price is not None:
        pq.intent = "under_budget"
    elif pq.cheapest:
        pq.intent = "cheapest"
    elif (pq.carriers or pq.networks or pq.brand_types) and re.search(PRICE_ASK, q):
        pq.intent = "price_list"  # every plan that matches, cheapest first
    return pq


# ---------------------------------------------------------------- calculations

@dataclass
class PriceResult:
    query: PriceQuery
    intent: str
    quotes: list  # Quote objects behind the answer, in the order they are discussed
    summary: str  # plain factual sentences with every figure, for the answer model and the demo
    figures: dict = field(default_factory=dict)  # computed numbers (difference, yearly savings, ...)

    @property
    def plan_ids(self):
        out = []
        for q in self.quotes:
            if q.plan_id not in out:
                out.append(q.plan_id)
        return out

    @property
    def answer_plan_ids(self):
        """Plans the answer is about: the cheapest one for 'cheapest', every plan otherwise."""
        return self.plan_ids[:1] if self.intent == "cheapest" else self.plan_ids

    def table(self):
        return [q.as_row() for q in self.quotes]

    @property
    def date_checked(self):
        dates = sorted({q.date_checked for q in self.quotes if q.date_checked})
        return dates[-1] if dates else config.DATA_AS_OF

    def as_source_text(self):
        """The block handed to the answer model as a numbered source."""
        urls = []
        for q in self.quotes:
            if q.source_url and q.source_url not in urls:
                urls.append(q.source_url)
        lines = [self.summary,
                 "(Price calculator: exact figures worked out from the carriers' price tables.)",
                 f"Sources: {'; '.join(urls)} (checked {self.date_checked})"]
        return "\n".join(lines)


def _lines_label(n: int) -> str:
    return f"{n} line" if n == 1 else f"{n} lines"


def _ap_label(q: Quote) -> str:
    if not q.autopay_shown:
        return "listed price (no separate AutoPay price shown)"
    return "with AutoPay" if q.autopay else "without AutoPay"


def _derived(q: Quote) -> bool:
    """Was this figure worked out from the page's numbers rather than shown on it?"""
    b = q.basis
    if b == "derived":
        return True
    col = "autopay" if q.autopay else "no_autopay"
    return f"{col}_derived" in b.replace(" ", "")


def _describe(q: Quote, with_name=True) -> str:
    who = f"{q.name}: " if with_name else ""
    s = f"{who}{money(q.total)} a month for {_lines_label(q.lines)}"
    if q.lines > 1:
        s += f" ({money(q.per_line)} a line)"
    s += f", {_ap_label(q)}"
    if q.list_total is not None:
        credit = re.search(r"\$\d+(?:\.\d+)?/mo account credit", q.note)
        s += f", after the {credit.group(0) if credit else 'account credit'} (list price {money(q.list_total)})"
    else:
        if q.options > 1 and q.note:
            s += f" [{q.note}]"
        if q.range_note:
            s += f" (one price per line for {q.range_note})"
        if _derived(q):
            s += " (worked out from the page's figures)"
    return s + f"; {q.taxes}."


def _default_lines(pq: PriceQuery) -> tuple[int, str]:
    if pq.lines:
        return pq.lines[0], ""
    return 1, "No line count was given, so this is for one line. "


def _want_autopay(pq: PriceQuery) -> bool:
    return pq.autopay is not False


def _also_other_autopay(q: Quote, pq: PriceQuery) -> str:
    """When the question didn't say, show the price the other way too."""
    if pq.autopay is not None:
        other = best_quote(q.plan_id, q.lines, autopay=not pq.autopay)
        if other and other.autopay != q.autopay:
            return f" {'With' if other.autopay else 'Without'} AutoPay it would be {money(other.total)}."
        return ""
    if q.autopay:
        other = best_quote(q.plan_id, q.lines, autopay=False)
        if other and not other.autopay and other.total == q.total:
            return " Same price without AutoPay."
        if other and not other.autopay:
            return f" Without AutoPay: {money(other.total)}" + (f" ({money(other.per_line)} a line)." if q.lines > 1 else ".")
        if q.autopay_shown:
            return " No price without AutoPay is shown."
    return ""


def _no_price(pid: str, lines: int, autopay: bool) -> str:
    _, pricing = load_tables()
    counts = sorted({int(n) for n in pricing[pricing.plan_id == pid]["lines"]})
    if lines not in counts and not any(_covers(r, lines) for _, r in pricing[pricing.plan_id == pid].iterrows()):
        return f"{display_name(pid)} has no price for {_lines_label(lines)} in the data (prices shown for {', '.join(map(str, counts))} line(s))."
    return f"{display_name(pid)} shows no price {'with' if autopay else 'without'} AutoPay for {_lines_label(lines)}."


def _quote(pq: PriceQuery):
    pid = pq.plans[0]
    lines, prefix = _default_lines(pq)
    qs = quotes(pid, lines, _want_autopay(pq))
    if not qs:
        return [], prefix + _no_price(pid, lines, _want_autopay(pq)), {}
    if len(qs) == 1:
        text = prefix + _describe(qs[0]) + _also_other_autopay(qs[0], pq)
    else:
        text = prefix + f"{qs[0].name} has {len(qs)} regular prices for {_lines_label(lines)}: " + \
            " ".join(f"{money(q.total)} a month [{q.note}];" for q in qs).rstrip(";") + f". {qs[0].taxes.capitalize()}."
    figures = {"total": qs[0].total, "per_line": qs[0].per_line}
    if pq.yearly:
        def per_year(q):  # an annual plan's own yearly price, not monthly x 12 with rounding
            m = re.search(r"\$([\d,]+(?:\.\d+)?)/yr", q.note)
            return float(m.group(1).replace(",", "")) if m else round(q.total * 12, 2)
        text += " Per year: " + "; ".join(money(per_year(q)) + (f" [{q.note}]" if len(qs) > 1 else "") for q in qs) + "."
        figures["yearly"] = per_year(qs[0])
    return qs, text, figures


def _compare(pq: PriceQuery):
    lines, prefix = _default_lines(pq)
    ap = _want_autopay(pq)
    got, missing = [], []
    for pid in pq.plans:
        q = best_quote(pid, lines, ap)
        (got.append(q) if q else missing.append(_no_price(pid, lines, ap)))
    parts = [prefix + " ".join(_describe(q) for q in got)]
    for q in got:
        extra = quotes(q.plan_id, lines, ap)[1:]
        if extra:
            parts.append(f"{q.name} also has " + "; ".join(f"{money(x.total)} [{x.note}]" for x in extra) + ".")
    parts += missing
    figures = {}
    if len(got) >= 2:
        a, b = sorted(got[:2], key=lambda q: q.total)
        d = round(b.total - a.total, 2)
        figures = {"difference": d, "cheaper": a.plan_id}
        if d == 0:
            parts.append(f"Same price: both are {money(a.total)} a month.")
        else:
            parts.append(f"{a.name} is cheaper by {money(d)} a month: {money(a.total)} vs {money(b.total)} for {b.name}.")
            if lines > 1:
                parts.append(f"Per line: {money(b.per_line)} vs {money(a.per_line)}.")
            if pq.yearly:
                parts.append(f"Over a year that is {money(d * 12)}.")
                figures["yearly_difference"] = round(d * 12, 2)
    return got, " ".join(p for p in parts if p), figures


def _line_compare(pq: PriceQuery):
    pid = pq.plans[0]
    ap = _want_autopay(pq)
    got = [q for q in (best_quote(pid, n, ap) for n in pq.lines) if q]
    missing = [_no_price(pid, n, ap) for n in pq.lines if not best_quote(pid, n, ap)]
    parts = [" ".join(_describe(q) for q in got)] + missing
    figures = {}
    if len(got) >= 2:
        a, b = got[0], got[1]
        hi, lo = (a, b) if a.per_line >= b.per_line else (b, a)
        d = round(hi.per_line - lo.per_line, 2)
        figures = {"per_line_difference": d, "total_difference": round(abs(a.total - b.total), 2)}
        parts.append(f"Per line it is {money(d)} less with {_lines_label(lo.lines)} than with {_lines_label(hi.lines)} "
                     f"({money(lo.per_line)} vs {money(hi.per_line)} a line); the monthly total differs by "
                     f"{money(abs(a.total - b.total))}.")
    return got, " ".join(p for p in parts if p), figures


def _autopay_savings(pq: PriceQuery):
    pid = pq.plans[0]
    lines, prefix = _default_lines(pq)
    w, wo = best_quote(pid, lines, True), best_quote(pid, lines, False)
    if not w or not wo or not w.autopay_shown or wo.autopay:
        return [q for q in (w, wo) if q], prefix + f"{display_name(pid)} doesn't show separate prices with and without AutoPay for {_lines_label(lines)}.", {}
    m = round(wo.total - w.total, 2)
    text = (prefix + f"{w.name}, {_lines_label(lines)}: {money(wo.total)} a month without AutoPay vs {money(w.total)} with AutoPay, "
            f"so AutoPay saves {money(m)} a month, {money(m * 12)} a year. {w.taxes.capitalize()}.")
    return [w, wo], text, {"monthly_savings": m, "yearly_savings": round(m * 12, 2)}


def _carrier_fits(carrier: str, pq: PriceQuery) -> bool:
    """"Prepaid plans on Verizon" means the Verizon Prepaid brand, which is its own carrier in the data."""
    if carrier in pq.carriers:
        return True
    return "Prepaid" in pq.brand_types and any(carrier == f"{c} Prepaid" for c in pq.carriers)


def _none_match(prefix: str, pq: PriceQuery, lines: int, skipped: int) -> str:
    if skipped:
        return prefix + (f"None of the {skipped} matching plan(s) shows a price for {_lines_label(lines)} in the data "
                         f"({_scope_text(pq, lines)}).")
    return prefix + f"No plan in the data matches ({_scope_text(pq, lines)})."


def _candidates(pq: PriceQuery, lines: int):
    plans, _ = load_tables()
    out, skipped = [], 0
    for pid, row in plans.iterrows():
        if pq.carriers and not _carrier_fits(row["carrier"], pq):
            continue
        if pq.networks and row["network"] not in pq.networks:
            continue
        if pq.brand_types and row["brand_type"] not in pq.brand_types:
            continue
        if pq.min_hotspot_gb is not None:
            gb = hotspot_gb(row["hotspot"])
            if gb is None or gb < pq.min_hotspot_gb:
                continue
        q = best_quote(pid, lines, _want_autopay(pq))
        if q is None:
            skipped += 1
            continue
        out.append(q)
    return sorted(out, key=lambda q: (q.total, q.name)), skipped


def _scope_text(pq: PriceQuery, lines: int) -> str:
    bits = [f"{_lines_label(lines)}", "with AutoPay where offered" if _want_autopay(pq) else "without AutoPay"]
    if pq.carriers:
        bits.append("carriers: " + ", ".join(pq.carriers))
    if pq.networks:
        bits.append("network: " + ", ".join(pq.networks))
    if pq.brand_types:
        bits.append("type: " + ", ".join(pq.brand_types))
    if pq.min_hotspot_gb == ANY_HOTSPOT:
        bits.append("with high-speed hotspot")
    elif pq.min_hotspot_gb is not None:
        bits.append(f"at least {pq.min_hotspot_gb:g} GB of high-speed hotspot")
    return "; ".join(bits)


def _cheapest(pq: PriceQuery, top_n: int = 3):
    lines, prefix = _default_lines(pq)
    cands, skipped = _candidates(pq, lines)
    if not cands:
        return [], _none_match(prefix, pq, lines, skipped), {}
    best, rest = cands[0], cands[1:top_n]
    text = prefix + f"Cheapest ({_scope_text(pq, lines)}): " + _describe(best)
    if rest:
        text += " Next: " + "; ".join(f"{q.name} {money(q.total)}" for q in rest) + "."
    if pq.min_hotspot_gb is not None:
        text += " Hotspot that is unlimited but speed-capped from the first GB doesn't count."
    if skipped:
        text += f" {skipped} matching plan(s) show no price for {_lines_label(lines)} and are left out."
    return [best, *rest], text, {"total": best.total, "per_line": best.per_line}


def _under_budget(pq: PriceQuery):
    lines, prefix = _default_lines(pq)
    cands, skipped = _candidates(pq, lines)
    amt = pq.max_price

    def fits(q):
        v = q.per_line if pq.budget_per_line else q.total
        return v <= amt + 1e-9 if pq.max_inclusive else v < amt - 1e-9

    hits = [q for q in cands if fits(q)]
    limit = f"{'at most' if pq.max_inclusive else 'under'} {money(amt)}{' a line' if pq.budget_per_line else ' a month'}"
    if not hits:
        text = prefix + f"No plan fits {limit} ({_scope_text(pq, lines)})."
        if cands:
            text += f" The cheapest match is {_describe(cands[0])}"
        return cands[:1], text, {}
    text = prefix + f"{len(hits)} plan(s) fit {limit} ({_scope_text(pq, lines)}): " + \
        "; ".join(f"{q.name} {money(q.total)}" + (f" ({money(q.per_line)} a line)" if lines > 1 else "")
                  + (f" [{q.note}]" if q.note and not q.note.startswith(("List price", "After", "With AutoPay")) else "")
                  for q in hits) + "."
    credits = [q for q in hits if q.list_total is not None]
    if credits:
        text += " " + " ".join(f"{q.name} is after its account credit (list {money(q.list_total)})." for q in credits)
    listed = [q for q in hits if not q.autopay_shown]
    if listed and _want_autopay(pq):
        text += " " + ", ".join(q.name for q in listed) + ": listed price, no separate AutoPay price shown."
    taxes = sorted({q.taxes for q in hits})
    text += " " + ("; ".join(t.capitalize() for t in taxes) if len(taxes) > 1 else taxes[0].capitalize()) + "."
    if skipped:
        text += f" {skipped} matching plan(s) show no price for {_lines_label(lines)} and are left out."
    return hits, text, {"count": len(hits)}


def _price_list(pq: PriceQuery, top_n: int = 8):
    lines, prefix = _default_lines(pq)
    cands, skipped = _candidates(pq, lines)
    if not cands:
        return [], _none_match(prefix, pq, lines, skipped), {}
    shown = cands[:top_n]
    text = prefix + f"{len(cands)} plan(s) match ({_scope_text(pq, lines)}), cheapest first: " + \
        "; ".join(f"{q.name} {money(q.total)}" + (f" ({money(q.per_line)} a line)" if lines > 1 else "")
                  + (f" [{q.note}]" if q.note and not q.note.startswith(("List price", "After", "With AutoPay")) else "")
                  for q in shown) + "."
    if len(cands) > top_n:
        text += f" {len(cands) - top_n} more cost more."
    credits = [q for q in shown if q.list_total is not None]
    if credits:
        text += " " + " ".join(f"{q.name} is after its account credit (list {money(q.list_total)})." for q in credits)
    taxes = sorted({q.taxes for q in shown})
    text += " " + ("; ".join(t.capitalize() for t in taxes) if len(taxes) > 1 else taxes[0].capitalize()) + "."
    if skipped:
        text += f" {skipped} matching plan(s) show no price for {_lines_label(lines)} and are left out."
    return shown, text, {"count": len(cands)}


HANDLERS = {"quote": _quote, "compare": _compare, "line_compare": _line_compare,
            "autopay_savings": _autopay_savings, "cheapest": _cheapest, "under_budget": _under_budget,
            "price_list": _price_list}


def calculate(question: str, query: PriceQuery | None = None) -> PriceResult | None:
    """Answer the price part of a question from the CSVs, or None when it can't."""
    pq = query or parse_query(question)
    if pq.intent is None:
        return None
    qs, text, figures = HANDLERS[pq.intent](pq)
    if not qs:
        return PriceResult(pq, pq.intent, [], text, figures)
    return PriceResult(pq, pq.intent, qs, text, figures)
