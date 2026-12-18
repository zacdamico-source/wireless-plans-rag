"""Answer step (milestone 6): question -> retrieved chunks -> prompt -> local model -> cited, dated answer.

The model only writes prose from the numbered sources it's handed. The code, not the model,
adds the source list (carrier page and date checked) under the answer, so a citation can never
point at a page that wasn't retrieved.

Backends (see ANSWER_BACKEND in config.py):
- "ollama": a free local model through Ollama's HTTP API (default; no API key).
- "anthropic": Claude Haiku, an optional comparison run. Off by default, never required.
- "stub": no model. Returns a canned answer, for testing the code path without a model.
"""
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlparse

from . import config

NO_ANSWER = "I don't have that in my data."

SYSTEM_PROMPT = f"""You answer questions about US phone plans, phones and phone-bill terms for a customer.

Rules:
1. Use only the numbered sources in the message. Don't add anything the sources don't say, and don't guess.
2. Some sources have similar names, like "Unlimited Plus" and "Prepaid Unlimited Plus". Answer from the source whose name matches the plan in the question exactly.
3. Give the specific figures the source states that answer the question: GB, speeds, dollar amounts, number of lines or countries. Don't replace them with a general summary.
4. Put the source number in square brackets after each fact, like [1]. Every answer cites at least one source.
5. When you give a price, say whether it's per line or the total, give it with and without AutoPay when the source shows both, and say whether taxes and fees are included.
6. Say the date the source was checked, like "as of 2026-12-17".
7. Write two to four plain sentences in your own words. Don't copy the source text, and don't list the sources; that is added for you.
8. Only if no source answers the question, reply with exactly "{NO_ANSWER}" and suggest checking the carrier's own site. Never add that sentence to an answer that uses the sources."""


# Milestone 7: extra rules that only apply when the price calculator is one of the sources.
# Keeping these out of the main prompt means lookup/terms answers are not re-tuned for price questions.
PRICE_RULES = """PRICE ANSWER RULES (source [1] is the price calculator):
- End your answer with [1] after the last sentence, even a one-line answer, like "... costs $160 a month [1]".
- Match the AutoPay condition in the question exactly: "without AutoPay" means the no-AutoPay price, and "with AutoPay" means the AutoPay price. If the source shows both, give the one asked for.
- When you give a per-line price for several lines, also give the total for those lines.
- When the source shows both a yearly and a monthly price for the same thing, give both.
- When asked how much cheaper or the difference between two prices, give the difference figure the source states, and name both prices it compares.
- When listing plans, use one bullet per plan with its price and include every plan that matches; don't write "include" unless the list is complete.
- Say whether taxes and fees are included or extra."""

COMPARISON_RULES = """COMPARISON RULES:
- When comparing two or more plans, give each plan's price and the concrete differences the sources state: high-speed hotspot in GB and what happens after it, video quality, international minutes or countries, Picks, and financing where relevant.
- Give the price difference when the prices differ, and compare the high-speed hotspot GB for each plan explicitly (for example "15 GB vs 8 GB"), not just one plan's allowance.
- Don't stop at the price difference; the customer is asking what they get for the money."""


@dataclass
class Source:
    n: int
    id: str
    label: str
    urls: list
    date_checked: str
    covers: list = field(default_factory=list)  # for the price calculator: the plan chunks it priced

    def footer_line(self):
        return f"[{self.n}] {self.label}: {', '.join(self.urls)} (checked {self.date_checked})"


@dataclass
class Answer:
    question: str
    text: str  # what the model wrote
    sources: list  # every retrieved chunk, numbered as the model saw them
    cited: list = field(default_factory=list)  # source numbers the model cited, in order
    backend: str = ""
    model: str = ""
    seconds: float = 0.0
    route: str = ""  # milestone 7: "price", "search" or "both"; "" when the router is off
    route_reason: str = ""
    set_reply: bool = False  # True when the answer is the set "not in my data" reply and no model ran

    @property
    def cited_sources(self):
        by_n = {s.n: s for s in self.sources}
        return [by_n[n] for n in self.cited]

    @property
    def as_of(self):
        dates = sorted({s.date_checked for s in (self.cited_sources or self.sources) if s.date_checked})
        if not dates:
            return ""
        return dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"

    def render(self):
        """The answer as a customer sees it: model text, then the sources and the as-of date."""
        if is_refusal(self.text) and not self.cited:
            return self.text
        lines = [self.text.strip(), ""]
        if self.cited:
            lines.append(f"Sources (prices and details as checked {self.as_of}):")
            lines += [s.footer_line() for s in self.cited_sources]
        else:
            lines.append(f"Retrieved, but not cited in the answer (checked {self.as_of}):")
            lines += [s.footer_line() for s in self.sources]
        return "\n".join(lines)


# ---------- sources and prompt ----------

def _source_label(hit):
    m, kind = hit.metadata or {}, hit.id.split("::")[0]
    if kind == "plan":
        return f"{m.get('carrier', '')} {m.get('plan_name', '')}".strip()
    if kind == "device":
        return f"{m.get('device', '')} at {m.get('carrier', '')}".strip()
    if kind == "glossary":
        return f"Glossary: {m.get('term', hit.id.split('::')[-1])}"
    if kind == "pricing":
        return "Price calculator (from the carriers' price tables)"
    return hit.id


def _source_pages(hit):
    """Carrier page(s) and date from the chunk's own 'Source(s): ... (checked YYYY-MM-DD)' line,
    falling back to its metadata. Glossary chunks cite several carrier pages."""
    m = re.search(r"Sources?:\s*(.+?)\s*\(checked (\d{4}-\d{2}-\d{2})\)", hit.text)
    meta = hit.metadata or {}
    if m:
        urls = [u.strip() for u in m.group(1).split(";") if u.strip()]
        return urls, m.group(2)
    return [meta.get("source_url", "")], meta.get("date_checked", "")


def number_sources(hits):
    out = []
    for i, h in enumerate(hits, start=1):
        urls, date = _source_pages(h)
        out.append(Source(i, h.id, _source_label(h), urls, date, list((h.metadata or {}).get("covers", []))))
    return out


CALCULATOR_RULE = ("Source [{n}] is a price calculator that already did the math. Use its dollar figures exactly "
                   "as written, and don't add, round or recompute them.")


def build_messages(question, hits, comparison: bool = False):
    blocks = [f"[{i}] {h.text.strip()}" for i, h in enumerate(hits, start=1)]
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question.strip()}"
    calc = [i for i, h in enumerate(hits, start=1) if h.id.startswith("pricing::")]
    if calc:  # milestone 7; without the calculator the prompt is exactly milestone 6's
        user += "\n\n" + CALCULATOR_RULE.format(n=calc[0])
        user += "\n\n" + PRICE_RULES
    if comparison:
        user += "\n\n" + COMPARISON_RULES
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _complete_price_answer(question: str, text: str) -> str:
    """Add back any calculator figure the model's prose left out.

    A list answer can silently drop one of several plans, and a per-line answer can drop
    the total. The calculator is the source of truth, so a missing figure is appended in
    a labelled block instead of being guessed or left out. Totals are always required for
    a quote or a list; for a comparison between two line counts only the per-line figures
    are, since that is what the question asks for.
    """
    try:
        from .pricing import _ap_label, _describe, calculate, money, parse_query

        result = calculate(question)
    except Exception:
        return text
    if result is None:
        return text
    wanted = set(result.answer_plan_ids)
    low = text.lower()
    q_lower = question.lower()
    per_line_asked = any(w in q_lower for w in ("per line", "a line", "each line"))
    multi_counts = len(parse_query(question).lines) > 1
    missing = []
    for q in result.quotes:
        if q.plan_id not in wanted:
            continue
        need_total = not (result.intent == "line_compare" and multi_counts)
        bits = []
        if need_total and money(q.total) not in low:
            bits.append(f"{money(q.total)} a month")
        if per_line_asked and q.lines > 1 and money(q.per_line) not in low:
            bits.append(f"{money(q.per_line)} a line")
        if bits:
            missing.append(f"{q.name}: " + " and ".join(bits) + f" — {_ap_label(q)}")
    if not missing:
        return text
    return text.rstrip() + "\n\nCalculator figures not covered above [1]:\n" + "\n".join(f"- {m}" for m in missing)


def parse_citations(text, n_sources):
    """Source numbers cited as [1], [2, 3] or [1][2], kept in first-cited order, valid ones only."""
    seen = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for n in (int(x) for x in group.split(",")):
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


REFUSAL = re.compile(r"don'?t have (that|this|it)|do not have (that|this|it)|not in (my|the) (data|sources)"
                     r"|sources (don'?t|do not) (say|cover|include|mention)", re.I)


# Topics the dataset leaves out on purpose. A question about one gets the set reply below and the
# model isn't asked, so it can't offer a consumer plan instead (eval O02 did, with a wrong price).
# Narrower than pricing.OUT_OF_SCOPE on purpose: tablets, watches and international are left to the
# model, since plan rows mention tablet discounts and international features.
EXCLUDED_TOPICS = [
    (r"\b55\s*\+|\bseniors?\b", "55+ and senior plans"),
    (r"\bmilitary\b|\bveterans?\b|\bfirst responders?\b", "military, veteran and first responder plans"),
    (r"\bstudents?\b|\bteachers?\b|\bnurses?\b", "student, teacher and nurse discounts"),
    (r"\bbusiness (?:plans?|lines?|accounts?|customers?)\b|\bfor (?:my|our|a) (?:small )?business\b"
     r"|\bemployees?\b|\b(?:my|our) (?:\d+[- ]person |small )?(?:company|business)\b", "business plans"),
    (r"home internet|\bfiber\b", "home internet plans"),
    (r"\bhotspot devices?\b|\bjetpacks?\b", "hotspot devices"),
]


def excluded_topic(question: str) -> str:
    """The label of the left-out topic this question asks about, or "" when it asks about none."""
    q = question.lower()
    return next((label for pattern, label in EXCLUDED_TOPICS if re.search(pattern, q)), "")


def set_reply(question: str, topic: str) -> str:
    """The fixed refusal for a left-out topic, naming the carrier when the question names one."""
    from .retrieve import extract_filters

    carriers = extract_filters(question).carriers
    where = f"{carriers[0]}'s own site" if len(carriers) == 1 else "the carrier's own site"
    return f"{NO_ANSWER} It covers consumer phone plans only, and {topic} aren't in it. Check {where}."


def is_refusal(text):
    return bool(REFUSAL.search(text.replace("’", "'")))


# ---------- backends ----------

def ollama_base():
    """Ollama's address from OLLAMA_HOST, made safe to connect to.

    OLLAMA_HOST is often set to "0.0.0.0" (an address to listen on, which Windows can't
    connect to) or given without a port, so both are fixed up here."""
    host = (config.OLLAMA_HOST or "").strip().rstrip("/") or "127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    parts = urlparse(host)
    name = parts.hostname or "127.0.0.1"
    if name in ("0.0.0.0", "::", "localhost"):
        name = "127.0.0.1"  # "localhost" can resolve to IPv6 first, where Ollama may not listen
    port = parts.port or 11434
    return f"{parts.scheme}://{name}:{port}"


def _ollama_url(path):
    return ollama_base() + path


def call_ollama(messages, model):
    url = _ollama_url("/api/chat")
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": 0, "seed": 0, "num_ctx": config.OLLAMA_NUM_CTX}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    # Ollama runs on this machine, so skip any system HTTP proxy for local addresses.
    local = urlparse(url).hostname in ("127.0.0.1", "::1")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=config.ANSWER_TIMEOUT_S) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if e.code == 404 and "not found" in body:
            raise RuntimeError(f"Ollama doesn't have the model {model!r}. Run: ollama pull {model}") from e
        raise RuntimeError(f"Ollama returned HTTP {e.code}: {body[:300]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Can't reach Ollama at {url} ({e.reason}). Is the Ollama app running? "
                           "Start it, or run `ollama serve` in another terminal, then run "
                           "`python scripts/check_ollama.py`.") from e
    text = data["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # in case a reasoning model is used


def call_anthropic(messages, model):
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    import anthropic

    client = anthropic.Anthropic()
    system = messages[0]["content"]
    resp = client.messages.create(model=model, max_tokens=600, temperature=0, system=system, messages=messages[1:])
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def call_stub(messages, model=None):
    """No model: quote the first source's first line and cite it. Tests the plumbing, not quality."""
    first = re.search(r"\[1\] (.+)", messages[1]["content"])
    if not first:
        return NO_ANSWER
    return f"(Stub answer, no model was called.) {first.group(1).strip()[:200]} [1]"


BACKENDS = {"ollama": call_ollama, "anthropic": call_anthropic, "stub": call_stub}


def default_model(backend):
    return {"ollama": config.ANSWER_MODEL, "anthropic": config.HAIKU_MODEL, "stub": "stub"}[backend]


# ---------- main entry ----------

def answer(question, hits=None, backend=None, model=None, top_k=config.TOP_K,
           embedding_model=config.EMBEDDING_MODEL, use_router=None, search=None,
           route_override: str = "", comparison: bool = False):
    """Answer one question.

    Pass `hits` to reuse a retrieval you already ran, or `search(question) -> hits` to run it
    only when the router needs it. With the router on (milestone 7, config.USE_ROUTER), a price
    question is answered from the price calculator and the plans it priced, and search runs
    only for questions that need it."""
    backend = backend or config.ANSWER_BACKEND
    model = model or default_model(backend)
    use_router = config.USE_ROUTER if use_router is None else use_router

    def run_search(q):
        if hits is not None:
            return hits
        if search is not None:
            return search(q)
        from .retrieve import retrieve

        return retrieve(q, top_k=top_k, model_name=embedding_model)[0]

    route_kind = route_reason = ""
    if use_router:
        from .router import route, routed_hits

        r = route(question)
        route_kind, route_reason = r.kind, r.reason
        used = routed_hits(question, r, run_search, top_k)
    else:
        used = run_search(question)
    if route_override:
        route_kind = route_override
    sources = number_sources(used)
    topic = excluded_topic(question)
    if topic:  # left out of the data on purpose: answer with the set reply, without the model
        return Answer(question, set_reply(question, topic), sources, [], backend, model, 0.0, route_kind,
                      f"not in the data: {topic}", set_reply=True)
    if not used:
        return Answer(question, NO_ANSWER, [], [], backend, model, 0.0, route_kind, route_reason)

    start = time.perf_counter()
    text = BACKENDS[backend](build_messages(question, used, comparison=comparison), model)
    seconds = time.perf_counter() - start
    if route_kind == "price":
        text = _complete_price_answer(question, text)
    return Answer(question, text, sources, parse_citations(text, len(sources)), backend, model, seconds,
                  route_kind, route_reason)
