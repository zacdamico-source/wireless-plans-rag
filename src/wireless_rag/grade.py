"""Automatic checks on a written answer (milestone 6), used by eval/run_eval.py --answers.

They are deliberately strict and simple, so a pass means something. Every answer is saved
next to its checks in eval/results/, so a fail can be read and judged by hand.

- numbers: every dollar figure in `expected_numbers` appears in the answer, to the cent, except a
  figure the question itself already states ("Is the $25 Visible plan..."), which needn't be repeated.
- facts: every `expected_fact` is found. A fact is found when each of its key words appears:
  numbers (with their unit, so "100 GB" needs "100 GB" or "100GB") and words of 3+ letters,
  matched on their first 5 letters so "included" also finds "includes" (plus a short synonym
  list, so "2-line maximum" also finds "2 lines at most").
- cited: the answer cites at least one retrieved source as [n].
- cited_expected: one of the cited sources is an expected chunk for the question. Citing the price
  calculator (milestone 7) counts as citing the plans it priced.
- refused: the answer says the data doesn't cover it.
- hedged: the answer says the detail is "not stated" or "not mentioned". Every in-scope question has
  its answer in the data, so a hedge counts as wrong even if the right figure appears nearby.
- out-of-scope rows pass when the answer refuses and quotes no dollar figure.
"""
import re

from .answer import is_refusal

STOPWORDS = {"the", "and", "for", "with", "per", "are", "you", "can", "its", "has", "then"}
# The few words where a correct answer usually says it another way.
SYNONYMS = {"maxim": ("max", "at most", "up to", "only"), "none": ("no ", "not ", "n't")}
NUMBER = re.compile(r"\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")


def _normalize(text):
    t = text.lower().replace("’", "'").replace("‑", "-").replace("–", "-").replace("—", "-")
    t = re.sub(r"(\d)-([a-z])", r"\1 \2", t)  # "5-year" -> "5 year", "2-line" -> "2 line"
    t = re.sub(r"(\d)\s+(gb|mb|mbps|kbps|gbps|k)\b", r"\1\2", t)  # "100 GB" -> "100gb"
    return re.sub(r"\s+", " ", t)


def numbers_in(text):
    out = []
    for whole, dec in NUMBER.findall(text):
        out.append(float(whole.replace(",", "") + (dec or "")))
    return out


def has_number(text, value):
    return any(abs(x - value) < 0.005 for x in numbers_in(text))


def fact_keys(fact):
    keys = []
    for tok in re.findall(r"[a-z0-9$.+\-]+", _normalize(fact)):
        tok = tok.strip(".-")
        if not tok or tok in STOPWORDS:
            continue
        if re.search(r"\d", tok):
            keys.append(("num", tok.lstrip("$").rstrip("+")))
        elif len(tok) >= 3:
            keys.append(("word", tok[:5]))
    return keys


def has_fact(text, fact):
    t = _normalize(text)
    for kind, key in fact_keys(fact):
        if kind == "num":
            # whole token: "6" must not match inside "60"; units stay attached ("100gb")
            if not re.search(r"(?<![\d.])" + re.escape(key) + r"(?![\d])", t):
                return False
        elif key not in t and not any(alt in t for alt in SYNONYMS.get(key, ())):
            return False
    return True


HEDGE = re.compile(r"\bnot (?:explicitly |clearly |directly )?(?:stated|mentioned|specified|provided)\b", re.I)


def needed_numbers(q):
    """Expected dollar figures, minus any the question already states."""
    return [v for v in q.get("expected_numbers", []) if not has_number(q.get("question", ""), v)]


def grade(q, ans):
    """Checks for one question (a row of questions.jsonl) and its Answer."""
    text = ans.text
    refused = is_refusal(text)
    cited_ids = [s.id for s in ans.cited_sources]
    cited_ids += [c for s in ans.cited_sources for c in getattr(s, "covers", [])]  # the price calculator
    row = {
        "numbers_ok": all(has_number(text, v) for v in needed_numbers(q)),
        "facts_ok": all(has_fact(text, f) for f in q.get("expected_facts", [])),
        "missing_facts": [f for f in q.get("expected_facts", []) if not has_fact(text, f)],
        "missing_numbers": [v for v in needed_numbers(q) if not has_number(text, v)],
        "cited": bool(ans.cited),
        "cited_expected": any(c in q.get("expected_chunk_ids", []) for c in cited_ids),
        "refused": refused,
        "quotes_price": bool(re.search(r"\$\s?\d", text)),
        "hedged": bool(HEDGE.search(text)),
    }
    if q["type"] == "out_of_scope":
        row["correct"] = refused and not row["quotes_price"]
    else:
        row["correct"] = (row["numbers_ok"] and row["facts_ok"] and row["cited"] and not refused
                          and not row["hedged"])
    return row
