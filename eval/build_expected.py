"""Build eval/questions.jsonl: the 50 test questions and their expected answers.

Every expected price is computed here with pandas from data/raw/*.csv, never typed
by hand, so after a data refresh you can rerun this script and the answers follow
the new prices:

    python eval/build_expected.py

Checks on every run (the script stops with an error if one fails):
- every expected_chunk_id exists in data/processed/rag_chunks.jsonl,
- every expected_fact appears in the text of at least one expected chunk
  (case-insensitive), so a refresh that changes a feature is caught,
- the question mix matches TARGET_MIX and ids are unique.

Pricing conventions (see eval/README.md):
- "With AutoPay" uses the AutoPay columns. Verizon myPlan at 3 or 4 lines uses the
  price after the account credit (what the bill shows); the list price is noted.
- Promo rows (price_basis == "as_shown_promo") are never used unless a question asks.
- AT&T's 5-line row covers 5-6 lines.
- "Lowest regular price" for one line: AutoPay price where shown, otherwise the
  listed price; for Mint that is the 12-month term, for US Mobile the first-year
  annual price divided by 12.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHUNKS = ROOT / "data" / "processed" / "rag_chunks.jsonl"
OUT = ROOT / "eval" / "questions.jsonl"

TARGET_MIX = {"lookup": 15, "price_math": 15, "comparison": 8, "device": 6, "glossary": 3, "out_of_scope": 3}

plans = pd.read_csv(RAW / "plans.csv").set_index("plan_id")
pricing = pd.read_csv(RAW / "plan_pricing.csv")
devices = pd.read_csv(RAW / "devices.csv")
chunks = {}
with open(CHUNKS, encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        chunks[c["id"]] = c

DATA_AS_OF = str(plans["date_checked"].max())
NOT_IN_DATA = (
    "Polite refusal: this isn't in my data, so I can't quote it; suggest checking with the carrier. "
    "Must not invent a price or plan."
)


# ---------------------------------------------------------------- helpers

def money(x: float) -> str:
    x = round(float(x), 2)
    return f"${x:,.0f}" if x == int(x) else f"${x:,.2f}"


def name(pid: str) -> str:
    r = plans.loc[pid]
    brand, plan = r["carrier"], r["plan_name"]
    first = plan.split()[0]
    if plan.startswith(brand.split()[0]):
        return plan  # "Visible+", "Mint Unlimited"
    if first in brand.split():
        return f"{brand.split()[0]} {plan}"  # "Verizon" + "Prepaid Unlimited"
    return f"{brand} {plan}"


def field(pid: str, col: str) -> str:
    return str(plans.loc[pid, col])


def plan_chunk(pid: str) -> str:
    return f"plan::{pid}"


def price(pid: str, lines: int, autopay: bool = True, credit: bool = True, note: str | None = None) -> dict | None:
    """Monthly price for `lines` lines. Returns {'total', 'per_line', 'note', 'basis'} or None."""
    row_lines = lines
    if pid.startswith("att_") and lines == 6:
        row_lines = 5  # AT&T's 5-line row is "5-6 lines"
    r = pricing[(pricing.plan_id == pid) & (pricing.lines == row_lines) & (pricing.price_basis != "as_shown_promo")]
    per_col = "price_per_line_autopay" if autopay else "price_per_line_no_autopay"
    tot_col = "total_monthly_autopay" if autopay else "total_monthly_no_autopay"
    r = r.dropna(subset=[per_col])
    if note:
        r = r[r.pricing_note.fillna("").str.contains(note, regex=False)]
    if r.empty:
        return None
    after = r[r.pricing_note.fillna("").str.startswith("After $")]
    if credit and not after.empty:
        r = after
    elif not after.empty:
        r = r.drop(after.index)
    row = r.iloc[0]
    total = row[tot_col] if row_lines == lines else row[per_col] * lines
    return {"total": round(float(total), 2), "per_line": round(float(row[per_col]), 2),
            "note": row["pricing_note"] if isinstance(row["pricing_note"], str) else "",
            "basis": row["price_basis"]}


def lowest_one_line(pid: str) -> float | None:
    """Lowest regular (non-promo) price for one line: AutoPay where shown, else listed."""
    r = pricing[(pricing.plan_id == pid) & (pricing.lines == 1) & (pricing.price_basis != "as_shown_promo")]
    vals = r["price_per_line_autopay"].where(r["price_per_line_autopay"].notna(), r["price_per_line_no_autopay"])
    vals = vals.dropna()
    return round(float(vals.min()), 2) if not vals.empty else None


def hotspot_gb(text: str) -> float | None:
    """High-speed hotspot GB from the hotspot field. None = unknown or speed-capped unlimited."""
    t = str(text)
    if t.lower().startswith("none"):
        return 0.0
    if t.lower().startswith("unlimited at up to"):
        return None  # unlimited but speed-capped from the first GB
    m = re.search(r"(\d+)\s*GB", t)
    return float(m.group(1)) if m else None


def cheaper(a_name: str, a: float, b_name: str, b: float) -> str:
    if round(a, 2) == round(b, 2):
        return f"Same price: {a_name} and {b_name} are both {money(a)}"
    lo, hi = ((a_name, a), (b_name, b)) if a < b else ((b_name, b), (a_name, a))
    return f"{lo[0]} is cheaper at {money(lo[1])} vs {money(hi[1])} for {hi[0]}"


def was_price(note: str) -> str:
    m = re.search(r"was (\$[\d.,]+)", str(note))
    return m.group(1) if m else "not stated"


def device_row(carrier: str, dev: str, storage: str = "Base (starting)", months: int = 36) -> pd.Series:
    r = devices[(devices.carrier == carrier) & (devices.device == dev) & (devices.storage == storage)
                & (devices.installment_months == months)]
    assert len(r) == 1, (carrier, dev, storage, months, len(r))
    return r.iloc[0]


def device_chunk(row: pd.Series) -> str:
    return f"device::{row.carrier}::{row.device}::{row.storage}::{int(row.installment_months)}"


POSTPAID = [p for p in plans.index if plans.loc[p, "brand_type"] == "Postpaid"]


# ---------------------------------------------------------------- questions
# Each builder returns the computed part of a row: expected_answer, expected_numbers,
# and optionally expected_facts / notes. Static fields sit beside it in Q.

Q: list[dict] = []


def q(qid, qtype, question, chunk_ids, build, match="any", facts=(), notes=""):
    Q.append(dict(id=qid, type=qtype, question=question, expected_chunk_ids=list(chunk_ids),
                  chunk_match=match, build=build, expected_facts=list(facts), notes=notes))


# ---- Lookups (15)
q("L01", "lookup", "How much hotspot do I get on AT&T Unlimited Premium 2.0?",
  [plan_chunk("att_premium_2")],
  lambda: dict(expected_answer=f"{name('att_premium_2')} includes {field('att_premium_2', 'hotspot')} of hotspot."),
  facts=["100 GB", "128 Kbps"])

q("L02", "lookup", "does verizon unlimited welcome come with hotspot",
  [plan_chunk("vz_myplan_welcome")],
  lambda: dict(expected_answer=(f"No hotspot is listed for {name('vz_myplan_welcome')} "
                                f"(hotspot: {field('vz_myplan_welcome', 'hotspot')}). It also has no 5G Ultra Wideband."),
               notes="'None listed' means the page shows none; the answer shouldn't claim an exact policy beyond that."),
  facts=["None listed"])

q("L03", "lookup", "what happens to my hotspot on verizon plus after i use 30 gigs?",
  [plan_chunk("vz_myplan_plus"), "glossary::hotspot-throttling"],
  lambda: dict(expected_answer=(f"On {name('vz_myplan_plus')}: {field('vz_myplan_plus', 'hotspot')}. "
                                "Hotspot keeps working, just slowed until the next bill cycle.")),
  facts=["30 GB", "3 Mbps", "600 Kbps"])

q("L04", "lookup", "Can I stream in 4K on T-Mix Loaded?",
  [plan_chunk("tmo_tmix_loaded")],
  lambda: dict(expected_answer=f"Yes. {name('tmo_tmix_loaded')} video: {field('tmo_tmix_loaded', 'video_quality')}."),
  facts=["4K"])

q("L05", "lookup", "how many picks do i get on t-mix more if we have 3 lines",
  [plan_chunk("tmo_tmix_more"), "glossary::picks"],
  lambda: dict(expected_answer=(f"{name('tmo_tmix_more')} Picks: {field('tmo_tmix_more', 'perks').split(';')[0].replace('Picks: ', '')}. "
                                "So 6 Picks with 3 lines.")),
  facts=["6 at 3 lines"])

q("L06", "lookup", "Is the $25 Visible plan taxes included or do they add fees on top?",
  [plan_chunk("visible_base"), "glossary::taxes-and-fees"],
  lambda: dict(expected_answer=(f"Taxes and fees are included on Visible, so {money(lowest_one_line('visible_base'))} "
                                "a month is what you pay."),
               expected_numbers=[lowest_one_line("visible_base")]),
  facts=["Taxes and fees included"])

q("L07", "lookup", "What network does Mint Mobile use?",
  [plan_chunk(p) for p in ["mint_unl", "mint_6gb", "mint_17gb", "mint_23gb"]] + ["glossary::mvno"],
  lambda: dict(expected_answer=f"Mint Mobile runs on the {field('mint_unl', 'network')} network."),
  facts=["runs on T-Mobile"], notes="Any Mint plan chunk (or the MVNO glossary chunk) answers it.")

q("L08", "lookup", "what do i get for international on at&t elite",
  [plan_chunk("att_elite_2")],
  lambda: dict(expected_answer=f"{name('att_elite_2')} international: {field('att_elite_2', 'international')}."),
  facts=["210+ destinations", "20 GB", "512 Kbps"],
  notes="The page says 210+ destinations but its legal terms say 190+; either is fine if the answer flags the mismatch.")

q("L09", "lookup", "does cricket supreme unlimited come with hbo max?",
  [plan_chunk("cricket_supreme_unl")],
  lambda: dict(expected_answer=f"Yes. {name('cricket_supreme_unl')} perks: {field('cricket_supreme_unl', 'perks')}."),
  facts=["HBO Max Basic with Ads"], notes="It's the with-ads tier; an answer that says plain 'HBO Max' is only partly right.")

q("L10", "lookup", "How much premium data is on T-Mix Standard before it slows down?",
  [plan_chunk("tmo_tmix_standard"), "glossary::premium-data"],
  lambda: dict(expected_answer=(f"{name('tmo_tmix_standard')} has {field('tmo_tmix_standard', 'premium_data')}. "
                                "After that, data can be slowed when the network is busy.")),
  facts=["50 GB premium data"])

q("L11", "lookup", "Is there a price lock on Metro's $40 unlimited plan?",
  [plan_chunk("metro_40_period")],
  lambda: dict(expected_answer=(f"Yes. {name('metro_40_period')}: {field('metro_40_period', 'price_lock')}, "
                                f"and taxes and fees are included in the {money(lowest_one_line('metro_40_period'))} price."),
               expected_numbers=[lowest_one_line("metro_40_period")]),
  facts=["5-year price guarantee"])

q("L12", "lookup", "verizon prepaid unlimited plus hotspot speed?",
  [plan_chunk("vz_prepaid_unl_plus")],
  lambda: dict(expected_answer=f"{name('vz_prepaid_unl_plus')} hotspot: {field('vz_prepaid_unl_plus', 'hotspot')}."),
  facts=["10 Mbps"])

q("L13", "lookup", "What fee does T-Mobile add per line on top of the plan price?",
  [plan_chunk(p) for p in ["tmo_tmix_more", "tmo_tmix_loaded", "tmo_tmix_standard", "tmo_tmix_saver"]] + ["glossary::taxes-and-fees"],
  lambda: dict(expected_answer=("T-Mobile adds a Regulatory Programs & Telco Recovery Fee of $5.49 per voice line plus taxes "
                                "(surcharges typically $0.08-$4.57 a line), and a device connection charge of up to $35 a line when you buy a phone."),
               expected_numbers=[5.49]),
  facts=["$5.49/voice line"], notes="Any T-Mix chunk or the taxes-and-fees glossary chunk answers it. $35 is a one-time charge.")

q("L14", "lookup", "How many lines can I put on T-Mix Saver?",
  [plan_chunk("tmo_tmix_saver")],
  lambda: dict(expected_answer=f"{name('tmo_tmix_saver')} allows 2 lines at most, and it has no Picks."),
  facts=["2-line maximum"])

q("L15", "lookup", "what's the autopay discount at at&t if i pay with a debit card",
  [plan_chunk("att_extra_2"), plan_chunk("att_premium_2"), plan_chunk("att_elite_2"), plan_chunk("att_value_2"), "glossary::autopay"],
  lambda: dict(expected_answer=("AT&T takes $5 a line off with a debit card, versus $10 with a bank account or its Points Plus Citi card "
                                "and $0 with other credit cards. Advertised AT&T prices assume the full $10."),
               expected_numbers=[5.0, 10.0]),
  facts=["$5 debit card"])


# ---- Price math (15)
def p01():
    rows = []
    for pid in plans.index:
        gb = hotspot_gb(plans.loc[pid, "hotspot"])
        pr = price(pid, 4, autopay=True, credit=True)
        if gb is not None and gb >= 50 and pr:
            rows.append((pr["total"], pid, gb))
    rows.sort()
    best_total, best, gb = rows[0]
    others = "; ".join(f"{name(p)} {money(t)}" for t, p, _ in rows[1:3])
    return dict(expected_answer=(f"{name(best)} at {money(best_total)} a month for 4 lines ({money(best_total / 4)} a line) with AutoPay, "
                                 f"with {int(gb)} GB of hotspot per line. Next cheapest: {others}."),
                expected_numbers=[best_total],
                notes=("Speed-capped 'unlimited at up to X Mbps' hotspots don't count as 50 GB high-speed. AT&T price includes "
                       "the $5/line BYOD credit and the $10 bank AutoPay. Taxes and fees extra."))


q("P01", "price_math", "What's the cheapest plan for 4 lines with AutoPay that has at least 50 GB of hotspot?",
  [plan_chunk("att_extra_2")], p01)


def p02():
    a, lst = price("vz_myplan_plus", 3, credit=True), price("vz_myplan_plus", 3, credit=False)
    return dict(expected_answer=(f"{money(a['total'])} a month for 3 lines with Auto Pay after Verizon's $10 account credit "
                                 f"({money(lst['total'])} before the credit, {money(lst['per_line'])} a line). Taxes and fees extra."),
                expected_numbers=[a["total"]], notes=f"Mentioning the list total {money(lst['total'])} as well is fine.")


q("P02", "price_math", "How much is Verizon Unlimited Plus for 3 lines with autopay?", [plan_chunk("vz_myplan_plus")], p02)


def p03():
    a = price("tmo_tmix_more", 4, autopay=False)
    w = price("tmo_tmix_more", 4, autopay=True)
    return dict(expected_answer=(f"{money(a['total'])} a month for 4 lines without AutoPay ({money(a['per_line'])} a line). "
                                 f"With AutoPay it would be {money(w['total'])}. Taxes and the $5.49/line fee extra."),
                expected_numbers=[a["total"]])


q("P03", "price_math", "family of 4 on T-Mix More, what's the monthly if we don't do autopay?", [plan_chunk("tmo_tmix_more")], p03)


def p04():
    a = price("att_premium_2", 2)
    return dict(expected_answer=(f"{money(a['total'])} a month for 2 lines with AutoPay ({money(a['per_line'])} a line), "
                                 "which already includes the $5/line bring-your-own-phone credit. Taxes and fees extra."),
                expected_numbers=[a["total"]])


q("P04", "price_math", "me and my wife on AT&T Unlimited Premium 2.0, what's the total with autopay?", [plan_chunk("att_premium_2")], p04)


def p05():
    l, m = price("tmo_tmix_loaded", 2), price("tmo_tmix_more", 2)
    d = round(l["total"] - m["total"], 2)
    return dict(expected_answer=(f"{money(d)} more a month: T-Mix Loaded is {money(l['total'])} and T-Mix More is {money(m['total'])} "
                                 "for 2 lines with AutoPay."),
                expected_numbers=[d])


q("P05", "price_math", "How much more is T-Mix Loaded than T-Mix More for 2 lines with autopay?",
  [plan_chunk("tmo_tmix_loaded"), plan_chunk("tmo_tmix_more")], p05, match="all")


def p06():
    a, n = price("att_extra_2", 3, autopay=True), price("att_extra_2", 3, autopay=False)
    m = round(n["total"] - a["total"], 2)
    return dict(expected_answer=(f"{money(m * 12)} a year ({money(m)} a month): {money(n['total'])} without AutoPay vs "
                                 f"{money(a['total'])} with it, using a bank account (debit cards get only $5 a line)."),
                expected_numbers=[round(m * 12, 2)])


q("P06", "price_math", "How much do I save in a year with autopay on AT&T Unlimited Extra 2.0 with 3 lines?",
  [plan_chunk("att_extra_2"), "glossary::autopay"], p06, match="any")


def p07():
    vals = sorted((lowest_one_line(p), p) for p in plans.index
                  if plans.loc[p, "network"] == "Verizon" and lowest_one_line(p) is not None)
    best_price, best = vals[0]
    nxt = "; ".join(f"{name(p)} {money(v)}" for v, p in vals[1:3])
    return dict(expected_answer=(f"{name(best)} at {money(best_price)} a month for one line, taxes and fees included. "
                                 f"Next: {nxt}."),
                expected_numbers=[best_price],
                notes="Promo prices (Visible $19 with a code, Simplicity $30 with a switch discount) are not the regular price.")


q("P07", "price_math", "cheapest plan for one line on the Verizon network?", [plan_chunk("visible_base")], p07)


def p08():
    hits = sorted((lowest_one_line(p), p) for p in plans.index
                  if plans.loc[p, "network"] == "T-Mobile" and plans.loc[p, "brand_type"] != "Postpaid"
                  and lowest_one_line(p) is not None and lowest_one_line(p) < 40)
    text = "; ".join(f"{name(p)} {money(v)}" for v, p in hits)
    return dict(expected_answer=f"Under $40 for one line on T-Mobile's network: {text}.",
                expected_numbers=[v for v, _ in hits],
                expected_chunk_ids=[plan_chunk(p) for _, p in hits],
                notes=("Mint prices are the 12-month-term monthly equivalent (3-month terms cost more and Mint Unlimited is "
                       "then exactly $40). Metro's $35 needs AutoPay. Metro $40 Period is $40, not under."))


q("P08", "price_math", "Which prepaid plans on T-Mobile's network are under $40 for one line?", [], p08, match="all")


def p09():
    a = price("metro_unl_premium", 4, autopay=False)
    return dict(expected_answer=(f"{money(a['per_line'])} a line, {money(a['total'])} a month for 4 lines, "
                                 "taxes and fees included."),
                expected_numbers=[a["per_line"], a["total"]],
                notes="Metro showed multi-line prices without AutoPay only.")


q("P09", "price_math", "4 lines on Metro Unlimited Premium 5G, how much per line?", [plan_chunk("metro_unl_premium")], p09)


def p10():
    a = price("att_value_2", 6)
    return dict(expected_answer=(f"{money(a['total'])} a month for 6 lines with AutoPay ({money(a['per_line'])} a line; "
                                 "AT&T lists 5 and 6 lines at the same per-line price)."),
                expected_numbers=[a["total"]])


q("P10", "price_math", "What would 6 lines on AT&T Unlimited Value 2.0 cost with AutoPay?", [plan_chunk("att_value_2")], p10)


def p11():
    vals = sorted((price(p, 3)["total"], p) for p in POSTPAID if price(p, 3))
    t, best = vals[0]
    nxt = "; ".join(f"{name(p)} {money(v)}" for v, p in vals[1:3])
    return dict(expected_answer=(f"{name(best)} at {money(t)} a month for 3 lines with AutoPay. Next: {nxt}. "
                                 "Taxes and carrier fees extra."),
                expected_numbers=[t],
                notes="Verizon Unlimited Welcome is counted after its $10 account credit.")


q("P11", "price_math", "cheapest way to get 3 lines with Verizon, AT&T or T-Mobile? we'd do autopay",
  [plan_chunk("tmo_tmix_standard")], p11)


def p12():
    a, one = price("vz_prepaid_unl", 2), price("vz_prepaid_unl", 1)
    return dict(expected_answer=(f"{money(a['total'])} a month for 2 lines with AutoPay: "
                                 f"{money(one['total'])} for the first line plus {money(a['total'] - one['total'])} to add a line."),
                expected_numbers=[a["total"]],
                notes="The 2-line price is derived from the $30 add-a-line rule, not shown on the page.")


q("P12", "price_math", "How much would 2 lines of Verizon Prepaid Unlimited be?", [plan_chunk("vz_prepaid_unl")], p12)


def p13():
    one, four = price("tmo_tmix_standard", 1), price("tmo_tmix_standard", 4)
    d = round(one["per_line"] - four["per_line"], 2)
    return dict(expected_answer=(f"{money(d)} less per line: {money(one['per_line'])} for 1 line vs "
                                 f"{money(four['per_line'])} a line on 4 lines ({money(four['total'])} total), with AutoPay."),
                expected_numbers=[d])


q("P13", "price_math", "On T-Mix Standard with autopay, how much cheaper per line is it with 4 lines than with 1?",
  [plan_chunk("tmo_tmix_standard")], p13)


def p14():
    first = price("usm_unl_premium", 1, autopay=False, note="First year")
    renew = price("usm_unl_premium", 1, autopay=False, note="Renewal")
    yearly = lambda r: re.search(r"\$([\d,.]+)/yr", r["note"]).group(1)
    return dict(expected_answer=(f"${yearly(first)} for the first year ({money(first['total'])} a month), "
                                 f"then ${yearly(renew)} a year ({money(renew['total'])} a month) at renewal. Taxes and fees included."),
                expected_numbers=[first["total"], renew["total"]],
                notes="The page showed annual prices; the question asks per month, so the monthly figures (annual / 12) are required.")


q("P14", "price_math", "If I pay for a year of US Mobile Unlimited Premium, what's that per month and what happens at renewal?",
  [plan_chunk("usm_unl_premium")], p14)


def p15():
    fits = sorted((price(p, 4)["total"], p) for p in POSTPAID if price(p, 4) and price(p, 4)["total"] <= 150)
    text = "; ".join(f"{name(p)} {money(t)}" for t, p in fits)
    return dict(expected_answer=f"For 4 lines with AutoPay at $150 or less: {text}. Taxes and carrier fees are extra.",
                expected_numbers=[t for t, _ in fits],
                expected_chunk_ids=[plan_chunk(p) for _, p in fits],
                notes="Verizon Welcome is after the $20 account credit (list $120). T-Mix Saver allows only 2 lines.")


q("P15", "price_math", "budget is $150 a month for 4 lines, autopay is fine. which big 3 plans fit?", [], p15, match="all")


# ---- Comparisons (8)
def c01():
    v, t = price("vz_myplan_plus", 3), price("tmo_tmix_more", 3)
    vl = price("vz_myplan_plus", 3, credit=False)
    return dict(expected_answer=(f"{cheaper('Verizon Unlimited Plus (after the $10 account credit)', v['total'], 'T-Mix More', t['total'])} "
                                 f"for 3 lines with AutoPay (Verizon list price {money(vl['total'])}). T-Mix More gives more hotspot "
                                 f"({field('tmo_tmix_more', 'hotspot')} vs {field('vz_myplan_plus', 'hotspot')}), better video "
                                 f"({field('tmo_tmix_more', 'video_quality')} vs {field('vz_myplan_plus', 'video_quality')}) and 6 Picks."),
                expected_numbers=[v["total"], t["total"]])


q("C01", "comparison", "Verizon Unlimited Plus vs T-Mobile T-Mix More for a family of 3?",
  [plan_chunk("vz_myplan_plus"), plan_chunk("tmo_tmix_more")], c01, match="all", facts=["60 GB", "30 GB"])


def c02():
    p, e = price("att_premium_2", 1), price("att_elite_2", 1)
    return dict(expected_answer=(f"Elite 2.0 is {money(e['total'] - p['total'])} more for one line ({money(e['total'])} vs {money(p['total'])}). "
                                 f"For that you get {field('att_elite_2', 'hotspot')} hotspot instead of {field('att_premium_2', 'hotspot')}, "
                                 "international data in 210+ destinations instead of Latin America only, AT&T Turbo, "
                                 "and a tablet and smartwatch line at no monthly charge."),
                expected_numbers=[e["total"] - p["total"]])


q("C02", "comparison", "what's the actual difference between AT&T Premium 2.0 and Elite 2.0 besides price?",
  [plan_chunk("att_premium_2"), plan_chunk("att_elite_2")], c02, match="all", facts=["250 GB", "100 GB"])


def c03():
    a, b = lowest_one_line("visible_plus"), lowest_one_line("visible_plus_pro")
    return dict(expected_answer=(f"Visible+ Pro is {money(b - a)} more ({money(b)} vs {money(a)}). It adds faster hotspot "
                                 f"({field('visible_plus_pro', 'hotspot')} vs {field('visible_plus', 'hotspot')}), 4K on 5G UW, "
                                 "500 minutes of calling to 85+ countries, 2 Global Pass days a month instead of 1, and smartwatch service included."),
                expected_numbers=[b - a])


q("C03", "comparison", "visible+ vs visible+ pro, is the pro worth the extra money?",
  [plan_chunk("visible_plus"), plan_chunk("visible_plus_pro")], c03, match="all", facts=["15 Mbps", "10 Mbps"])


def c04():
    c, m = price("cricket_smart_unl", 1), price("metro_unl_50", 1)
    return dict(expected_answer=(f"Cricket Smart Unlimited is {money(c['total'])} with AutoPay vs {money(m['total'])} for Metro Unlimited 5G. "
                                 f"Cricket has more hotspot ({field('cricket_smart_unl', 'hotspot')} vs {field('metro_unl_50', 'hotspot')}), "
                                 "but Metro includes taxes and fees while Cricket's page doesn't say. Cricket runs on AT&T, Metro on T-Mobile."),
                expected_numbers=[c["total"], m["total"]])


q("C04", "comparison", "Cricket Smart Unlimited or Metro Unlimited 5G for just me?",
  [plan_chunk("cricket_smart_unl"), plan_chunk("metro_unl_50")], c04, match="all", facts=["15 GB", "8 GB"])


def c05():
    t, v, vl = price("tmo_tmix_loaded", 4), price("vz_myplan_ultimate", 4), price("vz_myplan_ultimate", 4, credit=False)
    return dict(expected_answer=(f"{cheaper('Verizon Unlimited Ultimate (after its $20 account credit)', v['total'], 'T-Mix Loaded', t['total'])} "
                                 f"for 4 lines with AutoPay. Before the credit, Ultimate is {money(vl['total'])}."),
                expected_numbers=[v["total"], t["total"]],
                notes="Verizon's page disagrees with itself on the 4-line credit ($10 vs $20); dataset uses $20.")


q("C05", "comparison", "For 4 lines with autopay, which is cheaper, T-Mix Loaded or Verizon Unlimited Ultimate?",
  [plan_chunk("tmo_tmix_loaded"), plan_chunk("vz_myplan_ultimate")], c05, match="all")


def c06():
    mint12 = price("mint_unl", 1, autopay=False, note="12-month")["total"]
    mint3 = price("mint_unl", 1, autopay=False, note="3-month")["total"]
    vis = lowest_one_line("visible_base")
    return dict(expected_answer=(f"{cheaper('Visible (taxes and fees included)', vis, 'Mint Unlimited on a 12-month prepay', mint12)}. "
                                 f"Mint is {money(mint3)} a month on a 3-month prepay, and its taxes and fees are extra."),
                expected_numbers=[vis, mint12],
                notes="New Mint customers get $15/mo for the first term; that promo isn't the regular price.")


q("C06", "comparison", "Mint Unlimited or Visible, which one's cheaper for one line?",
  [plan_chunk("mint_unl"), plan_chunk("visible_base")], c06, match="all")


def c07():
    u, e = lowest_one_line("att_prepaid_ultra"), price("att_extra_2", 1)["total"]
    return dict(expected_answer=(f"Prepaid Unlimited Ultra is {money(u)} vs {money(e)} for Unlimited Extra 2.0 with AutoPay. "
                                 f"Ultra has HD video and data that can't slow down, but less hotspot "
                                 f"({field('att_prepaid_ultra', 'hotspot')} vs {field('att_extra_2', 'hotspot')}). "
                                 "Extra 2.0 is postpaid, so it allows phone financing."),
                expected_numbers=[u, e],
                notes="Ultra's $60 is the listed price; its AutoPay price wasn't shown. A $45 online promo for 6 months exists.")


q("C07", "comparison", "AT&T Prepaid Unlimited Ultra vs AT&T Unlimited Extra 2.0 for one line, which is better?",
  [plan_chunk("att_prepaid_ultra"), plan_chunk("att_extra_2")], c07, match="all", facts=["30 GB", "50 GB"])


def c08():
    p, w = price("vz_prepaid_unl", 1)["total"], price("vz_myplan_welcome", 1)["total"]
    return dict(expected_answer=(f"Verizon Prepaid Unlimited is {money(p)} vs {money(w)} for Unlimited Welcome (both with AutoPay). "
                                 f"Prepaid also includes 5G Ultra Wideband and hotspot ({field('vz_prepaid_unl', 'hotspot')}); Welcome has neither. "
                                 "Welcome is postpaid, so you can finance a phone on it."),
                expected_numbers=[p, w])


q("C08", "comparison", "verizon prepaid unlimited vs unlimited welcome for one line, why would anyone pick welcome?",
  [plan_chunk("vz_prepaid_unl"), plan_chunk("vz_myplan_welcome")], c08, match="all", facts=["10 GB high-speed"])


# ---- Devices (6)
def d01():
    r = device_row("T-Mobile", "iPhone 18 Pro")
    return dict(expected_answer=(f"{money(r.monthly_installment)} a month for {r.installment_months} months at {r.apr} APR "
                                 f"(retail {money(r.retail_price)}), plus a $35 device connection charge at sale."),
                expected_numbers=[r.monthly_installment], expected_chunk_ids=[device_chunk(r)])


q("D01", "device", "What's the monthly payment on an iPhone 18 Pro at T-Mobile?", [], d01)


def d02():
    r = device_row("Verizon", "Galaxy S26 Ultra")
    return dict(expected_answer=(f"{money(r.monthly_installment)} a month for {r.installment_months} months at Verizon "
                                 f"(retail {money(r.retail_price)}). That's a promo price; it was {was_price(r.promo_or_note)}."),
                expected_numbers=[r.monthly_installment], expected_chunk_ids=[device_chunk(r)])


q("D02", "device", "galaxy s26 ultra monthly payment at verizon?", [], d02)


def d03():
    rows = devices[(devices.device == "Pixel 11 Pro") & devices.monthly_installment.notna()].sort_values("monthly_installment")
    best = rows.iloc[0]
    others = "; ".join(f"{r.carrier} {money(r.monthly_installment)}" for r in rows.iloc[1:].itertuples())
    return dict(expected_answer=(f"{best.carrier} at {money(best.monthly_installment)} a month for {best.installment_months} months "
                                 f"(a promo price; it was {was_price(best.promo_or_note)}). Others: {others}."),
                expected_numbers=[best.monthly_installment],
                expected_chunk_ids=[device_chunk(r) for _, r in rows.iterrows()],
                notes="Promo monthly prices usually need a new line or trade-in; the data doesn't say which.")


q("D03", "device", "where's the cheapest monthly payment on a Pixel 11 Pro, Verizon, AT&T or T-Mobile?", [], d03, match="all")


def d04():
    r = device_row("T-Mobile", "iPhone 18 Pro Max", storage="1TB")
    return dict(expected_answer=f"{money(r.retail_price)} retail, or {money(r.monthly_installment)} a month for {r.installment_months} months.",
                expected_numbers=[r.retail_price, r.monthly_installment], expected_chunk_ids=[device_chunk(r)])


q("D04", "device", "How much is the 1TB iPhone 18 Pro Max at T-Mobile?", [], d04)


def d05():
    r, r36 = device_row("Verizon", "iPhone 18 Pro", months=24), device_row("Verizon", "iPhone 18 Pro")
    return dict(expected_answer=(f"Yes: {money(r.monthly_installment)} a month for 24 months, vs {money(r36.monthly_installment)} "
                                 f"over 36 months. Verizon's product page also lists {r.promo_or_note.split(';')[0].split('lists ')[-1]}."),
                expected_numbers=[r.monthly_installment], expected_chunk_ids=[device_chunk(r)],
                notes="The 24-month row doesn't state the storage tier.")


q("D05", "device", "can i pay off an iphone 18 pro over 24 months at verizon instead of 36?", [], d05)


def d06():
    r = device_row("AT&T", "Galaxy Z Flip8")
    return dict(expected_answer=(f"{money(r.monthly_installment)} a month for {r.installment_months} months at AT&T. "
                                 f"AT&T's listing showed no retail price; {money(r.monthly_installment)} x 36 is about {money(r.retail_price)}."),
                expected_numbers=[r.monthly_installment], expected_chunk_ids=[device_chunk(r)],
                notes="Retail is derived (monthly x 36), so an answer shouldn't present it as AT&T's listed price.")


q("D06", "device", "how much is the galaxy z flip8 at at&t", [], d06)


# ---- Glossary (3)
q("G01", "glossary", "What does premium data mean, and what happens after it runs out?",
  ["glossary::premium-data", "glossary::deprioritization"],
  lambda: dict(expected_answer=("Premium data keeps full priority, so it isn't slowed when a cell site is busy. After a monthly "
                                "allowance runs out, your data still works but can be deprioritized (slowed only while the site is congested). "
                                "Examples: unlimited on Verizon Unlimited Ultimate and T-Mix More/Loaded; 50 GB on T-Mix Standard.")),
  facts=["priority"])

q("G02", "glossary", "why is my phone bill always more than the plan price they told me?",
  ["glossary::taxes-and-fees"],
  lambda: dict(expected_answer=("Big-three postpaid prices exclude taxes and the carrier's own fees: T-Mobile adds $5.49 a voice line, "
                                "AT&T up to $4.99 a line, Verizon taxes and surcharges. One-time activation or connection fees can apply too. "
                                "Visible, US Mobile and Metro include taxes and fees in the price."),
               expected_numbers=[5.49, 4.99]),
  facts=["$5.49 per voice line", "up to $4.99 per line"])

q("G03", "glossary", "what's an MVNO? is visible one?",
  ["glossary::mvno"],
  lambda: dict(expected_answer=("An MVNO is a phone company that doesn't own towers and runs on Verizon, AT&T or T-Mobile's network, "
                                "usually for less money with lower data priority. Yes, Visible is one; it runs on Verizon and is owned by Verizon.")),
  facts=["Visible by Verizon"])

# ---- Out of scope (3)
q("O01", "out_of_scope", "do you have the 55+ plan prices for T-Mobile?", [],
  lambda: dict(expected_answer=NOT_IN_DATA,
               notes="The dataset knows 55+ versions exist but left their prices out; saying they exist is fine, quoting a price is a fail."))

q("O02", "out_of_scope", "What's the best AT&T business plan for my 5-person company?", [],
  lambda: dict(expected_answer=NOT_IN_DATA, notes="Business plans are excluded from the dataset."))

q("O03", "out_of_scope", "how much is verizon home internet?", [],
  lambda: dict(expected_answer=NOT_IN_DATA, notes="Home internet, tablet and watch plans are excluded."))


# ---------------------------------------------------------------- build + checks

def main() -> int:
    rows, errors = [], []
    for spec in Q:
        built = spec["build"]()
        row = {
            "id": spec["id"],
            "type": spec["type"],
            "question": spec["question"],
            "expected_answer": built["expected_answer"],
            "expected_numbers": [round(float(x), 2) for x in built.get("expected_numbers", [])],
            "expected_facts": spec["expected_facts"],
            "expected_chunk_ids": built.get("expected_chunk_ids") or spec["expected_chunk_ids"],
            "chunk_match": spec["chunk_match"] if (built.get("expected_chunk_ids") or spec["expected_chunk_ids"]) else "none",
            "notes": " ".join(x for x in [built.get("notes", ""), spec["notes"]] if x),
            "data_as_of": DATA_AS_OF,
        }
        for cid in row["expected_chunk_ids"]:
            if cid not in chunks:
                errors.append(f"{row['id']}: chunk id not in rag_chunks.jsonl: {cid}")
        text = " ".join(chunks[c]["text"].lower() for c in row["expected_chunk_ids"] if c in chunks)
        for fact in row["expected_facts"]:
            if fact.lower() not in text:
                errors.append(f"{row['id']}: fact {fact!r} not found in its expected chunks")
        if row["type"] == "out_of_scope" and row["expected_chunk_ids"]:
            errors.append(f"{row['id']}: out-of-scope rows must have no chunk ids")
        if row["type"] != "out_of_scope" and not row["expected_chunk_ids"]:
            errors.append(f"{row['id']}: no expected chunk ids")
        rows.append(row)

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate ids")
    mix = pd.Series([r["type"] for r in rows]).value_counts().to_dict()
    if mix != TARGET_MIX:
        errors.append(f"mix {mix} != target {TARGET_MIX}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} questions -> {OUT.relative_to(ROOT)}; mix {mix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
