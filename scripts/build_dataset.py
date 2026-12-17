"""Build the wireless plans + devices dataset for a RAG project.

All figures were read from carriers' own public pages (stored copies served
by the fetch tool, dated Oct-Dec 2026) on 2026-12-17. Where a page did not
show a number, the field is left blank and the gap is described in
`unverified_or_gaps`. Derived numbers are marked in `price_basis`.

Usage (from the repo root):
    python scripts/build_dataset.py            # writes into ./data
    python scripts/build_dataset.py OUT_ROOT   # writes into OUT_ROOT/raw and OUT_ROOT/processed

CSVs go to <root>/raw and rag_chunks.jsonl goes to <root>/processed.
"""
import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "data")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
PROCESSED_DIR = os.path.join(DATA_ROOT, "processed")
CHECKED = "2026-12-17"

# --------------------------------------------------------------------------
# Plans
# --------------------------------------------------------------------------
SRC = {
    "vz_myplan": ("https://www.verizon.com/plans/unlimited/myplan", "2026-12-16"),
    "vz_unl": ("https://www.verizon.com/plans/unlimited/", "2026-12-16"),
    "vz_simp_faq": ("https://www.verizon.com/support/verizon-simplicity-faqs/", "2026-12-16"),
    "vz_prepaid_news": ("https://www.verizon.com/about/news/verizon-prepaid-unlimited-value-plan-refreshed-lineup", "2026-12-16"),
    "tmo_plans": ("https://www.t-mobile.com/cell-phone-plans", "2026-12-17"),
    "att_unl": ("https://att.com/unlimited", "2026-12-17"),
    "att_prepaid": ("https://www.att.com/prepaid/plans/", "2026-12-16"),
    "visible": ("https://www.visible.com/plans", "2026-12-17"),
    "mint": ("https://www.mintmobile.com/plans/", "2026-12-16"),
    "usm": ("https://www.usmobile.com/get-started-unlimited?plan=10+GB+Plan", "2026-12-17"),
    "cricket": ("https://www.cricketwireless.com/cell-phone-plans/all-plans", "2026-12-16"),
    "metro": ("https://www.metrobyt-mobile.com/phone-plans", "2026-12-17"),
}

PLAN_FIELDS = [
    "plan_id", "carrier", "brand_type", "network", "plan_name", "category",
    "starting_price_1_line_autopay", "autopay_discount", "autopay_conditions",
    "premium_data", "hotspot", "video_quality", "international",
    "perks", "price_lock", "taxes_fees_included", "fees_and_contract",
    "unverified_or_gaps", "source_url", "page_snapshot_date", "date_checked",
]

plans = []
pricing = []  # rows for plan_pricing.csv


def add_plan(pid, src, **kw):
    url, snap = SRC[src]
    row = {f: "" for f in PLAN_FIELDS}
    row.update(kw)
    row.update(plan_id=pid, source_url=url, page_snapshot_date=snap, date_checked=CHECKED)
    plans.append(row)
    return row


def add_price(pid, lines, ppl_ap=None, ppl_no_ap=None, basis="as_shown", note="", total_ap=None, total_no_ap=None):
    p = next(r for r in plans if r["plan_id"] == pid)
    def r2(x):
        return "" if x is None else f"{x:.2f}"
    if total_ap is None and ppl_ap is not None:
        total_ap = ppl_ap * lines
    if total_no_ap is None and ppl_no_ap is not None:
        total_no_ap = ppl_no_ap * lines
    if ppl_ap is None and total_ap is not None:
        ppl_ap = total_ap / lines
    if ppl_no_ap is None and total_no_ap is not None:
        ppl_no_ap = total_no_ap / lines
    pricing.append({
        "plan_id": pid, "carrier": p["carrier"], "plan_name": p["plan_name"],
        "lines": lines,
        "price_per_line_autopay": r2(ppl_ap), "total_monthly_autopay": r2(total_ap),
        "price_per_line_no_autopay": r2(ppl_no_ap), "total_monthly_no_autopay": r2(total_no_ap),
        "price_basis": basis, "pricing_note": note,
    })


# ---------------- Verizon postpaid ----------------
VZ_COMMON_INTL = "Mexico and Canada talk, text and data (unlimited 3G after 2 GB/day); texting to 200+ countries"
VZ_FEES = "Taxes, government fees and surcharges extra; no annual contract; one-time activation/upgrade fee up to $40 may apply (waived for some customers per device page)"
vz = {
    "vz_myplan_ultimate": ("Unlimited Ultimate", [95, 85, 70, 60],
        dict(premium_data="Unlimited premium; 5G Ultra Wideband with enhanced video calling",
             hotspot="Unlimited; slowed to 6 Mbps after 200 GB",
             video_quality="Up to 1080p; 4K on capable 5G UW devices",
             international="Unlimited talk/text/data in 210+ countries (15 GB high-speed, then 1.5 Mbps); Global Choice 300 min to one of 140 countries; " + VZ_COMMON_INTL,
             perks="Verizon Family Plus and Identity Secure (bill credit offsets cost); up to 50% off two connected-device plans")),
    "vz_myplan_plus": ("Unlimited Plus", [80, 70, 55, 45],
        dict(premium_data="Unlimited; 5G Ultra Wideband",
             hotspot="30 GB premium, then 3 Mbps (5G UW) or 600 Kbps (5G/4G LTE)",
             video_quality="Up to 720p",
             international=VZ_COMMON_INTL,
             perks="Up to 50% off one connected-device plan")),
    "vz_myplan_welcome": ("Unlimited Welcome", [65, 55, 40, 30],
        dict(premium_data="Standard 5G/4G LTE only (no 5G UW)",
             hotspot="None listed",
             video_quality="480p SD",
             international=VZ_COMMON_INTL,
             perks="None beyond base features (Verizon Family, Call Filter)")),
}
for pid, (name, ap, feat) in vz.items():
    add_plan(pid, "vz_myplan", carrier="Verizon", brand_type="Postpaid", network="Verizon",
             plan_name=name, category="Unlimited (myPlan)",
             starting_price_1_line_autopay=f"{ap[0]:.2f}",
             autopay_discount="$10/line/mo",
             autopay_conditions="Auto Pay plus paper-free billing; plus account credit of $10/mo at 3 lines and $20/mo at 4+ lines with Auto Pay",
             price_lock="Not stated on page",
             taxes_fees_included="No", fees_and_contract=VZ_FEES,
             unverified_or_gaps="Page bundle sections disagree on the 4-line credit ($10 vs $20) and show '$67/line' for Ultimate; myPlan perks (Disney+, Netflix etc.) are add-ons not modeled here",
             **feat)
    credit = {1: 0, 2: 0, 3: 10, 4: 20}
    for i, price in enumerate(ap, start=1):
        add_price(pid, i, ppl_ap=price, ppl_no_ap=price + 10,
                  note="List price per line before account credit")
        if credit[i]:
            add_price(pid, i, total_ap=price * i - credit[i], ppl_no_ap=None, basis="derived",
                      note=f"After ${credit[i]}/mo account credit (my calculation from page figures)")

add_plan("vz_simplicity", "vz_simp_faq", carrier="Verizon", brand_type="Postpaid", network="Verizon",
         plan_name="Simplicity Plan", category="Unlimited (flat price per line)",
         starting_price_1_line_autopay="45.00",
         autopay_discount="$10/line/mo",
         autopay_conditions="Enroll in Auto Pay and paper-free billing within 30 days; checking/savings account, Verizon Visa Card or Verizon Business Mastercard",
         premium_data="Unlimited 5G Ultra Wideband data",
         hotspot="10 GB high-speed, then 1 Mbps; unlimited hotspot add-on $15/line/mo",
         video_quality="Not stated (Premium Video Streaming add-on $10/mo)",
         international="Mexico and Canada talk, text and data; texting to 200+ countries; TravelPass days and Global Calling Plus as add-ons",
         perks="Verizon Dollars 3% back; Call Filter; Verizon Family; satellite texting on select Android phones; perks from $10/mo (Disney+/Hulu/ESPN+, Netflix & HBO Max $13)",
         price_lock="Page metadata mentions a 3-year price guarantee; terms not shown",
         taxes_fees_included="No", fees_and_contract=VZ_FEES + "; up to 12 lines",
         unverified_or_gaps="$15/mo Switch & Save and $15 Bring a Number discounts: eligibility and duration not stated. Plan page headline '4 lines for $100' ($25/line) does not match flat $45-$15=$30/line; 2-3 line totals not shown")
for n in range(1, 5):
    add_price("vz_simplicity", n, ppl_ap=45, ppl_no_ap=55, note="Flat price per line (FAQ)")
add_price("vz_simplicity", 1, ppl_ap=30, basis="as_shown_promo", note="With $15/mo switch discount (plan page)")
add_price("vz_simplicity", 4, total_ap=100, basis="as_shown_promo", note="Headline '4 lines for $100' with switch discount (plan page); not reconciled with FAQ")

# ---------------- Verizon prepaid ----------------
VZP_FEES = "Taxes and fees not stated in announcement; add a line for $30/mo on any plan"
for pid, name, price, feat in [
    ("vz_prepaid_15gb", "Prepaid 15 GB", 35, dict(premium_data="15 GB", hotspot="Not stated", international="Mexico and Canada roaming; texting to 200 countries", perks="Call Filter; unlimited talk and text", price_lock="Existing 3-year price lock for Prepaid (not plan-specific)")),
    ("vz_prepaid_unl_value", "Prepaid Unlimited Value", 45, dict(premium_data="50 GB premium network data", hotspot="10 GB high-speed", international="Unlimited talk, text and data in Mexico and Canada; texting to 200 countries", perks="Call Filter", price_lock="3-year price guarantee")),
    ("vz_prepaid_unl", "Prepaid Unlimited", 50, dict(premium_data="Unlimited premium data; 5G Ultra Wideband access", hotspot="10 GB high-speed", international="Unlimited talk, text and data in Mexico and Canada; texting to 200 countries", perks="500 GB Verizon Cloud; Call Filter", price_lock="3-year price lock")),
    ("vz_prepaid_unl_plus", "Prepaid Unlimited Plus", 60, dict(premium_data="Fastest 5G Ultra Wideband access", hotspot="Unlimited at up to 10 Mbps", international="10 GB high-speed international data with 300 roaming minutes; unlimited international texting; Global Choice calling", perks="1 TB Verizon Cloud", price_lock="3-year price lock")),
]:
    add_plan(pid, "vz_prepaid_news", carrier="Verizon Prepaid", brand_type="Prepaid", network="Verizon",
             plan_name=name, category="Prepaid", starting_price_1_line_autopay=f"{price:.2f}",
             autopay_discount="$5/mo per account after first month (prepaid plans page)",
             autopay_conditions="Credit or debit card required",
             video_quality="Not stated (4K on capable 5G UW devices per prepaid plans page)",
             taxes_fees_included="Not stated", fees_and_contract=VZP_FEES,
             unverified_or_gaps="Lineup announced 2026-12-03; loyalty discounts and non-AutoPay prices not shown; Unlimited Value can be $40 at some retailers or $30 in store for eligible bring-your-number customers",
             **feat)
    add_price(pid, 1, ppl_ap=price, note="With AutoPay")
    add_price(pid, 2, total_ap=price + 30, basis="derived", note="First line + $30 add-a-line (my calculation)")

# ---------------- T-Mobile postpaid (T-Mix) ----------------
TMO_FEES = ("Taxes extra; Regulatory Programs & Telco Recovery Fee $5.49/voice line; federal/local surcharges typically $0.08-$4.57/line; "
            "device connection charge up to $35/line; no annual contract; $0 early termination fee")
tmo = {
    "tmo_tmix_loaded": ("T-Mix Loaded", [105, 180, 230, 280],
        dict(premium_data="Unlimited premium data", hotspot="250 GB high-speed",
             video_quality="Up to 4K UHD", international="Unlimited text + 30 GB high-speed data in Canada and Mexico; unlimited text + 15 GB high-speed in 215+ countries",
             perks="Picks: 3 at 1 line, 9 at 3 lines (up to 11); watch and tablet lines $5/mo; Optimized Video Calls; Scam Shield")),
    "tmo_tmix_more": ("T-Mix More", [85, 150, 185, 220],
        dict(premium_data="Unlimited premium data", hotspot="60 GB high-speed",
             video_quality="Up to 4K UHD", international="Unlimited text + 15 GB in Canada and Mexico; unlimited text + 5 GB in 215+ countries",
             perks="Picks: 2 at 1 line, 6 at 3 lines (up to 7); Scam Shield")),
    "tmo_tmix_standard": ("T-Mix Standard", [65, 105, 130, 155],
        dict(premium_data="50 GB premium data", hotspot="Not listed",
             video_quality="Not listed", international="Not listed on plan card",
             perks="Picks: 1 at 1 line, 3 at 3 lines (up to 4); Scam Shield")),
    "tmo_tmix_saver": ("T-Mix Saver", [55, 100, None, None],
        dict(premium_data="50 GB premium data", hotspot="Not listed",
             video_quality="Not listed", international="Not listed",
             perks="No Picks shown; 2-line maximum")),
}
for pid, (name, totals, feat) in tmo.items():
    add_plan(pid, "tmo_plans", carrier="T-Mobile", brand_type="Postpaid", network="T-Mobile",
             plan_name=name, category="Unlimited (T-Mix, launched Nov 2026)",
             starting_price_1_line_autopay=f"{totals[0] - 10:.2f}",
             autopay_discount="$10/line/mo (inferred: $30 off at 3 lines; newsroom 1-line AutoPay prices are $10 below page totals)",
             autopay_conditions="Eligible payment method",
             price_lock="Not stated on page",
             taxes_fees_included="No", fees_and_contract=TMO_FEES,
             unverified_or_gaps="Page totals exclude AutoPay; AutoPay prices for 1, 2 and 4 lines are my calculation. Picks benefits (Netflix, Apple TV, Hulu, DashPass, T-Satellite, device promos etc.) can be changed every 3 months. 55+, military, first responder and student versions exist at lower prices (not modeled)",
             **feat)
    for i, tot in enumerate(totals, start=1):
        if tot is None:
            continue
        add_price(pid, i, total_no_ap=tot, total_ap=tot - 10 * i, basis="no_autopay_as_shown; autopay_derived",
                  note="3-line AutoPay total shown on page" if i == 3 else "")

# ---------------- AT&T postpaid ----------------
ATT_FEES = ("Taxes extra; Administrative/Regulatory Cost Recovery Fee up to $4.99/line plus other fees; activation/upgrade fee up to $50; "
            "deposit may apply; no contract")
att = {
    "att_elite_2": ("Unlimited Elite 2.0", [110, 100, 85, 70, 75],
        dict(premium_data="Unlimited high-speed data that can't slow down based on usage", hotspot="250 GB/line, then 128 Kbps",
             video_quality="SD by default; 4K UHD available in settings",
             international="Unlimited talk, text and data in 210+ destinations (legal terms say 190+); after 20 GB/cycle may drop to 512 Kbps",
             perks="AT&T Turbo included; one tablet and one smartwatch per phone line at no monthly charge")),
    "att_premium_2": ("Unlimited Premium 2.0", [90, 80, 65, 50, 50],
        dict(premium_data="Unlimited high-speed data that can't slow down based on usage", hotspot="100 GB/line, then 128 Kbps",
             video_quality="SD by default; 4K UHD available in settings",
             international="US, Canada and Mexico plus 20 Latin American countries",
             perks="50% off one tablet or smartwatch per phone line; Turbo +$7/line; 20% Signature/Appreciation Savings for eligible groups")),
    "att_extra_2": ("Unlimited Extra 2.0", [70, 60, 50, 40, 40],
        dict(premium_data="100 GB high-speed per line, then may slow when busy", hotspot="50 GB/line, then 128 Kbps",
             video_quality="SD only", international="US, Canada and Mexico only",
             perks="Turbo +$7/line; Appreciation Savings 15%")),
    "att_value_2": ("Unlimited Value 2.0", [50, 45, 35, 30, 30],
        dict(premium_data="5 GB high-speed per line, then may slow when busy", hotspot="3 GB/line, then 128 Kbps",
             video_quality="SD only", international="US, Canada and Mexico only",
             perks="Turbo not offered; Appreciation Savings 10%")),
}
for pid, (name, ppl, feat) in att.items():
    add_plan(pid, "att_unl", carrier="AT&T", brand_type="Postpaid", network="AT&T",
             plan_name=name, category="Unlimited Your Way",
             starting_price_1_line_autopay=f"{ppl[0]:.2f}",
             autopay_discount="Up to $10/line/mo ($10 bank account or Points Plus Citi Card; $5 debit card; $0 other credit cards)",
             autopay_conditions="AutoPay plus paperless billing; starts within 2-3 bills",
             price_lock="Not stated (AT&T Guarantee covers outage credits only)",
             taxes_fees_included="No", fees_and_contract=ATT_FEES,
             unverified_or_gaps="Shown prices also include a $5/line wireless BYOD credit for up to 36 months; no-AutoPay column assumes $10 bank AutoPay discount and keeps the $5 credit (my calculation). Mixed plans priced at the account's total line count",
             **feat)
    for i, price in enumerate(ppl, start=1):
        add_price(pid, i, ppl_ap=price, ppl_no_ap=price + 10, basis="autopay_as_shown; no_autopay_derived",
                  note=("5-6 lines" if i == 5 else "") + ("; " if i == 5 else "") + "After AutoPay/paperless and $5 BYOD credit")

# ---------------- AT&T prepaid ----------------
ATTP = [
    ("att_prepaid_unl25", "Prepaid Unlimited ($25, online)", 25, dict(premium_data="30 GB at up to 3 Mbps, then 1.5 Mbps", hotspot="Not listed", video_quality="SD", international="Texting to 230+ countries", perks="5-year price lock; Level Up; ActiveArmor", price_lock="5-year price lock")),
    ("att_prepaid_saver35", "Prepaid Unlimited Saver", 35, dict(premium_data="30 GB at up to 3 Mbps, then 1.5 Mbps", hotspot="None (5 GB add-on $10/mo)", video_quality="SD", international="Texting to 230+ countries", perks="Level Up; ActiveArmor", price_lock="Not stated")),
    ("att_prepaid_enh_plus", "Prepaid Unlimited Enhanced Plus", 45, dict(premium_data="Unlimited; may slow when network busy", hotspot="10 GB", video_quality="SD", international="Mexico and Canada included (Canada 25 GB/mo); texting to 230+ countries", perks="Level Up; ActiveArmor; multi-line savings up to $20/line", price_lock="Not stated")),
    ("att_prepaid_ultra", "Prepaid Unlimited Ultra", 60, dict(premium_data="Unlimited high-speed that can't slow down based on usage", hotspot="30 GB", video_quality="HD", international="Mexico and Canada (Canada 25 GB/mo); 500 min calling to 30+ countries", perks="100 GB cloud; Level Up; promo $45/mo for 6 months online new line", price_lock="Not stated")),
    ("att_prepaid_12mo", "Prepaid 12-Month Unlimited ($240/yr)", 20, dict(premium_data="16 GB, then 1.5 Mbps", hotspot="10 GB", video_quality="SD", international="Calls to Canada and Mexico from the US", perks="5-year price lock", price_lock="5-year price lock")),
]
for pid, name, price, feat in ATTP:
    add_plan(pid, "att_prepaid", carrier="AT&T Prepaid", brand_type="Prepaid", network="AT&T",
             plan_name=name, category="Prepaid", starting_price_1_line_autopay="",
             autopay_discount="Not listed on page", taxes_fees_included="No",
             fees_and_contract="Taxes and fees extra",
             unverified_or_gaps="Page lists one monthly price; AutoPay pricing not shown" + ("; 12-month plan requires $240 prepay and a new line" if pid == "att_prepaid_12mo" else ""),
             **feat)
    add_price(pid, 1, ppl_no_ap=price, basis="as_shown", note="Monthly price as listed (AutoPay not shown)")

# ---------------- Visible ----------------
for pid, name, price, promo, feat in [
    ("visible_base", "Visible", 25, "$19/mo for up to 12 months (code HOLIDAYHACK)", dict(premium_data="No; may slow in times of traffic", hotspot="Unlimited at up to 5 Mbps", video_quality="Up to 480p", international="Unlimited talk/text to Mexico and Canada from US; Global Pass from $5/day", perks="Smartwatch $10/mo add-on")),
    ("visible_plus", "Visible+", 35, "$29/mo for up to 36 months (code HOLIDAYHACK)", dict(premium_data="Unlimited premium data (5G UW and 5G/4G LTE)", hotspot="Unlimited at up to 10 Mbps", video_quality="1080p on 5G UW; 720p on 5G/LTE", international="Mexico/Canada talk, text and 2 GB/day roaming; 1 Global Pass day/month", perks="Smartwatch $10/mo add-on")),
    ("visible_plus_pro", "Visible+ Pro", 45, "$39/mo for up to 60 months (code HOLIDAYHACK)", dict(premium_data="Unlimited premium data (5G UW and 5G/4G LTE)", hotspot="Unlimited at up to 15 Mbps", video_quality="4K on 5G UW; 1080p on 5G/LTE", international="Mexico/Canada talk, text and 2 GB/day roaming; calling to 85+ countries (500 min); texting to 200+; 2 Global Pass days/month", perks="Smartwatch service included")),
]:
    add_plan(pid, "visible", carrier="Visible", brand_type="Prepaid MVNO", network="Verizon",
             plan_name=name, category="Prepaid unlimited (single line)",
             starting_price_1_line_autopay=f"{price:.2f}", autopay_discount="None (flat price)",
             price_lock="Not stated", taxes_fees_included="Yes",
             fees_and_contract="Taxes and fees included; no contract",
             unverified_or_gaps=f"Promo: {promo}. Annual options $275/$375/$450 per year",
             **feat)
    add_price(pid, 1, ppl_ap=price, ppl_no_ap=price, note="Regular monthly price, taxes and fees included")

# ---------------- Mint ----------------
for pid, name, reg12, reg3, feat_data in [
    ("mint_6gb", "Mint 6GB", 15, 25, "6 GB"), ("mint_17gb", "Mint 17GB", 20, 35, "17 GB"),
    ("mint_23gb", "Mint 23GB", 25, 45, "23 GB"), ("mint_unl", "Mint Unlimited", 30, 40, "Unlimited"),
]:
    add_plan(pid, "mint", carrier="Mint Mobile", brand_type="Prepaid MVNO", network="T-Mobile",
             plan_name=name, category="Prepaid (3/6/12-month prepay)",
             starting_price_1_line_autopay="", autopay_discount="None (prepaid terms)",
             premium_data=feat_data, hotspot="Up to 20 GB", video_quality="SD",
             international="Free calling to Mexico, Canada and the UK", perks="",
             price_lock="Not stated", taxes_fees_included="No",
             fees_and_contract="Taxes and fees extra (recovery fee about $1.54-$2.58/mo per label); prepay 3, 6 or 12 months",
             unverified_or_gaps="New customers get $15/mo for the first term (any plan; 6GB 3-month is $10); page cards and labels disagree on some 3-month regular prices")
    add_price(pid, 1, ppl_no_ap=reg12, basis="as_shown", note="Regular monthly-equivalent on 12-month term")
    add_price(pid, 1, ppl_no_ap=reg3, basis="as_shown", note="Regular monthly-equivalent on 3-month term")

# ---------------- US Mobile ----------------
for pid, name, yr1, renew, feat in [
    ("usm_unl_premium", "Unlimited Premium", 299, 390, dict(premium_data="Unlimited priority data", hotspot="Unlimited (on Dark Star network)", international="20 GB roaming in 180+ countries")),
    ("usm_unl_starter", "Unlimited Starter", 199, 270, dict(premium_data="Unlimited high-speed (priority not listed)", hotspot="20 GB (Dark Star)", international="1 GB roaming in 180+ countries")),
    ("usm_unl_flex", "Unlimited Flex", 210, 210, dict(premium_data="10 GB high-speed", hotspot="5 GB", international="Roaming add-ons available")),
]:
    add_plan(pid, "usm", carrier="US Mobile", brand_type="Prepaid MVNO", network="Multiple (Dark Star = AT&T-based per US Mobile; network not stated per plan on page)",
             plan_name=name, category="Prepaid (annual pricing shown)",
             starting_price_1_line_autopay="", autopay_discount="None",
             video_quality="Not stated", perks="Multi-Network add-on $10/line/mo",
             price_lock="Not stated", taxes_fees_included="Yes",
             fees_and_contract="Taxes and fees included",
             unverified_or_gaps="Page showed annual-view prices only; monthly-billing prices and multi-line discounts not shown; network mapping not verified on page",
             **feat)
    add_price(pid, 1, ppl_no_ap=yr1 / 12, basis="derived", note=f"First year ${yr1}/yr divided by 12")
    if renew != yr1:
        add_price(pid, 1, ppl_no_ap=renew / 12, basis="derived", note=f"Renewal ${renew}/yr divided by 12")

# ---------------- Cricket ----------------
for pid, name, ap, feat in [
    ("cricket_sensible_10gb", "Sensible 10GB", 30, dict(premium_data="10 GB high-speed, then 128 Kbps", hotspot="None", video_quality="SD", international="US only", perks="")),
    ("cricket_select_unl", "Select Unlimited", 35, dict(premium_data="Unlimited; may slow when busy", hotspot="None (add-on available)", video_quality="SD", international="Unlimited calling/texting from US to Canada and Mexico", perks="")),
    ("cricket_smart_unl", "Smart Unlimited", 45, dict(premium_data="Unlimited; may slow when busy", hotspot="15 GB, then 128 Kbps", video_quality="SD", international="Use in Mexico and Canada included; texting to 200+ countries", perks="100 GB cloud storage")),
    ("cricket_supreme_unl", "Supreme Unlimited", 55, dict(premium_data="Unlimited (priority not stated)", hotspot="50 GB, then 128 Kbps", video_quality="May be limited to SD", international="Use in Mexico and Canada included; texting to 200+ countries", perks="HBO Max Basic with Ads; 150 GB cloud storage")),
]:
    add_plan(pid, "cricket", carrier="Cricket Wireless", brand_type="Prepaid", network="AT&T",
             plan_name=name, category="Prepaid", starting_price_1_line_autopay=f"{ap:.2f}",
             autopay_discount="$5/mo (one credit per account on multi-line)", autopay_conditions="Starts on second service charge",
             price_lock="Not stated", taxes_fees_included="Not stated",
             fees_and_contract="Activation up to $25/line in store; $5 assisted payment fee",
             unverified_or_gaps="Multi-line discounts vary by line and are not listed (except Sensible 10GB: 4 lines for $100)",
             **feat)
    add_price(pid, 1, ppl_ap=ap, ppl_no_ap=ap + 5)
add_price("cricket_sensible_10gb", 4, total_ap=100, note="4 lines for $100")

# ---------------- Metro ----------------
for pid, name, no_ap, feat in [
    ("metro_40_period", "Unlimited 5G $40 Period", [40, 65, 90, 100], dict(premium_data="Standard unlimited 5G", hotspot="None listed", video_quality="SD", international="Not listed", perks="T-Mobile Tuesdays; Scam Shield", autopay_discount="None")),
    ("metro_unl_50", "Unlimited 5G", [55, 85, 115, 125], dict(premium_data="Unlimited; may slow after 50 GB", hotspot="8 GB", video_quality="SD", international="Not listed", perks="100 GB Google One; T-Mobile Tuesdays; Scam Shield", autopay_discount="$5 (1 line)")),
    ("metro_unl_premium", "Unlimited Premium 5G", [60, 95, 130, 140], dict(premium_data="Unlimited premium 5G data", hotspot="25 GB", video_quality="HD up to 1080p on capable devices", international="Texting to 210+ countries", perks="100 GB Google One; $5 watch/tablet lines; Amazon Prime on multi-line listings", autopay_discount="$5 (1 line)")),
    ("metro_mx_ca", "Unlimited 5G with Mexico & Canada (BYOD)", [40, 80, 120, 160], dict(premium_data="Standard unlimited", hotspot="10 GB", video_quality="SD", international="Unlimited calls/texts to and from Mexico and Canada; up to 5 GB roaming data", perks="T-Mobile Tuesdays; Scam Shield", autopay_discount="$5 (1 line)")),
]:
    autopay = feat.pop("autopay_discount")
    add_plan(pid, "metro", carrier="Metro by T-Mobile", brand_type="Prepaid", network="T-Mobile",
             plan_name=name, category="Prepaid",
             starting_price_1_line_autopay=("" if autopay == "None" else f"{no_ap[0]-5:.2f}"),
             autopay_discount=autopay, price_lock="5-year price guarantee" if pid != "metro_mx_ca" else "Not listed",
             taxes_fees_included="Yes", fees_and_contract="Taxes and fees included",
             unverified_or_gaps="Multi-line AutoPay prices not shown (page marked them unavailable)",
             **feat)
    for i, t in enumerate(no_ap, start=1):
        add_price(pid, i, total_no_ap=t, ppl_ap=(no_ap[0] - 5) if (i == 1 and autopay != "None") else None)

# --------------------------------------------------------------------------
# Devices
# --------------------------------------------------------------------------
DEV_SRC = {
    "vz_list": ("https://www.verizon.com/smartphones/", "2026-12-16"),
    "vz_apple": ("https://www.verizon.com/smartphones/apple/?sku=sku3180117", "Not given"),
    "vz_18pro": ("https://www.verizon.com/smartphones/apple-iphone-18-pro/", "2026-12-16"),
    "tmo_list": ("https://www.t-mobile.com/cell-phones/network/5g", "2026-12-16"),
    "tmo_18pm": ("https://www.t-mobile.com/cell-phone/apple-iphone-18-pro-max?sku=195951409160", "2026-11-28"),
    "att_list": ("https://www.att.com/buy/phones/", "2026-10-26"),
    "att_18pro": ("https://www.att.com/buy/phones/apple-iphone-18-pro.html", "Not given"),
    "att_s26u": ("https://www.att.com/buy/phones/samsung-galaxy-s26-ultra.html", "Not given"),
    "att_pix": ("https://www.att.com/device-compare/google-pixel-11-vs-apple-iphone-18-pro/", "2026-10-15"),
}
DEV_FIELDS = ["device", "brand", "storage", "carrier", "retail_price", "monthly_installment",
              "installment_months", "apr", "price_basis", "promo_or_note", "source_url",
              "page_snapshot_date", "date_checked"]
devices = []


def dev(device, brand, carrier, src, retail=None, monthly=None, storage="Base (starting)", basis="as_shown", note="", months=36):
    url, snap = DEV_SRC[src]
    devices.append(dict(device=device, brand=brand, storage=storage, carrier=carrier,
                        retail_price="" if retail is None else f"{retail:.2f}",
                        monthly_installment="" if monthly is None else f"{monthly:.2f}",
                        installment_months=months, apr="0%", price_basis=basis, promo_or_note=note,
                        source_url=url, page_snapshot_date=snap, date_checked=CHECKED))


# Verizon (smartphones listing; "starts at" monthly may include promo credits where a 'was' price was shown)
vz_dev = [
    ("iPhone 18 Pro", "Apple", 1199.99, 33.33, ""), ("iPhone 18 Pro Max", "Apple", 1299.99, 36.11, ""),
    ("iPhone Air", "Apple", 1099.99, 30.55, "Apple listing page"), ("iPhone 17", "Apple", 929.99, 25.83, "Apple listing page"),
    ("iPhone 17e", "Apple", 699.99, 19.44, ""), ("iPhone Duo", "Apple", 1999.99, 55.55, ""),
    ("Pixel 11", "Google", 899.99, 24.99, ""), ("Pixel 11 Pro", "Google", 1099.99, 13.33, "Promo monthly; was $30.55"),
    ("Pixel 11 Pro XL", "Google", 1299.99, 19.99, "Promo monthly; was $36.11"), ("Pixel 11 Pro Fold", "Google", 1899.99, 52.77, ""),
    ("Galaxy S26", "Samsung", 999.99, 22.66, "Promo monthly; was $27.77"), ("Galaxy S26+", "Samsung", 1199.99, 26.66, "Promo monthly; was $33.33"),
    ("Galaxy S26 Ultra", "Samsung", 1399.99, 30.66, "Promo monthly; was $38.88"), ("Galaxy S26 FE", "Samsung", 699.99, 13.33, "Promo monthly; was $19.44"),
    ("Galaxy Z Fold8", "Samsung", 1899.99, 39.99, "Promo monthly; was $52.77"), ("Galaxy Z Fold8 Ultra", "Samsung", 2099.99, 46.66, ""),
]
for d, b, r, m, n in vz_dev:
    dev(d, b, "Verizon", "vz_apple" if "Apple listing" in n else "vz_list", r, m, note=n)
dev("iPhone 18 Pro", "Apple", "Verizon", "vz_18pro", 1199.99, 49.99, months=24, note="Product page also lists 12 mo $99.99, 48 mo $24.99; storage tier not stated")

# T-Mobile (5G listing)
tmo_dev = [
    ("iPhone 18 Pro", "Apple", 1199.99, 33.34), ("iPhone 18 Pro Max", "Apple", 1299.99, 36.12),
    ("iPhone 17", "Apple", 929.99, 25.84), ("iPhone Air", "Apple", 1299.99, 30.56),
    ("Pixel 11", "Google", 899.99, 25.00), ("Pixel 11 Pro", "Google", 1099.99, 30.56), ("Pixel 11 Pro XL", "Google", 1299.99, 36.12),
    ("Galaxy S26", "Samsung", 999.99, 27.78), ("Galaxy S26+", "Samsung", 1199.99, 33.34), ("Galaxy S26 Ultra", "Samsung", 1399.99, 38.89),
    ("Galaxy Z Fold8", "Samsung", 1899.99, 52.78), ("Galaxy Z Fold8 Ultra", "Samsung", 2099.99, 58.34), ("Galaxy Z Flip8", "Samsung", 1199.99, 33.34),
]
for d, b, r, m in tmo_dev:
    note = "Listed at $1,099.99 with limited-time $200 off; monthly matches $1,099.99" if d == "iPhone Air" else "$35 device connection charge at sale"
    dev(d, b, "T-Mobile", "tmo_list", r, m, note=note)
for st, r, m in [("256GB", 1299.99, 36.12), ("512GB", 1499.99, 41.67), ("1TB", 1899.99, 52.78), ("2TB", 2499.99, 69.45)]:
    dev("iPhone 18 Pro Max", "Apple", "T-Mobile", "tmo_18pm", r, m, storage=st, note="Product page; promo 'one On Us with 5 Picks'")

# AT&T (listing shows monthly only; retail = monthly x 36 marked derived)
att_dev = [
    ("iPhone 18 Pro Max", "Apple", 36.12), ("iPhone 17", "Apple", 25.84), ("iPhone Air", "Apple", 30.56),
    ("Pixel 11 Pro", "Google", 31.95), ("Pixel 11 Pro XL", "Google", 37.50),
    ("Galaxy S26", "Samsung", 27.78), ("Galaxy S26+", "Samsung", 33.34),
    ("Galaxy Z Fold8", "Samsung", 52.78), ("Galaxy Z Fold8 Ultra", "Samsung", 58.34), ("Galaxy Z Flip8", "Samsung", 33.34),
]
for d, b, m in att_dev:
    dev(d, b, "AT&T", "att_list", round(m * 36, 2), m, basis="monthly_as_shown; retail_derived",
        note="Retail not shown on listing; retail = monthly x 36 (approximate)")
for st, r, m in [("256GB", 1199.99, 33.34), ("512GB", 1399.00, None), ("1TB", 1799.00, None), ("2TB", 2399.00, None)]:
    dev("iPhone 18 Pro", "Apple", "AT&T", "att_18pro", r, m, storage=st,
        note="Retail per page FAQ; larger tiers' monthly shown only after promo credits")
for st, m in [("256GB", 38.89), ("512GB", 44.45), ("1TB", 55.56)]:
    dev("Galaxy S26 Ultra", "Samsung", "AT&T", "att_s26u", 1399.99 if st == "256GB" else round(m * 36, 2), m, storage=st,
        basis="as_shown" if st == "256GB" else "monthly_as_shown; retail_derived",
        note="Page shows $1,399.99 for selected configuration; an AT&T Q&A cites $1,299.99")
dev("Pixel 11", "Google", "AT&T", "att_pix", 939.99, 26.12, storage="256GB",
    note="'Retail price starting at $939.99'; differs from Verizon/T-Mobile $899.99")


# --------------------------------------------------------------------------
# Write files
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Glossary: plain-English terms, written in data/source/glossary.md
# --------------------------------------------------------------------------
GLOSSARY_SRC = os.path.join(REPO_ROOT, "data", "source", "glossary.md")
GLOSSARY_KEYS = {"id", "also_called", "carrier", "network", "sources"}


def read_glossary(path):
    """Parse glossary.md: each '## Term' heading, then 'key: value' lines, a blank line, then body text."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    marker = "<!-- entries -->"
    if marker not in text:
        raise SystemExit(f"{path}: missing '{marker}' line before the first entry")
    entries = []
    for block in text.split(marker, 1)[1].split("\n## ")[1:]:
        head, _, rest = block.partition("\n")
        meta_part, _, body = rest.strip("\n").partition("\n\n")
        entry = {"term": head.strip(), "also_called": "", "carrier": "All", "network": "All", "sources": []}
        for line in meta_part.splitlines():
            key, sep, value = line.partition(":")
            key = key.strip()
            if not sep or key not in GLOSSARY_KEYS:
                raise SystemExit(f"{path}: entry '{entry['term']}' has an unexpected line: {line!r}")
            entry[key] = value.strip()
        entry["sources"] = [s.strip() for s in entry["sources"].split(" ; ") if s.strip()] if entry["sources"] else []
        entry["body"] = " ".join(body.split())
        if not entry.get("id") or not entry["body"]:
            raise SystemExit(f"{path}: entry '{entry['term']}' needs an id and body text")
        entries.append(entry)
    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate glossary ids")
    return entries


glossary = read_glossary(GLOSSARY_SRC)

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


def write_csv(name, rows, fields):
    with open(os.path.join(RAW_DIR, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


write_csv("plans.csv", plans, PLAN_FIELDS)
write_csv("plan_pricing.csv", pricing, ["plan_id", "carrier", "plan_name", "lines", "price_per_line_autopay",
                                        "total_monthly_autopay", "price_per_line_no_autopay", "total_monthly_no_autopay",
                                        "price_basis", "pricing_note"])
write_csv("devices.csv", devices, DEV_FIELDS)

# RAG chunks: one per plan (features + its pricing) and one per device per carrier
with open(os.path.join(PROCESSED_DIR, "rag_chunks.jsonl"), "w") as f:
    for p in plans:
        rows = [r for r in pricing if r["plan_id"] == p["plan_id"]]
        price_lines = []
        for r in rows:
            parts = [f"{r['lines']} line(s):"]
            if r["price_per_line_autopay"]:
                parts.append(f"${r['price_per_line_autopay']}/line with AutoPay (total ${r['total_monthly_autopay']})")
            if r["price_per_line_no_autopay"]:
                parts.append(f"${r['price_per_line_no_autopay']}/line without AutoPay")
            if r["pricing_note"]:
                parts.append(f"[{r['pricing_note']}; {r['price_basis']}]")
            price_lines.append(" ".join(parts))
        text = (
            f"{p['carrier']} {p['plan_name']} ({p['brand_type']}, runs on {p['network']}). Category: {p['category']}.\n"
            f"Pricing: " + "; ".join(price_lines) + ".\n"
            f"AutoPay: {p['autopay_discount']}. {p['autopay_conditions']}\n"
            f"Data: {p['premium_data']}. Hotspot: {p['hotspot']}. Video: {p['video_quality']}.\n"
            f"International: {p['international']}.\nPerks: {p['perks']}.\n"
            f"Price lock: {p['price_lock']}. Taxes/fees included: {p['taxes_fees_included']}. {p['fees_and_contract']}.\n"
            f"Caveats: {p['unverified_or_gaps']}.\n"
            f"Source: {p['source_url']} (checked {p['date_checked']})."
        )
        f.write(json.dumps({"id": f"plan::{p['plan_id']}", "type": "plan", "text": text, "metadata": {
            "carrier": p["carrier"], "brand_type": p["brand_type"], "network": p["network"],
            "plan_name": p["plan_name"], "starting_price_1_line_autopay": p["starting_price_1_line_autopay"],
            "taxes_fees_included": p["taxes_fees_included"], "source_url": p["source_url"],
            "date_checked": p["date_checked"]}}) + "\n")
    for d in devices:
        text = (f"{d['brand']} {d['device']} ({d['storage']}) at {d['carrier']}: retail ${d['retail_price'] or 'not shown'}, "
                f"${d['monthly_installment'] or 'not shown'}/mo for {d['installment_months']} months at {d['apr']} APR. "
                f"Basis: {d['price_basis']}. {d['promo_or_note']} Source: {d['source_url']} (checked {d['date_checked']}).")
        f.write(json.dumps({"id": f"device::{d['carrier']}::{d['device']}::{d['storage']}::{d['installment_months']}", "type": "device",
                            "text": text, "metadata": {k: d[k] for k in ("device", "brand", "storage", "carrier", "retail_price", "source_url", "date_checked")}}) + "\n")

    for g in glossary:
        text = (f"Glossary: {g['term']}.\n"
                + (f"Also called: {g['also_called']}.\n" if g["also_called"] else "")
                + (f"Applies to: {g['carrier']}.\n" if g["carrier"] != "All" else "Applies to: all carriers.\n")
                + f"{g['body']}\n"
                + f"Sources: {'; '.join(g['sources'])} (checked {CHECKED}).")
        f.write(json.dumps({"id": f"glossary::{g['id']}", "type": "glossary", "text": text, "metadata": {
            "term": g["term"], "carrier": g["carrier"], "brand_type": "All", "network": g["network"],
            "starting_price_1_line_autopay": "", "taxes_fees_included": "",
            "source_url": g["sources"][0] if g["sources"] else "",
            "date_checked": CHECKED}}) + "\n")

print(len(plans), "plans;", len(pricing), "pricing rows;", len(devices), "device rows;", len(glossary), "glossary entries")
