# US wireless plans and devices dataset (checked 17 Dec 2026)

A small, clean dataset of current public US phone plans and popular phones, built for a RAG assistant that answers questions about plans and devices. Every figure was read from the carrier's own public page. Each row carries its source URL, the date of the page copy that was read (`page_snapshot_date`) and the date it was checked (`date_checked`). Where a page did not show a number, the field is blank and the gap is described rather than guessed.

## Coverage

- **Postpaid:** Verizon (myPlan Unlimited Ultimate, Plus, Welcome; Simplicity Plan), AT&T (Unlimited Your Way Elite, Premium, Extra, Value 2.0), T-Mobile (T-Mix Loaded, More, Standard, Saver, launched Nov 2026).
- **Prepaid and MVNOs:** Verizon Prepaid (lineup announced 3 Dec 2026), AT&T Prepaid, Visible, Mint Mobile, US Mobile, Cricket Wireless, Metro by T-Mobile.
- **Devices:** iPhone 18 Pro / Pro Max, iPhone Air, iPhone 17 / 17e, Pixel 11 family, Galaxy S26 family, Galaxy Z Fold8 / Flip8, at Verizon, AT&T and T-Mobile.
- **Left out:** discount versions (55+, military, first responder, student, teacher), business plans, tablet/watch/home internet plans, and optional add-on perks priced separately.

## Files

| File | Rows | What it holds |
|---|---|---|
| `raw/plans.csv` | 39 | One row per plan: features, AutoPay terms, fees, caveats, source |
| `raw/plan_pricing.csv` | 108 | Long format: one row per plan × line count (1–4, AT&T also 5–6), with and without AutoPay |
| `raw/devices.csv` | 52 | One row per device × carrier (× storage tier where shown): retail and monthly installment |
| `source/glossary.md` | 12 | Hand-written explanations of wireless terms; the build turns each into a glossary chunk |
| `processed/rag_chunks.jsonl` | 103 | Ready-to-embed chunks: one per plan (features + all its prices), one per device row and one per glossary term, with metadata |
| `../scripts/build_dataset.py` | | Regenerates every file above from the values it contains |
| `CHANGELOG.md` | | What changed at each refresh |

## Data dictionary

### plans.csv
| Column | Meaning |
|---|---|
| `plan_id` | Stable key, joins to `plan_pricing.csv` |
| `carrier` | Brand that sells the plan (e.g. "Verizon Prepaid", "Visible") |
| `brand_type` | Postpaid, Prepaid, or Prepaid MVNO |
| `network` | Network the plan runs on |
| `plan_name` | Plan name as the carrier writes it |
| `category` | Plan family (myPlan, T-Mix, Unlimited Your Way, Prepaid, etc.) |
| `starting_price_1_line_autopay` | One-line monthly price with AutoPay, USD; blank when the page showed no AutoPay price |
| `autopay_discount` / `autopay_conditions` | Discount amount and what qualifies (payment type, paperless billing) |
| `premium_data` | Priority/premium or high-speed data allowance and slowdown terms |
| `hotspot` | Hotspot allowance and post-cap speed |
| `video_quality` | Streaming resolution as stated |
| `international` | Mexico/Canada and international features |
| `perks` | Included perks (streaming, cloud, watch lines, Picks) |
| `price_lock` | Price guarantee, if the page states one |
| `taxes_fees_included` | Yes / No / Not stated |
| `fees_and_contract` | Recurring and one-time fees, contract terms |
| `unverified_or_gaps` | What the page did not show, promos, and any internal inconsistency on the page |
| `source_url`, `page_snapshot_date`, `date_checked` | Provenance |

### plan_pricing.csv
| Column | Meaning |
|---|---|
| `plan_id`, `carrier`, `plan_name` | Join keys |
| `lines` | Number of lines on the account (5 = "5–6 lines" for AT&T) |
| `price_per_line_autopay` / `total_monthly_autopay` | USD with AutoPay |
| `price_per_line_no_autopay` / `total_monthly_no_autopay` | USD without AutoPay |
| `price_basis` | `as_shown` (from the page), `derived` (arithmetic from page figures), `as_shown_promo`, or a mix such as `no_autopay_as_shown; autopay_derived` |
| `pricing_note` | Context: credits applied, term length, promo |

A plan can have more than one row for the same line count (e.g. Verizon list price vs. price after account credit; Mint 12-month vs. 3-month term). Filter on `pricing_note` or `price_basis` when you need one number.

### devices.csv
| Column | Meaning |
|---|---|
| `device`, `brand`, `storage` | Phone and tier ("Base (starting)" when the listing showed one price) |
| `carrier` | Verizon, AT&T or T-Mobile |
| `retail_price` | Full retail, USD |
| `monthly_installment`, `installment_months`, `apr` | Financing as listed (usually 36 months, 0% APR) |
| `price_basis` | `as_shown` or `monthly_as_shown; retail_derived` (AT&T listing showed monthly only, so retail = monthly × 36) |
| `promo_or_note` | Promo credits baked into the monthly figure, page conflicts |
| `source_url`, `page_snapshot_date`, `date_checked` | Provenance |

### Glossary chunks (`type: "glossary"`)
Written in `source/glossary.md` (format described at the top of that file). Each chunk's text has the term, other names customers use, which carrier it applies to, the explanation and its sources. Metadata: `term`, `carrier` and `network` (`All` for general terms, or the one carrier for Verizon 5G Ultra Wideband, Verizon plan perks and T-Mobile Picks), `brand_type` (`All`), `source_url` (first source), `date_checked`. The price and tax fields are blank. When filtering by carrier at search time, include `carrier == "All"` too, or general terms like AutoPay will be filtered out. Like the other chunks, `type` sits at the top level of each line, not inside `metadata`.

## Things to know before you rely on it

- **Prices move weekly.** Treat every number as true on its `page_snapshot_date`. Re-check before showing a customer a price.
- **T-Mobile:** the page lists 1–4 line totals *without* AutoPay. AutoPay prices are calculated at $10/line, which matches the page's 3-line AutoPay price and T-Mobile's newsroom 1-line prices.
- **AT&T:** shown prices already include AutoPay/paperless ($10/line with a bank account) and a $5/line BYOD credit. The no-AutoPay column adds $10 back and keeps the $5 credit.
- **Verizon Simplicity:** the FAQ says a flat $45/line with AutoPay ($55 without). The plan page headline of "4 lines for $100" doesn't reconcile with that; both are kept and flagged.
- **Verizon myPlan:** 3- and 4-line accounts get a $10 or $20 monthly account credit; both list and after-credit rows are included.
- **Device monthly prices** at Verizon and AT&T sometimes already include promo credits (noted in `promo_or_note`). The AT&T device listing copy is from 26 Oct 2026, older than the rest.
- **Fees:** Visible, US Mobile and Metro include taxes and fees. The big three postpaid carriers add per-line fees ($4.99–$5.49) plus taxes.

## Refreshing

1. Re-check each plan's `source_url` and edit the values in `scripts/build_dataset.py`. Re-read the carrier-specific facts in `source/glossary.md` (AutoPay amounts, fees, hotspot examples, Picks counts, perk prices) against the same pages.
2. Run `python scripts/build_dataset.py` from the repo root.
3. Note what changed in `CHANGELOG.md`.
4. Re-embed by chunk `id` (upsert) and delete ids that no longer exist, so old prices never linger in the index.
