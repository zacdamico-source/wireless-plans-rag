# Data changelog

One entry per refresh: the date, what was re-checked, and which prices or terms changed.

## 2026-12-17 — glossary added (milestone 3)

- 12 glossary entries in `data/source/glossary.md`, emitted as `type: "glossary"` chunks; `rag_chunks.jsonl` now has 103 chunks (39 plan, 52 device, 12 glossary).
- Plan and device chunks and the three CSVs are unchanged (byte-for-byte).
- Carrier-specific glossary facts checked on 2026-12-17 against the plan pages already in `plans.csv` plus Verizon's 5G Ultra Wideband and plan perks pages, T-Mobile's T-Mix announcement and internet services policy, and AT&T's network management page.

## 2026-12-17 — initial dataset

- 39 plans, 108 plan-pricing rows, 52 device rows, 91 RAG chunks.
- Carriers: Verizon, AT&T, T-Mobile (postpaid); Verizon Prepaid, AT&T Prepaid, Visible, Mint Mobile, US Mobile, Cricket Wireless, Metro by T-Mobile.
- All values checked against carrier pages on 2026-12-17 (page copies dated Oct–Dec 2026; see `page_snapshot_date` per row).
- Moved into this repo: CSVs in `data/raw/`, `rag_chunks.jsonl` in `data/processed/`. Regenerated with `scripts/build_dataset.py`; output matched the original files.
