# Data changelog

One entry per refresh: the date, what was re-checked, and which prices or terms changed.

## 2026-12-17 — initial dataset

- 39 plans, 108 plan-pricing rows, 52 device rows, 91 RAG chunks.
- Carriers: Verizon, AT&T, T-Mobile (postpaid); Verizon Prepaid, AT&T Prepaid, Visible, Mint Mobile, US Mobile, Cricket Wireless, Metro by T-Mobile.
- All values checked against carrier pages on 2026-12-17 (page copies dated Oct–Dec 2026; see `page_snapshot_date` per row).
- Moved into this repo: CSVs in `data/raw/`, `rag_chunks.jsonl` in `data/processed/`. Regenerated with `scripts/build_dataset.py`; output matched the original files.
