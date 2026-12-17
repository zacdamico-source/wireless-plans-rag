# Wireless Plans RAG

A chat assistant that answers plain-English questions about current US phone plans and phones, with the price, the conditions behind it, and the date it was checked. It is built so that it never quotes a number it can't trace back to a carrier's own page.

> **Status:** early. Milestone 1 (repo and dataset) is done. Retrieval, the answer step, evaluation and the demo app are planned and not built yet; see [Roadmap](#roadmap).

## Why this project

Phone plan pricing is hard to compare: per-line prices change with line count, AutoPay discounts depend on how you pay, and every carrier words hotspot, "premium data" and fees differently. I've worked through these questions with customers on a retail sales floor, so this project pairs that domain knowledge with a data science workflow:

- a hand-built, sourced dataset that is refreshed on a schedule,
- a retriever for features and terms, plus a pricing calculator for the math,
- an evaluation set that measures how often the assistant is right.

## Questions it should handle

| Type | Example |
|---|---|
| Lookup | "How much hotspot does AT&T Unlimited Premium 2.0 include?" |
| Price math | "What's the cheapest plan for 4 lines with AutoPay that includes at least 50 GB of hotspot?" |
| Comparison | "Verizon Unlimited Plus vs T-Mobile T-Mix More for a family of 3?" |
| Filtered | "Which prepaid plans run on the Verizon network under $40?" |
| Devices | "What's the monthly payment on an iPhone 18 Pro at T-Mobile?" |
| Terms | "What does premium data mean, and what happens after it runs out?" |
| Out of scope | Business plans or a 55+ discount get "not in my data" instead of a guess. |

## The data

All figures were checked against carrier pages on **17 Dec 2026**. Every row keeps its `source_url`, `page_snapshot_date` and `date_checked`, and gaps are written down rather than guessed.

| File | Rows | What it holds |
|---|---|---|
| `data/raw/plans.csv` | 39 | One row per plan: features, AutoPay terms, fees, caveats, source |
| `data/raw/plan_pricing.csv` | 108 | Price per plan by line count, with and without AutoPay |
| `data/raw/devices.csv` | 52 | Retail and monthly price per phone per carrier |
| `data/processed/rag_chunks.jsonl` | 91 | Ready-to-embed text, one chunk per plan and per device row, with metadata |

**Coverage:** Verizon, AT&T and T-Mobile postpaid; Verizon Prepaid, AT&T Prepaid, Visible, Mint Mobile, US Mobile, Cricket Wireless and Metro by T-Mobile. Discount versions (55+, military, student), business plans and tablet/watch/home internet plans are left out.

The full data dictionary and the caveats behind specific numbers (for example, how AutoPay prices were derived where a page didn't show them) are in [`data/README.md`](data/README.md). Refresh history is in [`data/CHANGELOG.md`](data/CHANGELOG.md).

Prices change often. Treat every number as true on its check date, and confirm with the carrier before buying. This project is not affiliated with any carrier.

## Planned architecture

```
question ──> router ──┬──> price path:  pandas over plan_pricing.csv + plans.csv ──┐
                      │                                                          ├──> answer model ──> answer + sources + "as of" date
                      └──> search path: metadata filter + vector search (top 5) ─┘
```

- **Chunk by entity, not by token count.** One chunk per plan and per device row, so a plan's prices never get separated from its features.
- **Price math goes to pandas, explanations go to retrieval.** The language model only writes the answer from what those two hand it, which is what keeps the numbers right.
- **Every price answer cites** the carrier page and the date it was checked.

## Planned stack

| Stage | Choice |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (free, runs on a laptop CPU) |
| Vector store | Chroma, persistent local folder, with metadata filters |
| Price math | pandas |
| Answer model | Claude Haiku via the Anthropic API, with a local Ollama model as a no-key option |
| Demo | Streamlit |
| Evaluation | Hand-built scorer: retrieval hit rate @5, price accuracy, answer correctness, refusal rate, citation present |

## Repo layout

```
wireless-plans-rag/
├── README.md
├── requirements.txt
├── .env.example            # API key placeholder; real .env is gitignored
├── data/
│   ├── raw/                # plans.csv, plan_pricing.csv, devices.csv
│   ├── processed/          # rag_chunks.jsonl
│   ├── README.md           # data dictionary and caveats
│   └── CHANGELOG.md        # what changed at each refresh
├── scripts/
│   └── build_dataset.py    # values -> CSVs + chunks
├── src/wireless_rag/
│   └── config.py           # paths now; model names and top_k later
├── app/                    # Streamlit demo (milestone 8)
├── eval/                   # test questions and scored runs (milestones 4-5)
└── notebooks/              # exploration charts (milestone 2)
```

Planned later: `scripts/diff_prices.py`, `scripts/build_index.py`, `src/wireless_rag/{retrieve,pricing,router,answer}.py`, `app/streamlit_app.py`, `eval/questions.jsonl` and `eval/run_eval.py`.

## Quickstart

Requires Python 3.10 or newer. The dataset build uses only the standard library.

```bash
git clone <this repo>
cd wireless-plans-rag
python scripts/build_dataset.py
# 39 plans; 108 pricing rows; 52 device rows
```

This rewrites the files in `data/raw/` and `data/processed/` from the values in the script. Running it twice produces identical files.

## Roadmap

- [x] **1. Repo and data.** Dataset in `data/`, build script reruns cleanly, first README.
- [ ] **2. Explore.** Notebook charts: price per line by line count, prepaid vs postpaid, hotspot by price.
- [ ] **3. Glossary.** About 10 glossary chunks (premium data, deprioritization, AutoPay, BYOD, MVNO, 5G Ultra Wideband, hotspot throttling, Picks).
- [ ] **4. Test questions.** About 50 questions with expected answers, written before retrieval is built.
- [ ] **5. Index and retrieve.** Embed chunks into Chroma and score retrieval hit rate @5.
- [ ] **6. Answer.** Prompt and answer model, with citations and the as-of date.
- [ ] **7. Price math.** `pricing.py` and the router, scored on price accuracy against milestone 6.
- [ ] **8. Demo.** Streamlit app with filters and sources, hosted publicly.
- [ ] **9. Polish and refresh.** Architecture picture, scores table, demo GIF, and one full price refresh logged in the changelog.

## Results

Evaluation scores will go here once milestone 5 is done.
