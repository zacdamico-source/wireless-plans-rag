# Wireless Plans RAG

A chat assistant that answers plain-English questions about current US phone plans and phones, with the price, the conditions behind it, and the date it was checked. It is built so that it never quotes a number it can't trace back to a carrier's own page.

> **Status:** early. Milestones 1 to 6 are done: dataset, exploration charts, glossary, 50 test questions, a Chroma search index with hybrid search (87% retrieval hit rate @5), and a free local model (qwen2.5:7b through Ollama) that writes cited, dated answers and gets 19 of 21 lookup, terms and out-of-scope questions right. Milestone 7 is done too: the price calculator + router answers all 15 price questions end to end (15/15 with qwen2.5:7b, against 6/15 for search-only). The milestone 8 demo app runs locally and has a public demo link (temporary tunnel; see [Hosted demo](#hosted-demo)).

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
| `data/source/glossary.md` | 12 | Plain-English explanations of wireless terms (premium data, deprioritization, BYOD and more) |
| `data/processed/rag_chunks.jsonl` | 103 | Ready-to-embed text: one chunk per plan, per device row and per glossary term, with metadata |

**Coverage:** Verizon, AT&T and T-Mobile postpaid; Verizon Prepaid, AT&T Prepaid, Visible, Mint Mobile, US Mobile, Cricket Wireless and Metro by T-Mobile. Discount versions (55+, military, student), business plans and tablet/watch/home internet plans are left out.

The full data dictionary and the caveats behind specific numbers (for example, how AutoPay prices were derived where a page didn't show them) are in [`data/README.md`](data/README.md). Refresh history is in [`data/CHANGELOG.md`](data/CHANGELOG.md).

Prices change often. Treat every number as true on its check date, and confirm with the carrier before buying. This project is not affiliated with any carrier.

## What the data shows

From [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb), using prices checked on 17 Dec 2026. Prices exclude taxes and per-line fees.

**Line count moves the price more than anything else.** On every big-three postpaid plan except Verizon Simplicity, a line costs 36% to 54% less on a 4-line account than on its own.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/price-per-line-by-lines-dark.png">
  <img alt="Line chart of postpaid price per line for 1 to 4 lines at Verizon, AT&T and T-Mobile. Every plan except Verizon Simplicity gets 36% to 54% cheaper per line at 4 lines." src="docs/images/price-per-line-by-lines-light.png">
</picture>

**Postpaid only looks expensive for one line.** The median postpaid plan is $72.50 for 1 line, against $45 for carrier-brand prepaid and $25 for MVNOs. On 4 lines the postpaid median falls to $45 a line.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/postpaid-vs-prepaid-dark.png">
  <img alt="Dot plot of plan prices. Median price per line: postpaid 1 line $72.50, postpaid on 4 lines $45, carrier-brand prepaid $45, prepaid MVNOs $25." src="docs/images/postpaid-vs-prepaid-light.png">
</picture>

**Big hotspot allowances are a postpaid premium feature.** Only four plans include 100 GB or more of high-speed hotspot, all at $90 a month or more. Prepaid tops out at 50 GB (Cricket Supreme Unlimited, $55), the same as AT&T Unlimited Extra 2.0 at $70.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hotspot-by-price-dark.png">
  <img alt="Scatter plot of high-speed hotspot GB against 1-line price. Plans with 100 GB or more all cost $90 or more; prepaid plans top out at 50 GB." src="docs/images/hotspot-by-price-light.png">
</picture>

## Retrieval scores

Scores from [`eval/run_eval.py`](eval/run_eval.py) on the 47 in-scope test questions (the 3 out-of-scope questions have no right chunk, so they're left out). A hit means the expected chunk is in the top 5; comparison and filter questions need **every** expected chunk in the top 5. Every run is saved in [`eval/results/`](eval/results/), with one row per run in [`runs.csv`](eval/results/runs.csv).

| Run (17 Dec 2026) | Hit rate @5 | MRR | Lookup | Price math | Comparison | Device | Glossary |
|---|---|---|---|---|---|---|---|
| **Hybrid (vector + BM25), filters v2, comparison split** (current default) | **87%** | 0.76 | 14/15 | 11/15 | 7/8 | 6/6 | 3/3 |
| Vector, filters v2, comparison split | 83% | 0.78 | 13/15 | 11/15 | 6/8 | 6/6 | 3/3 |
| Hybrid, filters v2, no split | 77% | 0.74 | 14/15 | 11/15 | 2/8 | 6/6 | 3/3 |
| Vector, filters v2, no split | 74% | 0.75 | 13/15 | 11/15 | 2/8 | 6/6 | 3/3 |
| First score: vector, filters v1 | 72% | 0.74 | 12/15 | 11/15 | 2/8 | 6/6 | 3/3 |
| Vector, no filters | 62% | 0.67 | 12/15 | 7/15 | 1/8 | 6/6 | 3/3 |
| Vector, plain ~300-token splitter | 47% | 0.34 | 11/15 | 7/15 | 0/8 | 1/6 | 3/3 |
| BM25 keywords only, filters v2 | 72% | 0.54 | 15/15 | 11/15 | 1/8 | 4/6 | 3/3 |

Filters v1 pull carrier, network and prepaid/postpaid from the question. Filters v2 add one rule: phone chunks are searched only when the question names a phone. The comparison split runs one search per side of "X vs Y", "X or Y" (when both sides name a brand) and "between X and Y", each with its own filter and without glossary chunks, then interleaves the two lists.

Embedding model for these runs: `all-MiniLM-L6-v2` (Chroma's built-in copy). The `bge-small-en-v1.5` run is next.

What this shows so far:

- **Chunking by entity beats a plain text splitter**: 62% vs 47% with no filters, and the right chunk ranks much higher (MRR 0.67 vs 0.34). The splitter cuts phone rows and plans in half, so device questions drop from 6/6 to 1/6.
- **Metadata filters add 10 points**, almost all on price questions, by keeping AT&T Prepaid out of an AT&T postpaid question.
- **Comparisons went from 2/8 to 7/8** once each side got its own search. Before that, the first plan's carrier filled all five places.
- **Keyword search gets every lookup right (15/15)** because questions name the plan, while vector search wins on phones. Fusing the two ranks (reciprocal rank fusion) keeps most of both.
- **Still missing:** "Verizon Prepaid Unlimited vs Unlimited Welcome" (the Welcome side names no carrier, and MiniLM ranks other "unlimited" plans above it), and price questions with no carrier to filter on ("cheapest plan with 50 GB of hotspot"), which pandas will answer in milestone 7.
- MiniLM reads only the first 256 tokens of a chunk, and half the plan chunks are longer, so features listed after the price table (hotspot, international) are partly invisible to it. bge-small reads 512.

## Price math scores

Milestone 7 answers price questions with code instead of asking the model to do arithmetic. [`pricing.py`](src/wireless_rag/pricing.py) joins `plan_pricing.csv` to `plans.csv` with pandas and works out totals, per-line prices, differences, yearly savings, the cheapest plan and plans under a budget, filtered by lines, AutoPay, carrier, network, prepaid or postpaid, and hotspot. [`router.py`](src/wireless_rag/router.py) sends each question to price math, search or both with keyword rules (router rules v1):

- **Price math:** money-only questions ("how much", "cheapest", "under $40"). The model gets the calculator's figures as source [1], plus the pages of the plans it priced, and is told to use the figures exactly.
- **Both:** money plus something else ("is the pro worth the extra money?"), or two plans compared. Search runs as usual, with the calculator's figures added as source [1].
- **Search:** everything else, including phones, glossary terms and plans the data doesn't cover (55+, business).

Scores from `python eval/run_eval.py --pricing` (no model or index needed), saved in [`runs.csv`](eval/results/runs.csv):

| Run (17 Dec 2026) | Price math right | Dollar figures | Right plans | Router |
|---|---|---|---|---|
| Price calculator + router v1 (no model) | **15/15** | 15/15 | 15/15 | 42/42 |
| End-to-end, qwen2.5:7b + router (18 Dec 2026) | **15/15** | 15/15 | 15/15 | — |
| End-to-end, same model, no router (milestone 6 baseline) | 6/15 | 6/15 | n/a | — |
| Milestone 5/6 search (best run above) | n/a | n/a | 11/15 | n/a |

"Right" means every expected dollar figure is in the calculator's answer to the cent and it's about the expected plans. The router column checks that every price question uses the calculator and that no lookup, phone, glossary or out-of-scope question is answered from it alone. Search alone found the right plan pages for 11 of the 15 price questions, so a search-only answer could get at most 11 right, and only if the model does the arithmetic correctly.

Caveat: the rules were written while looking at these 15 questions, so 15/15 is a best case. [`tests/test_pricing.py`](tests/test_pricing.py) checks the same rules on new wordings that aren't in the test set. The end-to-end score, with the local model writing the answer, comes from `python eval/run_eval.py --answers --types price_math` against the same command with `--no-router` (milestone 6).

End to end, the local model now gets 15/15 with the router on, with 100% citations, facts and figures; the same command with `--no-router` scores 6/15, because search alone finds the right plan pages for 11 of 15 but the model has to do the arithmetic. The answer step also checks the model's prose against the calculator and appends any plan or total it left out, so a list answer can't silently drop a plan and a per-line answer can't drop the total.

## Planned architecture

```
question ──> router ──┬──> price path:  pandas over plan_pricing.csv + plans.csv ──┐
                      │                                                          ├──> answer model ──> answer + sources + "as of" date
                      └──> search path: metadata filter + vector search (top 5) ─┘
```

- **Chunk by entity, not by token count.** One chunk per plan, per device row and per glossary term, so a plan's prices never get separated from its features.
- **Price math goes to pandas, explanations go to retrieval.** The language model only writes the answer from what those two hand it, which is what keeps the numbers right.
- **Every price answer cites** the carrier page and the date it was checked.

## Planned stack

| Stage | Choice |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (free, runs on a laptop CPU) |
| Vector store | Chroma, persistent local folder, with metadata filters |
| Price math | pandas |
| Answer model | A free local model through Ollama (no API key); Claude Haiku as an optional comparison run |
| Demo | Streamlit; the hosted demo shows retrieved sources and price tables only, since a local model can't run there |
| Evaluation | Hand-built scorer: retrieval hit rate @5, price accuracy, answer correctness, refusal rate, citation present |

## Repo layout

```
wireless-plans-rag/
├── README.md
├── requirements.txt
├── .env.example            # API key placeholder; real .env is gitignored
├── data/
│   ├── raw/                # plans.csv, plan_pricing.csv, devices.csv
│   ├── source/             # glossary.md (hand-written term explanations)
│   ├── processed/          # rag_chunks.jsonl
│   ├── README.md           # data dictionary and caveats
│   └── CHANGELOG.md        # what changed at each refresh
├── scripts/
│   ├── build_dataset.py    # values + glossary -> CSVs + chunks
│   ├── build_index.py      # chunks -> embeddings -> Chroma (upsert by id, deletes stale ids)
│   ├── ask.py              # ask a question from the terminal
│   └── check_ollama.py     # checks the Ollama setup step by step
├── src/wireless_rag/
│   ├── config.py           # paths, embedding model, top_k
│   ├── embed.py            # embeds chunks and questions
│   ├── store.py            # opens the Chroma collection
│   ├── keyword.py          # BM25 keyword scoring for hybrid search
│   ├── retrieve.py         # rule-based filters, comparison split, vector/BM25/hybrid search
│   ├── answer.py           # prompt + local Ollama model -> answer with citations and as-of date
│   ├── grade.py            # automatic checks on answers: numbers, facts, citations, refusals
│   ├── pricing.py          # price calculator over the CSVs (pandas)
│   ├── router.py           # sends a question to price math, search or both
│   ├── demo.py             # the demo app's logic: sidebar settings, search choice, one question end to end
│   └── memstore.py         # in-memory chunk store for keyword search when there's no index
├── vector_store/           # gitignored, rebuilt by build_index.py
├── docs/images/            # README charts, light and dark versions
├── app/                    # streamlit_app.py (the demo) and requirements.txt for a hosted copy
├── eval/                   # questions.jsonl, build_expected.py, run_eval.py, results/ (one CSV per run)
├── tests/                  # unit tests for answers, price math and the demo (no model needed)
└── notebooks/
    └── 01_explore.ipynb    # exploration charts (milestone 2)
```

Planned later: `scripts/diff_prices.py`.

## Quickstart

Requires Python 3.10 to 3.13 (3.12 is safest; the search packages don't support newer versions yet). The dataset build uses only the standard library. On a Mac, type `python3` wherever this README says `python` (or run the commands inside a virtual environment, where `python` works).

```bash
git clone <this repo>
cd wireless-plans-rag
python scripts/build_dataset.py
# 39 plans; 108 pricing rows; 52 device rows; 12 glossary entries
```

This rewrites the files in `data/raw/` and `data/processed/` from the values in the script and the entries in `data/source/glossary.md`. Running it twice produces identical files.

To rerun the exploration notebook and regenerate the charts in `docs/images/`:

```bash
pip install pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/01_explore.ipynb
```

To build the search index and score retrieval (milestone 5):

```bash
pip install sentence-transformers chromadb
python scripts/build_index.py      # embeds the chunks into vector_store/ (first run downloads bge-small-en-v1.5)
python eval/run_eval.py --compare  # scores hit rate @5 for vector and hybrid search, plus the splitter and BM25 baselines
# add --model all-MiniLM-L6-v2 to use Chroma's built-in MiniLM instead
```

Each run writes `eval/results/<date>_<run>.csv` (one row per question, with what came back and what was missing) and updates `eval/results/runs.csv`.

To try retrieval on your own question:

```python
import sys; sys.path.insert(0, "src")
from wireless_rag.retrieve import retrieve
hits, plan = retrieve("verizon unlimited plus vs t-mix more for 3 lines?")
print(plan.describe(), [h.id for h in hits])
```

### Asking questions (milestone 6)

The answer model is a free local model run by [Ollama](https://ollama.com), so no API key is needed. The default is `qwen2.5:7b` (about a 4.7 GB download; wants about 16 GB of RAM). On a smaller laptop, `llama3.2:3b` (about 2 GB) scores a little lower; see [Answer scores](#answer-scores). To use another model, pull it and change `ANSWER_MODEL` in `src/wireless_rag/config.py`, or pass `--answer-model`.

```bash
# 1. Install Ollama from https://ollama.com/download and open it (or run `ollama serve`)
ollama pull qwen2.5:7b
python scripts/check_ollama.py     # checks each step and says what to fix

# 2. Ask a question (needs the index from build_index.py)
python scripts/ask.py "How much hotspot do I get on AT&T Unlimited Premium 2.0?"
python scripts/ask.py --show-sources "what's an MVNO? is visible one?"

# 3. Score answers on the lookup, glossary and out-of-scope questions
python eval/run_eval.py --answers
python -m unittest discover tests   # unit tests, no model needed
```

How an answer is built: the question goes through the same hybrid search as above, the top 5 chunks are numbered and handed to the model with a short set of rules (use only these sources, cite each fact as [n], give prices with and without AutoPay, say whether taxes and fees are included, name the date checked, and say "I don't have that in my data." when the sources are silent). The code, not the model, then lists each cited source's carrier page and date under the answer, so a citation can only point at a page that was actually retrieved.

Answer checks (`src/wireless_rag/grade.py`): every expected dollar figure appears to the cent, every expected fact is found, at least one source is cited, and out-of-scope questions get a refusal with no price. Each run saves every answer next to its checks in `eval/results/<date>_answers_<model>.csv` and adds a line to `eval/results/answer_runs.csv`.

Claude Haiku is an optional comparison run (`--backend anthropic`, needs `ANTHROPIC_API_KEY` in `.env`); nothing depends on it.

### Answer scores

Three local models on the same 21 questions (15 lookup, 3 glossary, 3 out of scope), same retriever (bge-small-en-v1.5, hybrid search, top 5) and prompt, run on a MacBook Pro with 48 GB of RAM on 17 Dec 2026:

| Model | Correct | Lookup | Terms | Out of scope | Cites a source | Seconds per answer |
|---|---|---|---|---|---|---|
| **qwen2.5:7b** (default) | **19/21** | 14/15 | 3/3 | 2/3 | 100% | 5.0 |
| llama3.2:3b | 17/21 | 12/15 | 2/3 | 3/3 | 100% | 2.6 |
| qwen2.5:14b | 11/21 | 8/15 | 1/3 | 2/3 | 61% | 13.6 |

- **qwen2.5:7b** is the default: it gives the specific figures and cites every answer. Its two misses: on AT&T's debit-card AutoPay discount it gives the $5 but not the $10 for a bank account, and on an AT&T *business* plan question it quotes a consumer plan instead of saying business plans aren't in the data.
- **llama3.2:3b** is twice as fast and refuses correctly, but it mixes up plans with close names (it gave Verizon Unlimited Plus hotspot rules for Prepaid Unlimited Plus), quotes the wrong T-Mobile fee, and sometimes pastes source text.
- **qwen2.5:14b** writes correct facts but leaves out the [n] citations on a third of its answers, so those fail the check. Bigger isn't better here without a prompt tuned to it.

Per-question answers are in `eval/results/2026-12-17_answers_<model>.csv`.

## Demo app

A Streamlit page where you type a question (or click one of three examples) and see what the assistant answers from: the path the router picked, the price calculator's table when money is involved, and every source with its carrier page and the date it was checked. A banner says the prices are as of 17 Dec 2026.

It works in two modes and picks one by itself:

- **Answer mode** (your laptop, with Ollama running and `qwen2.5:7b` pulled): the local model writes a cited, dated answer above the sources. A switch in the sidebar turns it off.
- **Sources only** (no local model, for example a hosted copy): no model is called; the page shows the sources and price tables the model would answer from.

Search is hybrid (vector + BM25) when `scripts/build_index.py` has built the index on that machine, and keyword search (BM25) over `rag_chunks.jsonl` otherwise, which needs no index, no embedding model and no download. The sidebar filters (carrier, postpaid or prepaid, lines, AutoPay) fill in only what a question leaves out, so "Verizon vs T-Mobile" still compares both carriers when the sidebar says Visible.

### Run it on a Mac

From the repo folder, in the virtual environment you used for milestones 5 to 7:

```bash
git pull
pip install -r requirements.txt     # adds streamlit
python scripts/build_index.py       # only if vector_store/ isn't there yet
ollama pull qwen2.5:7b              # only if you haven't; open the Ollama app first
streamlit run app/streamlit_app.py  # opens http://localhost:8501 in your browser
```

The sidebar says which mode and search it is using. If it says no local model is running, open the Ollama app (or run `ollama serve`), wait about 10 seconds and press **R** in the page to rerun. Stop the app with Ctrl+C in the terminal.

### Demo checks

`python eval/check_demo.py` runs all 50 test questions through the same code the page uses (`src/wireless_rag/demo.py`) and checks what a visitor would see; `--search bm25` forces keyword search, as on a hosted copy, and `--answers` also has the local model write and grade every answer. Results go to `eval/results/<date>_demo_<search>.csv`.

| Run (18 Dec 2026) | Pages without errors | Expected chunks shown | Price tables right | Out of scope with no price shown | Answers right (`--answers`) |
|---|---|---|---|---|---|
| Hybrid (MiniLM index), sources only | 50/50 | 46/47 | 15/15 | 3/3 | — |
| Keyword only (no index, as hosted), sources only | 50/50 | 45/47 | 15/15 | 3/3 | — |
| Hybrid, answer mode (qwen2.5:7b) | 50/50 | 47/47 | 15/15 | 3/3 | **46/50** |

The answer-mode row has the local model write and grade every answer. The four misses are L15 (AT&T $5 debit-card vs $10 bank-account discount), C04 and C08 (comparison answers that miss a cited fact), and O02 (the business-plan question is not refused). Every page, source-set, price-table and out-of-scope check passes.

Since that run, questions about topics the data leaves out on purpose (business, 55+ and senior, military and first responder, student, teacher and nurse, home internet, hotspot devices) get a set reply without asking the model: "I don't have that in my data. It covers consumer phone plans only, and business plans aren't in it. Check AT&T's own site." The rules are `EXCLUDED_TOPICS` in `src/wireless_rag/answer.py`; tablets, watches and international stay with the model, since plan rows mention them. This fixes O02; rerun `python eval/check_demo.py --answers` on the Mac to confirm.

"Expected chunks shown" counts the plans the price calculator priced, which is why comparisons are 8/8 here against 7/8 for search alone. The one hybrid miss is L02 (Verizon Unlimited Welcome); keyword search misses two phone questions (D01, D03) instead. These runs used Chroma's built-in MiniLM, since the cloud machine they ran on couldn't download bge-small; on your Mac the page uses the bge-small index. The answer-mode run (`python eval/check_demo.py --answers`) needs your Mac.

### Hosted demo

A public demo link is running: <https://1fb5794f936ff5.app.lhr.life> — sources-only, keyword search, no local model. It is a temporary tunnel to the app on this machine, so the link only works while the Mac and the tunnel are running, and the address may rotate.

**Keep a public copy sources-only.** Start the app behind the tunnel with `WIRELESS_RAG_DEMO_SOURCES_ONLY=1`. Then it never checks or calls Ollama, even when the Ollama app is open on the same Mac, and the answer switch stays off for every visitor:

```bash
# stop the old app first (Ctrl+C in its terminal), then:
WIRELESS_RAG_DEMO_SOURCES_ONLY=1 WIRELESS_RAG_DEMO_SEARCH=bm25 streamlit run app/streamlit_app.py
```

The sidebar then reads "This public copy shows sources and price tables only." Leave the tunnel running; it points at port 8501 either way. Drop `WIRELESS_RAG_DEMO_SEARCH=bm25` to use the hybrid index on this Mac instead. For your own local use, start it without `WIRELESS_RAG_DEMO_SOURCES_ONLY` to get model answers.

For a permanent home, deploy the repo to [Streamlit Community Cloud](https://share.streamlit.io); the app needs no code changes:

1. **New app** → GitHub repo `zacdamico-source/wireless-plans-rag`, branch `main`, main file `app/streamlit_app.py` (it reads `app/requirements.txt`).
2. Private repos need a second GitHub authorization (a read-only deploy key); approve it.
3. Python 3.12, no secrets. On the hosted box there is no vector index, so the app uses keyword search and shows sources and price tables; the local-model toggle stays off. To make that explicit, add `WIRELESS_RAG_DEMO_SOURCES_ONLY = "1"` under the app's **Secrets** (Streamlit Cloud passes top-level secrets to the app as environment variables).

The sources-only path was verified end to end: `eval/check_demo.py --search bm25` → 50/50 pages, 15/15 price tables, 3/3 out-of-scope.

## Roadmap

- [x] **1. Repo and data.** Dataset in `data/`, build script reruns cleanly, first README.
- [x] **2. Explore.** Notebook charts: price per line by line count, prepaid vs postpaid, hotspot by price.
- [x] **3. Glossary.** 12 glossary chunks in `data/source/glossary.md` (premium data, deprioritization, AutoPay, BYOD, MVNO, 5G Ultra Wideband, hotspot throttling, Picks, Verizon plan perks, postpaid vs prepaid, taxes and fees, multi-line pricing).
- [x] **4. Test questions.** 50 questions in `eval/questions.jsonl` (15 lookup, 15 price math, 8 comparison, 6 device, 3 glossary, 3 out of scope), with expected answers computed from the CSVs by `eval/build_expected.py`. See [`eval/README.md`](eval/README.md).
- [x] **5. Index and retrieve.** Chunks embedded into Chroma with rule-based metadata filters; first score 72% hit rate @5, now 87% with hybrid search and per-side comparison search. Runs saved in `eval/results/`. See [Retrieval scores](#retrieval-scores).
- [x] **6. Answer.** Prompt and local Ollama answer model (qwen2.5:7b), with citations and the as-of date: 19/21 correct, lookup 14/15 and terms 3/3. See [Answer scores](#answer-scores).
- [x] **7. Price math.** `pricing.py` and the router: the calculator gets all 15 price questions right, and the end-to-end run with qwen2.5:7b gets 15/15, up from 6/15 search-only (see [Price math scores](#price-math-scores)).
- [x] **8. Demo.** Streamlit app with filters and sources, with a public demo link (temporary tunnel; permanent Streamlit Cloud steps in [Hosted demo](#hosted-demo)). The app runs locally in answer mode and sources-only mode.
- [ ] **9. Polish and refresh.** Architecture picture, scores table, demo GIF, and one full price refresh logged in the changelog.

## Results

Evaluation scores will go here once milestone 5 is done.
