# Evaluation set

`questions.jsonl` holds 50 test questions with expected answers, written before retrieval was built so the scores in later milestones are honest. Questions are worded the way customers ask in a store: casual, with line counts, AutoPay, network and budget limits.

## Rebuilding

Every expected price is computed with pandas from `data/raw/*.csv` by `build_expected.py`, never typed by hand. After a data refresh:

```bash
python eval/build_expected.py
# 50 questions -> eval/questions.jsonl; mix {...}
```

The script stops with an error, and writes nothing, if:

- an `expected_chunk_id` is missing from `data/processed/rag_chunks.jsonl`,
- an `expected_fact` no longer appears in the text of its expected chunks (a feature changed at the refresh),
- the type mix or the ids are off.

Some feature wording in comparison answers is written by hand around the computed figures, so read the `git diff` of `questions.jsonl` after a refresh.

## Scoring retrieval (milestone 5)

```bash
python eval/run_eval.py              # default embedding model: vector and hybrid, filters on/off, comparison split on/off
python eval/run_eval.py --compare    # also the plain ~300-token splitter and BM25 keyword baselines
python eval/run_eval.py --model all-MiniLM-L6-v2 --compare
```

- **hit@5:** `any` rows need one expected chunk in the top 5; `all` rows need every expected chunk.
- **recall@5:** share of a row's expected chunks found in the top 5 (partial credit on `all` rows).
- **MRR@5:** 1 / rank of the first expected chunk, 0 if none is in the top 5.
- Out-of-scope rows are left out of the scores; their retrieved chunks are still saved for the refusal check in milestone 6.
- The plain-splitter baseline cuts the joined chunk text into ~1,200-character windows. A window counts as every chunk it touches, taken in rank order until 5 chunk ids are collected.
- Search is exact over the filtered chunks, so reruns give identical results.
- Run names and `runs.csv` record the settings: retriever (vector, bm25, hybrid), filters and which rule set (`filter_rules`, see `FILTER_RULES` in `src/wireless_rag/config.py`), and `comparison_split`. Bump `FILTER_RULES` when the rules change, so older runs stay comparable.
- The comparison split and filter rules are general rules about how customers phrase questions (" vs ", "between X and Y", brand names), not lookups of the test answers.

Each run writes `results/<date>_<run>.csv` with one row per question (filters used, retrieved ids, hit, recall, reciprocal rank, missing ids) and adds or replaces its row in `results/runs.csv`.

## Scoring answers (milestone 6)

```bash
python eval/run_eval.py --answers                          # local Ollama model (default llama3.2:3b)
python eval/run_eval.py --answers --answer-model qwen2.5:7b
python eval/run_eval.py --answers --backend stub --no-save  # plumbing check, no model
```

Answer mode runs the 15 lookup, 3 glossary and 3 out-of-scope questions (`--types` to change), retrieving with the default settings. Checks, from `src/wireless_rag/grade.py`:

- **numbers_ok:** every `expected_numbers` figure appears in the answer, to the cent, except one the question already states ("Is the $25 Visible plan...").
- **facts_ok:** every `expected_facts` entry is found (its numbers with units, and its words matched on their first 5 letters, plus a short synonym list).
- **citation_present:** the answer cites at least one retrieved source as `[n]`; **cites_expected_chunk:** one of them is an expected chunk.
- **hedged:** the answer says the detail is "not stated" or "not mentioned". Every in-scope question has its answer in the data, so a hedge fails even when the right figure appears nearby.
- **correct:** in scope, numbers and facts found, a citation, no refusal and no hedge. Out of scope, a refusal ("I don't have that in my data.") with no dollar figure.

The checks are strict on purpose. Every answer is saved next to its checks in `results/<date>_answers_<model>.csv`, so a fail can be read and judged by hand. The reference answers in `questions.jsonl` pass the checks (see `tests/test_answer.py`).

## Mix

| Type | Count | What it tests |
|---|---|---|
| `lookup` | 15 | One feature of one plan: hotspot, video, Picks, fees, international |
| `price_math` | 15 | Totals by line count, AutoPay on or off, differences, yearly savings, cheapest-under-a-budget filters |
| `comparison` | 8 | Two plans side by side, price plus the features that separate them |
| `device` | 6 | Phone retail and monthly payments, storage tiers, term length |
| `glossary` | 3 | Plain-English explanation of a term |
| `out_of_scope` | 3 | Things the data leaves out (55+, business, home internet); the right answer is a polite "not in my data" |

## Fields

| Field | Meaning |
|---|---|
| `id` | `L01`-`L15` lookup, `P` price math, `C` comparison, `D` device, `G` glossary, `O` out of scope |
| `type` | One of the six types above |
| `question` | As a customer would ask it |
| `expected_answer` | Reference answer in plain English, for judging correctness |
| `expected_numbers` | Dollar figures the answer must contain (price accuracy check; match to the cent) |
| `expected_facts` | Short non-dollar strings the answer should contain, such as `100 GB` or `128 Kbps`; also checked against the chunk text at build time |
| `expected_chunk_ids` | Chunks retrieval should return in the top 5 |
| `chunk_match` | `any`: one of the listed chunks is enough (e.g. any Mint plan for "what network is Mint on"). `all`: every listed chunk is needed (comparisons, filters). `none`: out of scope, no chunk should be cited |
| `notes` | Grading guidance and data caveats behind the answer |
| `data_as_of` | Check date of the data the answers were computed from |

## Pricing conventions

- "With AutoPay" uses the AutoPay columns. Verizon myPlan at 3 or 4 lines uses the price after the account credit, since that is what the bill shows; the list price is mentioned in the answer.
- Promo prices (`price_basis == "as_shown_promo"`, promo codes, new-customer first terms) are not used unless the question asks for them.
- AT&T's 5-line row covers 5 and 6 lines. AT&T prices include the $5/line bring-your-own-phone credit and the full $10 bank AutoPay discount.
- The lowest one-line price is the AutoPay price where shown, otherwise the listed price; for Mint that is the 12-month term, for US Mobile the first-year annual price / 12.
- For "at least N GB of hotspot", hotspot that is unlimited but speed-capped from the first GB (e.g. "Unlimited at up to 10 Mbps") does not count.
- Taxes and carrier fees are excluded unless the plan includes them; answers say so.
