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
