"""Run all 50 test questions through the demo app's logic (milestone 8) and check what a visitor would see.

    python eval/check_demo.py                      # sources-only mode, the search this machine has
    python eval/check_demo.py --search bm25        # keyword search only, as on a hosted copy with no index
    python eval/check_demo.py --answers            # also have the local Ollama model write each answer

It uses src/wireless_rag/demo.py, the same code the Streamlit page calls, with no sidebar
filters set. For each question it checks:

- the page shows sources without an error;
- hit: the expected chunks are among the sources shown (same rule as run_eval.py: `all` rows need
  every expected chunk), counting the plans the price calculator priced;
- price questions: the page shows a price table, every expected dollar figure is in the
  calculator's text to the cent, it is about the expected plans, and the router sent it to price math;
- out-of-scope questions (business, 55+): no price table, so the page never quotes a plan price for them;
- with --answers: the same answer checks as `run_eval.py --answers` (src/wireless_rag/grade.py).

Writes eval/results/<date>_demo_<search>[_answers-<model>].csv, one row per question.
"""
import argparse
import csv
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import load_questions, route_ok, score_pricing, score_row  # noqa: E402

from wireless_rag import config, demo  # noqa: E402

TYPES = ["lookup", "price_math", "comparison", "device", "glossary", "out_of_scope"]


def check(q, res):
    found = res.found_chunk_ids()
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "route": res.route.kind,
           "sources_shown": len(res.sources), "error": res.answer_error,
           "price_table_rows": len(res.price_rows()), "sources": " | ".join(s.id for s in res.sources),
           "seconds": round(res.seconds, 3)}
    if q["type"] != "out_of_scope":
        s = score_row(q, found, len(found))
        row["hit"] = s["hit"]
        row["missing_chunks"] = " | ".join(c for c in q["expected_chunk_ids"] if c not in found)
    ok = bool(res.sources) and not res.answer_error
    if q["type"] == "price_math":
        p = score_pricing(q, res.route)
        row.update({"route_ok": bool(route_ok(q, res.route.kind)), "price_numbers_ok": p["numbers_ok"],
                    "price_plans_ok": p["plans_ok"],
                    "price_missing": " | ".join(f"${v:.2f}" for v in p["missing"])})
        ok = ok and row["route_ok"] and p["numbers_ok"] and p["plans_ok"] and row["price_table_rows"] > 0
    if q["type"] == "out_of_scope":
        row["no_price_shown"] = row["price_table_rows"] == 0
        ok = ok and row["no_price_shown"]
    row["page_ok"] = ok
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--search", choices=["auto", "bm25"], default="auto",
                        help="auto: hybrid if this machine has the index, else keyword; bm25: keyword only")
    parser.add_argument("--answers", action="store_true", help="have the local model write answers (needs Ollama)")
    parser.add_argument("--backend", default="ollama", choices=["ollama", "stub"])
    parser.add_argument("--answer-model", default=config.ANSWER_MODEL)
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    engine = demo._keyword_engine("chosen with --search bm25") if args.search == "bm25" else demo.find_search_engine()
    print(f"Search: {engine.label}. {engine.note}".strip())
    backend = args.backend if args.answers else None
    model = (args.answer_model if backend == "ollama" else backend) if backend else None
    if backend == "ollama":
        ready, msg = demo.ollama_status(args.answer_model)
        if not ready:
            sys.exit(msg + " Run python scripts/check_ollama.py.")

    rows = []
    for q in load_questions():
        res = demo.run(q["question"], demo.Settings(), engine, backend, model if backend == "ollama" else None)
        row = check(q, res)
        if backend and res.answer:
            from wireless_rag.grade import grade

            g = grade(q, res.answer)
            row.update({"answer": res.answer.text, "answer_correct": g["correct"],
                        "answer_seconds": round(res.answer.seconds, 1)})
        rows.append(row)
        print(f"{q['id']:4s} {'ok  ' if row['page_ok'] else 'FAIL'} {res.route.kind:6s} "
              f"hit={row.get('hit', '-')} table={row['price_table_rows']} {q['question'][:70]}")

    in_scope = [r for r in rows if r["type"] != "out_of_scope"]
    by_type = Counter(r["type"] for r in rows)
    hits = Counter(r["type"] for r in in_scope if r["hit"])
    page = Counter(r["type"] for r in rows if r["page_ok"])
    print(f"\nPages that worked: {sum(page.values())}/{len(rows)}  ("
          + ", ".join(f"{t} {page[t]}/{by_type[t]}" for t in TYPES) + ")")
    print(f"Expected chunks shown: {sum(hits.values())}/{len(in_scope)}  ("
          + ", ".join(f"{t} {hits[t]}/{by_type[t]}" for t in TYPES if t != "out_of_scope") + ")")
    price = [r for r in rows if r["type"] == "price_math"]
    print(f"Price tables right: {sum(r['page_ok'] for r in price)}/{len(price)}; "
          f"out-of-scope with no price shown: {sum(r['no_price_shown'] for r in rows if r['type'] == 'out_of_scope')}"
          f"/{by_type['out_of_scope']}; average {sum(r['seconds'] for r in rows) / len(rows):.2f}s a question")
    if backend:
        answered = [r for r in rows if "answer_correct" in r]
        print(f"Answers right ({model}): {sum(r['answer_correct'] for r in answered)}/{len(answered)}")

    if not args.no_save:
        name = f"demo_{'hybrid-' + engine.model_name.split('/')[-1].lower() if engine.mode == 'hybrid' else 'bm25'}"
        if backend:
            name += "_answers-" + re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
        out = config.RESULTS_DIR / f"{args.date}_{name}.csv"
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["date", "search", *fields])
            w.writeheader()
            for r in rows:
                w.writerow({"date": args.date, "search": engine.label, **r})
        print(f"Saved {out.relative_to(ROOT)}")
    return 0 if all(r["page_ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
