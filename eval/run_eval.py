"""Score retrieval on eval/questions.jsonl and save the run to eval/results/.

Metrics (out-of-scope questions are left out of the scores, since no chunk is right for them):
- hit@k: `any` rows need one expected chunk in the top k; `all` rows need every expected chunk.
- recall@k: share of a row's expected chunks found in the top k (shows partial credit on `all` rows).
- MRR@k: 1 / rank of the first expected chunk, 0 if none in the top k.

Each run writes eval/results/<date>_<run>.csv (one row per question, with the settings)
and adds or replaces its line in eval/results/runs.csv (one row per run).

    python eval/run_eval.py                              # default model: vector and hybrid, filters, comparison split
    python eval/run_eval.py --model all-MiniLM-L6-v2 --compare   # plus BM25 and plain-splitter baselines
"""
import argparse
import csv
import datetime as dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from wireless_rag import config  # noqa: E402
from wireless_rag.embed import embed_passages, embed_queries  # noqa: E402
from wireless_rag.retrieve import retrieve  # noqa: E402
from build_index import build, load_chunks  # noqa: E402

TYPE_ORDER = ["lookup", "price_math", "comparison", "device", "glossary"]


def load_questions():
    with open(config.QUESTIONS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_row(q, retrieved, k):
    expected = q["expected_chunk_ids"]
    top = retrieved[:k]
    found = [e for e in expected if e in top]
    if q["chunk_match"] == "all":
        hit = len(found) == len(expected)
    else:
        hit = bool(found)
    ranks = [top.index(e) + 1 for e in found]
    return {
        "hit": int(hit),
        "recall": len(found) / len(expected),
        "rr": 1 / min(ranks) if ranks else 0.0,
        "missing": [e for e in expected if e not in top],
    }


def summarize(rows):
    scored = [r for r in rows if r["chunk_match"] != "none"]
    out = {
        "questions_scored": len(scored),
        "hit_rate": sum(r["hit"] for r in scored) / len(scored),
        "recall": sum(r["recall"] for r in scored) / len(scored),
        "mrr": sum(r["rr"] for r in scored) / len(scored),
    }
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r["hit"])
    for t in TYPE_ORDER:
        hits = by_type.get(t, [])
        out[f"hit_{t}"] = f"{sum(hits)}/{len(hits)}"
    return out


# ---------- retrievers ----------

def entity_retriever(model, mode, use_filters, split, k, collection):
    def run(question):
        hits, plan = retrieve(question, top_k=k, use_filters=use_filters, model_name=model,
                              collection=collection, mode=mode, split_comparisons=split)
        return [h.id for h in hits], plan.describe() if (use_filters or split) else "off"

    return run


def vector_plain_split(model, k, window_chars=1200):
    """Baseline: ignore entity boundaries. Concatenate every chunk's text and cut it into
    ~1200-character windows (about 300 tokens), the way a default text splitter would.
    A window counts as every chunk it touches, taken in rank order until k chunk ids are
    collected, so both setups are scored on k chunk ids."""
    chunks = load_chunks()
    text, owners = "", []
    for c in chunks:
        start = len(text)
        text += c["text"] + "\n\n"
        owners.append((start, len(text), c["id"]))
    windows, pos = [], 0
    while pos < len(text):
        end = min(pos + window_chars, len(text))
        if end < len(text):  # break on whitespace like a text splitter
            space = text.rfind(" ", pos, end)
            end = space if space > pos else end
        ids = [cid for s, e, cid in owners if s < end and e > pos]
        windows.append((text[pos:end], ids))
        pos = end
    import numpy as np

    vecs = np.asarray(embed_passages([w for w, _ in windows], model))

    def run(question):
        qv = np.asarray(embed_queries([question], model)[0])
        retrieved = []
        for i in np.argsort(-(vecs @ qv)):
            for cid in windows[i][1]:
                if cid not in retrieved and len(retrieved) < k:
                    retrieved.append(cid)
            if len(retrieved) >= k:
                break
        return retrieved, "off"

    return run, len(windows)


# ---------- runner ----------

def run_one(name, settings, retriever, questions, k, date):
    rows = []
    for q in questions:
        retrieved, filt = retriever(q["question"])
        row = {"id": q["id"], "type": q["type"], "chunk_match": q["chunk_match"], "filters": filt,
               "retrieved": " | ".join(retrieved[:k])}
        if q["chunk_match"] == "none":
            row.update({"hit": "", "recall": "", "rr": "", "missing": ""})
        else:
            s = score_row(q, retrieved, k)
            row.update({"hit": s["hit"], "recall": round(s["recall"], 3), "rr": round(s["rr"], 3),
                        "missing": " | ".join(s["missing"])})
        rows.append(row)

    summary = summarize(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_q = config.RESULTS_DIR / f"{date}_{name}.csv"
    with open(per_q, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", *settings.keys(), *rows[0].keys()])
        w.writeheader()
        for r in rows:
            w.writerow({"date": date, **settings, **r})

    runs_path = config.RESULTS_DIR / "runs.csv"
    record = {"date": date, "run": name, **settings, **{k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in summary.items()}}
    existing = []
    if runs_path.exists():
        with open(runs_path, newline="", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if not (r["date"] == date and r["run"] == name)]
    fields = list(record.keys())
    with open(runs_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in existing + [record]:
            w.writerow(r)

    print(f"{name:34s} hit@{k} {summary['hit_rate']:.0%}  recall {summary['recall']:.0%}  MRR {summary['mrr']:.2f}  "
          + "  ".join(f"{t} {summary['hit_' + t]}" for t in TYPE_ORDER))
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Score retrieval hit rate on the test questions.")
    parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--compare", action="store_true",
                        help="also run the plain ~300-token splitter and BM25 keyword baselines")
    parser.add_argument("--date", default=dt.date.today().isoformat())
    args = parser.parse_args()

    questions = load_questions()
    slug = re.sub(r"[^a-z0-9]+", "-", args.model.split("/")[-1].lower()).strip("-")
    k = args.top_k
    collection = build(args.model, quiet=True)  # make sure the index matches the chunks file

    rules = config.FILTER_RULES

    def settings(retriever, model_label, chunking="entity", filters=True, split=False):
        return {"retriever": retriever, "embedding_model": model_label, "chunking": chunking, "top_k": k,
                "filters": "on" if filters else "off", "filter_rules": rules if filters else "n/a",
                "comparison_split": "on" if split else "off"}

    # (run name, retriever mode, filters, comparison split)
    runs = [
        (f"{slug}_entity_filters-on_rules-{rules}", "vector", True, False),
        (f"{slug}_entity_filters-off", "vector", False, False),
        (f"{slug}_entity_filters-on_rules-{rules}_split", "vector", True, True),
        (f"hybrid-{slug}_entity_filters-on_rules-{rules}", "hybrid", True, False),
        (f"hybrid-{slug}_entity_filters-on_rules-{rules}_split", "hybrid", True, True),
    ]
    if args.compare:
        runs += [
            (f"bm25_entity_filters-on_rules-{rules}", "bm25", True, False),
            ("bm25_entity_filters-off", "bm25", False, False),
        ]
    for name, mode, use_filters, split in runs:
        label = "none" if mode == "bm25" else args.model
        retriever_label = {"vector": "vector", "bm25": "bm25", "hybrid": "hybrid (vector + bm25, RRF)"}[mode]
        run_one(name, settings(retriever_label, label, filters=use_filters, split=split),
                entity_retriever(args.model, mode, use_filters, split, k, collection), questions, k, args.date)

    if args.compare:
        retr, n_windows = vector_plain_split(args.model, k)
        run_one(f"{slug}_plain-split_filters-off",
                settings("vector", args.model, chunking=f"plain ~300 tokens ({n_windows} windows)", filters=False),
                retr, questions, k, args.date)

if __name__ == "__main__":
    main()
