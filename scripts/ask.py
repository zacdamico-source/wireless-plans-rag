"""Ask the assistant a question from the terminal (milestone 6).

    python scripts/ask.py "How much hotspot do I get on AT&T Unlimited Premium 2.0?"
    python scripts/ask.py --show-sources "what's an MVNO?"         # also print the retrieved chunks
    python scripts/ask.py --answer-model qwen2.5:7b "..."          # another model you've pulled in Ollama
    python scripts/ask.py --backend anthropic "..."                # optional Claude Haiku comparison

Needs the search index (python scripts/build_index.py) and, for the default backend,
Ollama running with the answer model pulled (ollama pull llama3.2:3b).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wireless_rag import config  # noqa: E402
from wireless_rag.answer import answer  # noqa: E402
from wireless_rag.retrieve import retrieve  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Answer a phone-plan question from the dataset.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--backend", default=config.ANSWER_BACKEND, choices=["ollama", "anthropic", "stub"])
    parser.add_argument("--answer-model", default=None, help=f"default: {config.ANSWER_MODEL} for ollama")
    parser.add_argument("--embedding", default=config.EMBEDDING_MODEL, help="embedding model used to build the index")
    parser.add_argument("--show-sources", action="store_true", help="print the retrieved chunks too")
    args = parser.parse_args()

    question = " ".join(args.question)
    hits, plan = retrieve(question, model_name=args.embedding)
    if args.show_sources:
        print(f"Filters: {plan.describe()}")
        for i, h in enumerate(hits, start=1):
            print(f"  [{i}] {h.id}")
        print()
    try:
        ans = answer(question, hits=hits, backend=args.backend, model=args.answer_model)
    except RuntimeError as e:
        sys.exit(str(e))
    print(ans.render())
    print(f"\n({ans.backend}:{ans.model}, {ans.seconds:.1f}s)")


if __name__ == "__main__":
    main()
