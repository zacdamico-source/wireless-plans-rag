"""Check the milestone 6 setup step by step and say what to fix.

    python scripts/check_ollama.py

Checks, in order: Python version, that this copy of the repo has the answer step,
that Ollama is running and reachable, that the answer model is pulled, and that the
model answers a one-line test prompt. Needs only the Python standard library.
"""
import json
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OK, FAIL = "[ok]  ", "[FIX] "


def main():
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        print(FAIL + "Python 3.10 or newer is needed. Install it from python.org and rerun.")
        return 1
    if sys.version_info >= (3, 14):
        print(FAIL + f"Python {platform.python_version()} is too new for the search packages (chromadb, torch "
              "have no builds for it yet, so pip installs an old chromadb that crashes). Use Python 3.12:")
        print("      brew install python@3.12 && rm -rf .venv && python3.12 -m venv .venv && "
              "source .venv/bin/activate && pip install -r requirements.txt")
        return 1

    try:
        from wireless_rag import config
        from wireless_rag.answer import ollama_base
    except ImportError as e:
        print(FAIL + f"This copy of the repo doesn't have the answer step ({e}). Run: git pull")
        return 1
    model = config.ANSWER_MODEL
    base = ollama_base()
    print(OK + f"repo is up to date enough; answer model in config.py: {model}")

    cli = shutil.which("ollama")
    print((OK + f"ollama command found: {cli}") if cli else
          ("[note] the `ollama` command isn't on PATH in this terminal. That's fine if the Ollama app is "
           "running; otherwise install it from https://ollama.com/download and open a new terminal."))

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local, so skip any proxy
    try:
        with opener.open(base + "/api/tags", timeout=10) as r:
            tags = json.load(r)
    except Exception as e:  # noqa: BLE001
        print(FAIL + f"can't reach Ollama at {base} ({e}).")
        print("      Open the Ollama app (or run `ollama serve` in another terminal), then rerun this check.")
        print("      If you set OLLAMA_HOST yourself, unset it or point it at this machine's Ollama.")
        return 1
    names = [m["name"] for m in tags.get("models", [])]
    print(OK + f"Ollama is running at {base}; models pulled: {', '.join(names) or 'none'}")

    wanted = model if ":" in model else model + ":latest"
    if wanted not in names:
        print(FAIL + f"the model {model} isn't pulled. Run: ollama pull {model}")
        if names:
            print(f"      Or use one you have: python scripts/ask.py --answer-model {names[0]} \"your question\"")
        return 1
    print(OK + f"{model} is pulled")

    print(f"...asking {model} a one-line test (the first call loads it, which can take a minute)")
    payload = {"model": model, "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
               "stream": False, "options": {"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX}}
    req = urllib.request.Request(base + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with opener.open(req, timeout=config.ANSWER_TIMEOUT_S) as r:
            reply = json.load(r)["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        print(FAIL + f"Ollama returned HTTP {e.code}: {body}")
        if "memory" in body.lower():
            print("      Not enough memory for this model. Close other apps, or try a smaller one: "
                  "ollama pull llama3.2:1b, then set ANSWER_MODEL to it in src/wireless_rag/config.py")
        return 1
    except Exception as e:  # noqa: BLE001
        print(FAIL + f"the test call failed after {time.perf_counter() - start:.0f}s ({e}).")
        return 1
    print(OK + f"model answered in {time.perf_counter() - start:.1f}s: {reply[:60]!r}")

    missing = [m for m in ("numpy", "chromadb") if not _has(m)]
    if missing:
        print(FAIL + f"Ollama works. The search step still needs: pip install {' '.join(missing)} sentence-transformers")
        return 1
    print(OK + "search packages installed")
    print("\nAll set. Next: python scripts/build_index.py, then python eval/run_eval.py --answers")
    return 0


def _has(module):
    import importlib.util

    return importlib.util.find_spec(module) is not None


if __name__ == "__main__":
    sys.exit(main())
