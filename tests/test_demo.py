"""Tests for the demo app's logic (milestone 8). No model, index or network needed.

    python -m unittest discover tests

Uses keyword search over the chunks file (no index) and a tiny fake Ollama server, so the
sources-only path and the answer path are both exercised. The Streamlit page itself is
smoke-tested with streamlit's AppTest when streamlit is installed.
"""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wireless_rag import config, demo  # noqa: E402
from wireless_rag.memstore import ChunkStore, matches  # noqa: E402
from wireless_rag.pricing import parse_query  # noqa: E402
from wireless_rag.retrieve import Filters, extract_filters, fill_filters, retrieve  # noqa: E402


def questions():
    with open(config.QUESTIONS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class FakeOllama(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self._json({"models": [{"name": "qwen2.5:7b"}, {"name": "llama3.2:3b"}]})

    posts = 0  # how many times the model was asked

    def do_POST(self):  # noqa: N802
        FakeOllama.posts += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        self._json({"message": {"role": "assistant", "content": "It's $160 a month for 4 lines [1], as of 2026-12-17."},
                    "done": True})

    def _json(self, obj):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def log_message(self, *args):
        pass


class MemStoreTests(unittest.TestCase):
    def test_where_matches_like_chroma(self):
        meta = {"type": "plan", "carrier": "AT&T", "brand_type": "Postpaid", "network": "AT&T"}
        glossary = {"type": "glossary"}
        where = extract_filters("how much hotspot on at&t premium 2.0?").to_where()
        self.assertTrue(matches(meta, where))
        self.assertTrue(matches(glossary, where))  # glossary always allowed
        self.assertFalse(matches({**meta, "carrier": "Verizon"}, where))
        self.assertFalse(matches({"type": "device", "carrier": "AT&T"}, where))  # no phones named
        no_glossary = extract_filters("at&t premium 2.0").to_where(include_glossary=False)
        self.assertFalse(matches(glossary, no_glossary))
        self.assertTrue(matches(meta, None))

    def test_store_filters_and_counts(self):
        store = ChunkStore()
        self.assertGreater(store.count(), 90)
        got = store.get(include=["metadatas"], where={"type": "glossary"})
        self.assertTrue(got["ids"] and all(i.startswith("glossary::") for i in got["ids"]))

    def test_keyword_search_runs_without_index(self):
        hits, _ = retrieve("How much hotspot do I get on AT&T Unlimited Premium 2.0?",
                           collection=ChunkStore(), mode="bm25")
        self.assertIn("plan::att_premium_2", [h.id for h in hits])
        self.assertEqual(len(hits), config.TOP_K)


class SettingsTests(unittest.TestCase):
    def test_question_wins_over_sidebar(self):
        f = fill_filters(extract_filters("verizon unlimited plus hotspot?"),
                         Filters(carriers=["Visible"], brand_types=["Prepaid"]))
        self.assertEqual(f.carriers, ["Verizon"])  # named in the question
        self.assertEqual(f.brand_types, ["Prepaid"])  # not named, so the sidebar fills it

    def test_sidebar_fills_blank_parts(self):
        f = fill_filters(extract_filters("which plans have the most hotspot?"), Filters(carriers=["T-Mobile"]))
        self.assertEqual(f.carriers, ["T-Mobile"])

    def test_no_defaults_changes_nothing(self):
        q = "Verizon Unlimited Plus vs T-Mobile T-Mix More for a family of 3?"
        a, _ = retrieve(q, collection=ChunkStore(), mode="bm25")
        b, _ = retrieve(q, collection=ChunkStore(), mode="bm25", defaults=None)
        self.assertEqual([h.id for h in a], [h.id for h in b])

    def test_price_settings(self):
        s = demo.Settings(lines=4, autopay=False)
        pq = demo.apply_settings(parse_query("how much is T-Mix More?"), s)
        self.assertEqual(pq.lines, [4])
        self.assertIs(pq.autopay, False)
        pq = demo.apply_settings(parse_query("how much is T-Mix More for 2 lines with autopay?"), s)
        self.assertEqual(pq.lines, [2])  # the question's own line count wins
        self.assertIs(pq.autopay, True)

    def test_sidebar_carrier_turns_bare_price_question_into_a_list(self):
        pq = demo.apply_settings(parse_query("how much a month for one line?"), demo.Settings(carriers=["Cricket Wireless"]))
        self.assertEqual(pq.intent, "price_list")

    def test_out_of_scope_ignores_sidebar(self):
        pq = demo.apply_settings(parse_query("55+ plan prices?"), demo.Settings(carriers=["T-Mobile"], lines=2))
        self.assertIsNone(pq.intent)
        self.assertEqual(pq.lines, [])


class DemoRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = demo._keyword_engine()
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.old_host = config.OLLAMA_HOST
        config.OLLAMA_HOST = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        config.OLLAMA_HOST = cls.old_host

    def test_all_50_questions_sources_only(self):
        for q in questions():
            with self.subTest(q["id"]):
                res = demo.run(q["question"], engine=self.engine)
                self.assertTrue(res.sources)
                self.assertIsNone(res.answer)
                if q["type"] == "price_math":
                    self.assertTrue(res.price_rows(), "price questions show a table")
                if q["type"] == "out_of_scope":
                    self.assertEqual(res.price_rows(), [], "never a plan price for out-of-scope questions")

    def test_price_question_table(self):
        res = demo.run(demo.EXAMPLES[1], engine=self.engine)
        self.assertEqual(res.route.kind, "both")
        self.assertEqual(res.price_rows()[0]["Plan"], "AT&T Unlimited Extra 2.0")
        self.assertEqual(res.price_rows()[0]["Total a month"], "$160.00")
        self.assertEqual(res.sources[0].id, "pricing::calculator")

    def test_ollama_status(self):
        self.assertTrue(demo.ollama_status("qwen2.5:7b")[0])
        ready, msg = demo.ollama_status("not-pulled:1b")
        self.assertFalse(ready)
        self.assertIn("ollama pull not-pulled:1b", msg)

    def test_ollama_not_running(self):
        old = config.OLLAMA_HOST
        config.OLLAMA_HOST = "http://127.0.0.1:9"  # nothing listens here
        try:
            ready, msg = demo.ollama_status(timeout=0.5)
        finally:
            config.OLLAMA_HOST = old
        self.assertFalse(ready)
        self.assertIn("sources and price tables only", msg)

    def test_answer_with_local_model(self):
        res = demo.run(demo.EXAMPLES[1], engine=self.engine, answer_backend="ollama", answer_model="qwen2.5:7b")
        self.assertEqual(res.answer_error, "")
        self.assertEqual(res.answer.cited, [1])
        self.assertEqual(res.answer.route, "both")

    def test_left_out_topics_get_the_set_reply_without_the_model(self):
        for question, carrier in [("What's the best AT&T business plan for my 5-person company?", "AT&T"),
                                  ("do you have the 55+ plan prices for T-Mobile?", "T-Mobile"),
                                  ("how much is verizon home internet?", "Verizon")]:
            before = FakeOllama.posts
            res = demo.run(question, engine=self.engine, answer_backend="ollama", answer_model="qwen2.5:7b")
            self.assertEqual(FakeOllama.posts, before, question)  # the model wasn't asked
            self.assertTrue(res.answer.set_reply)
            self.assertTrue(res.answer.text.startswith("I don't have that in my data."))
            self.assertIn(f"Check {carrier}'s own site.", res.answer.text)
            self.assertNotRegex(res.answer.text, r"\$\s?\d")
            self.assertEqual(res.answer.cited, [])
        # in-scope questions still go to the model
        before = FakeOllama.posts
        res = demo.run(demo.EXAMPLES[1], engine=self.engine, answer_backend="ollama", answer_model="qwen2.5:7b")
        self.assertEqual(FakeOllama.posts, before + 1)
        self.assertFalse(res.answer.set_reply)

    def test_sources_only_setting_blocks_the_model(self):
        # Ollama is running (the fake server) but the public-copy setting wins.
        os.environ["WIRELESS_RAG_DEMO_SOURCES_ONLY"] = "1"
        try:
            self.assertTrue(demo.sources_only())
            self.assertEqual(demo.ollama_status("qwen2.5:7b"), (False, demo.SOURCES_ONLY_MESSAGE))
            res = demo.run(demo.EXAMPLES[1], engine=self.engine, answer_backend="ollama", answer_model="qwen2.5:7b")
            self.assertIsNone(res.answer)
            self.assertEqual(res.answer_error, "")
            self.assertTrue(res.sources)
        finally:
            del os.environ["WIRELESS_RAG_DEMO_SOURCES_ONLY"]
        self.assertFalse(demo.sources_only())
        self.assertTrue(demo.ollama_status("qwen2.5:7b")[0])


try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit not installed: skip the page test
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit isn't installed")
class PageTests(unittest.TestCase):
    def test_page_runs_and_answers_an_example(self):
        import os

        os.environ["WIRELESS_RAG_DEMO_SEARCH"] = "bm25"
        try:
            at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            at.button(key="example_1").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.dataframe), 1)
            at.chat_input[0].set_value("What's an MVNO? is visible one?").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 4)
        finally:
            del os.environ["WIRELESS_RAG_DEMO_SEARCH"]

    def test_sources_only_page_keeps_the_switch_off(self):
        import os

        os.environ["WIRELESS_RAG_DEMO_SEARCH"] = "bm25"
        os.environ["WIRELESS_RAG_DEMO_SOURCES_ONLY"] = "true"
        try:
            at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertFalse(at.toggle[0].value)
            self.assertTrue(at.toggle[0].disabled)
            self.assertTrue(any(demo.SOURCES_ONLY_MESSAGE in c.value for c in at.sidebar.caption))
        finally:
            del os.environ["WIRELESS_RAG_DEMO_SEARCH"]
            del os.environ["WIRELESS_RAG_DEMO_SOURCES_ONLY"]


if __name__ == "__main__":
    unittest.main()
