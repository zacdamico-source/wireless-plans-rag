"""Tests for the answer step and its checks. No model, index or network needed.

    python -m unittest discover tests

A tiny fake Ollama server stands in for the real one, so the HTTP call, prompt, citation
parsing, source list and grading are all exercised end to end.
"""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wireless_rag import answer as ans_mod  # noqa: E402
from wireless_rag import config  # noqa: E402
from wireless_rag.grade import grade, has_fact, has_number  # noqa: E402


class FakeHit:
    def __init__(self, chunk):
        self.id, self.text, self.metadata, self.distance = chunk["id"], chunk["text"], chunk["metadata"], 0.0


def load_hits(*ids):
    chunks = {}
    with open(config.RAG_CHUNKS, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            chunks[c["id"]] = c
    return [FakeHit(chunks[i]) for i in ids]


class FakeOllama(BaseHTTPRequestHandler):
    reply = ""
    last_request = None

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.last_request = (self.path, body)
        if body["model"] == "missing-model":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model \\"missing-model\\" not found, try pulling it first"}')
            return
        out = json.dumps({"message": {"role": "assistant", "content": FakeOllama.reply}, "done": True})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *args):
        pass


class AnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.old_host = config.OLLAMA_HOST
        config.OLLAMA_HOST = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        config.OLLAMA_HOST = cls.old_host

    def test_lookup_answer_cites_and_dates(self):
        hits = load_hits("plan::att_premium_2", "glossary::hotspot-throttling")
        FakeOllama.reply = ("AT&T Unlimited Premium 2.0 includes 100 GB of hotspot per line, then 128 Kbps [1], "
                            "as of 2026-12-17.")
        a = ans_mod.answer("How much hotspot on AT&T Unlimited Premium 2.0?", hits=hits, backend="ollama",
                           model="llama3.2:3b")
        path, body = FakeOllama.last_request
        self.assertEqual(path, "/api/chat")
        self.assertEqual(body["model"], "llama3.2:3b")
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["num_ctx"], config.OLLAMA_NUM_CTX)
        self.assertIn("[1] AT&T Unlimited Premium 2.0", body["messages"][1]["content"])
        self.assertEqual(a.cited, [1])
        rendered = a.render()
        self.assertIn("checked 2026-12-17", rendered)
        self.assertIn("att.com", rendered)
        self.assertNotIn("glossary::", rendered)  # only cited sources are listed

        q = {"type": "lookup", "expected_numbers": [], "expected_facts": ["100 GB", "128 Kbps"],
             "expected_chunk_ids": ["plan::att_premium_2"]}
        g = grade(q, a)
        self.assertTrue(g["correct"], g)
        self.assertTrue(g["cited_expected"])

    def test_uncited_answer_fails(self):
        FakeOllama.reply = "It includes 100 GB then 128 Kbps."
        a = ans_mod.answer("hotspot?", hits=load_hits("plan::att_premium_2"), backend="ollama", model="m")
        self.assertEqual(a.cited, [])
        self.assertIn("not cited", a.render())
        q = {"type": "lookup", "expected_numbers": [], "expected_facts": ["100 GB"], "expected_chunk_ids": []}
        self.assertFalse(grade(q, a)["correct"])

    def test_out_of_scope_refusal(self):
        # tablets aren't a set-reply topic, so the model answers and the grader judges it
        FakeOllama.reply = ans_mod.NO_ANSWER + " Check T-Mobile's site for tablet plan prices."
        a = ans_mod.answer("tablet plan prices?", hits=load_hits("plan::tmo_tmix_more"), backend="ollama", model="m")
        q = {"type": "out_of_scope", "expected_numbers": [], "expected_facts": [], "expected_chunk_ids": []}
        self.assertTrue(grade(q, a)["correct"])
        FakeOllama.reply = "The tablet plan is $20 a month [1]."
        a = ans_mod.answer("tablet plan prices?", hits=load_hits("plan::tmo_tmix_more"), backend="ollama", model="m")
        self.assertFalse(grade(q, a)["correct"])

    def test_left_out_topic_gets_the_set_reply(self):
        FakeOllama.reply = "The 55+ plan is $45 a line [1]."  # would be wrong; the model must not be used
        a = ans_mod.answer("55+ prices at T-Mobile?", hits=load_hits("plan::tmo_tmix_more"), backend="ollama", model="m")
        self.assertTrue(a.set_reply)
        self.assertEqual(a.text, ans_mod.NO_ANSWER + " It covers consumer phone plans only, and 55+ and senior "
                                 "plans aren't in it. Check T-Mobile's own site.")
        q = {"type": "out_of_scope", "expected_numbers": [], "expected_facts": [], "expected_chunk_ids": []}
        self.assertTrue(grade(q, a)["correct"])

    def test_excluded_topic_rules(self):
        for question, topic in [
            ("What's the best AT&T business plan for my 5-person company?", "business plans"),
            ("plans for my small business", "business plans"),
            ("do you have the 55+ plan prices for T-Mobile?", "55+ and senior plans"),
            ("senior discount at verizon?", "55+ and senior plans"),
            ("does t-mobile have a military discount", "military, veteran and first responder plans"),
            ("how much is verizon home internet?", "home internet plans"),
        ]:
            self.assertEqual(ans_mod.excluded_topic(question), topic, question)
        for question in ["Which company is cheapest for 4 lines?", "does premium 2.0 give a tablet discount?",
                         "business travel to Mexico on T-Mobile, is international included?",
                         "How much hotspot do I get on AT&T Unlimited Premium 2.0?"]:
            self.assertEqual(ans_mod.excluded_topic(question), "", question)

    def test_no_eval_question_in_scope_gets_the_set_reply(self):
        import json

        with open(Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl", encoding="utf-8") as f:
            qs = [json.loads(line) for line in f if line.strip()]
        hit = {q["id"] for q in qs if ans_mod.excluded_topic(q["question"])}
        self.assertEqual(hit, {"O01", "O02", "O03"})

    def test_missing_model_message(self):
        with self.assertRaisesRegex(RuntimeError, "ollama pull missing-model"):
            ans_mod.answer("q", hits=load_hits("plan::att_premium_2"), backend="ollama", model="missing-model")

    def test_stub_backend(self):
        a = ans_mod.answer("q", hits=load_hits("plan::visible_base"), backend="stub")
        self.assertEqual(a.cited, [1])

    def test_ollama_host_forms(self):
        old = config.OLLAMA_HOST
        try:
            for value, want in [("0.0.0.0", "http://127.0.0.1:11434"), ("localhost:11434", "http://127.0.0.1:11434"),
                                ("http://127.0.0.1", "http://127.0.0.1:11434"), ("", "http://127.0.0.1:11434"),
                                ("http://192.168.1.5:11434/", "http://192.168.1.5:11434")]:
                config.OLLAMA_HOST = value
                self.assertEqual(ans_mod.ollama_base(), want, value)
        finally:
            config.OLLAMA_HOST = old

    def test_hedge_and_question_numbers(self):
        hits = load_hits("plan::tmo_tmix_saver")
        q = {"type": "lookup", "question": "How many lines can I put on T-Mix Saver?", "expected_numbers": [],
             "expected_facts": ["2-line maximum"], "expected_chunk_ids": ["plan::tmo_tmix_saver"]}
        FakeOllama.reply = "[1] The maximum number of lines is not explicitly stated, but a 2-line maximum is shown."
        self.assertFalse(grade(q, ans_mod.answer(q["question"], hits=hits, backend="ollama", model="m"))["correct"])
        FakeOllama.reply = "T-Mix Saver allows 2 lines at most [1], as of 2026-12-17."
        self.assertTrue(grade(q, ans_mod.answer(q["question"], hits=hits, backend="ollama", model="m"))["correct"])
        q2 = {"type": "lookup", "question": "Is the $25 Visible plan taxes included?", "expected_numbers": [25.0],
              "expected_facts": [], "expected_chunk_ids": []}
        FakeOllama.reply = "Yes, taxes and fees are included on Visible [1]."
        self.assertTrue(grade(q2, ans_mod.answer(q2["question"], hits=load_hits("plan::visible_base"),
                                                 backend="ollama", model="m"))["numbers_ok"])

    def test_price_answer_completes_missing_plan(self):
        q = "Which prepaid plans on T-Mobile's network are under $40 for one line?"
        out = ans_mod._complete_price_answer(q, "The plans under $40 are Mint 6GB at $15 [1].")
        self.assertIn("Metro by T-Mobile", out)
        self.assertIn("$35", out)
        self.assertIn("Calculator figures not covered above", out)

    def test_price_answer_adds_total_for_per_line_question(self):
        q = "4 lines on Metro Unlimited Premium 5G, how much per line?"
        out = ans_mod._complete_price_answer(q, "The 4 lines cost $35 per line [1].")
        self.assertIn("$140", out)

    def test_price_answer_leaves_complete_text_alone(self):
        q = "What would 6 lines on AT&T Unlimited Value 2.0 cost with AutoPay?"
        text = "The 6 lines would cost $180 a month with AutoPay [1]."
        self.assertEqual(ans_mod._complete_price_answer(q, text), text)

    def test_checks(self):
        self.assertTrue(has_number("It's $1,199.99 retail", 1199.99))
        self.assertFalse(has_number("$33.33 a month", 33.34))
        self.assertTrue(has_fact("T-Mix Saver allows 2 lines at most", "2-line maximum"))
        self.assertFalse(has_fact("You get 60 GB", "6 at 3 lines"))
        self.assertTrue(has_fact("6 Picks at 3 lines", "6 at 3 lines"))
        self.assertTrue(has_fact("Taxes and fees are included", "Taxes and fees included"))


class ReferenceAnswersPass(unittest.TestCase):
    """The hand-checked reference answers in questions.jsonl must pass the fact and number checks,
    or the checks are too strict to trust."""

    def test_reference_answers(self):
        with open(config.QUESTIONS, encoding="utf-8") as f:
            questions = [json.loads(line) for line in f if line.strip()]
        for q in questions:
            if q["type"] not in ("lookup", "glossary"):
                continue
            ref = q["expected_answer"]
            for fact in q["expected_facts"]:
                self.assertTrue(has_fact(ref, fact), (q["id"], fact))
            for v in q["expected_numbers"]:
                self.assertTrue(has_number(ref, v), (q["id"], v))


if __name__ == "__main__":
    unittest.main()
