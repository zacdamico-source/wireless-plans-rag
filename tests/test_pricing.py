"""Tests for the price calculator and router (milestone 7). No model, index or network needed.

    python -m unittest discover tests

The questions here are new wordings, not the ones in eval/questions.jsonl, so a pass shows the
rules work on more than the test set. The expected prices come from data/raw/plan_pricing.csv.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wireless_rag import answer as ans_mod  # noqa: E402
from wireless_rag import pricing  # noqa: E402
from wireless_rag.grade import grade, has_number  # noqa: E402
from wireless_rag.router import CALCULATOR_ID, route, routed_hits  # noqa: E402


def calc(question):
    r = pricing.calculate(question)
    assert r is not None, f"no price for {question!r}"
    return r


class PriceConventionTests(unittest.TestCase):
    def test_autopay_on_and_off(self):
        on = pricing.best_quote("tmo_tmix_more", 4, autopay=True)
        off = pricing.best_quote("tmo_tmix_more", 4, autopay=False)
        self.assertEqual((on.total, off.total), (180.0, 220.0))

    def test_verizon_uses_price_after_account_credit_and_keeps_list_price(self):
        q = pricing.best_quote("vz_myplan_welcome", 4)
        self.assertEqual(q.total, 100.0)
        self.assertEqual(q.list_total, 120.0)
        self.assertEqual(pricing.best_quote("vz_myplan_welcome", 2).total, 110.0)  # no credit under 3 lines

    def test_att_five_line_row_covers_six_lines(self):
        self.assertEqual(pricing.best_quote("att_value_2", 6).total, 180.0)
        self.assertEqual(pricing.best_quote("att_value_2", 5).total, 150.0)
        self.assertIsNone(pricing.best_quote("att_value_2", 7))

    def test_listed_price_when_no_autopay_price_is_shown(self):
        q = pricing.best_quote("metro_40_period", 2)
        self.assertEqual(q.total, 65.0)
        self.assertFalse(q.autopay_shown)

    def test_every_term_option_is_kept_cheapest_first(self):
        qs = pricing.quotes("mint_unl", 1)
        self.assertEqual([q.total for q in qs], [30.0, 40.0])

    def test_promo_rows_are_left_out(self):
        rows = pricing.load_tables()[1]
        promo = rows[rows["price_basis"].str.contains("promo", na=False)]
        for _, r in promo.iterrows():
            for q in pricing.quotes(r["plan_id"], int(r["lines"])):
                self.assertNotIn("promo", q.basis)

    def test_no_price_for_a_line_count_the_data_lacks(self):
        r = calc("price for 5 lines of Verizon Unlimited Plus")
        self.assertEqual(r.quotes, [])
        self.assertIn("no price for 5 lines", r.summary)


class ParsingTests(unittest.TestCase):
    def test_line_counts_in_other_words(self):
        for text, want in [("for me and my husband", [2]), ("family of five", [5]), ("just me", [1]),
                           ("the 3 of us", [3]), ("two lines", [2])]:
            self.assertEqual(pricing.parse_lines(pricing._norm(text)), want, text)

    def test_autopay_off_wordings(self):
        for text in ["we won't use autopay", "without auto pay", "if I skip autopay", "no autopay"]:
            self.assertIs(pricing.parse_autopay(pricing._norm(text)), False, text)
        self.assertIs(pricing.parse_autopay(pricing._norm("with autopay")), True)

    def test_short_plan_names_need_their_carrier(self):
        # "Unlimited Plus" is a Verizon plan and a Verizon Prepaid plan's suffix; the carrier decides.
        self.assertEqual(pricing.find_plans("Verizon Unlimited Plus for 2 lines")[0], ["vz_myplan_plus"])
        self.assertEqual(pricing.parse_query("how much is Premium 2.0 for 2").plans, ["att_premium_2"])

    def test_phones_and_other_plan_kinds_are_out_of_scope(self):
        for q in ["how much is the iPhone 18 Pro at Verizon", "T-Mobile 55+ plan for 2 lines price",
                  "verizon home internet cost"]:
            self.assertIsNone(pricing.calculate(q), q)


class CalculationTests(unittest.TestCase):
    def test_quote(self):
        r = calc("what would 3 lines of AT&T Unlimited Extra 2.0 run me without autopay")
        self.assertEqual(r.intent, "quote")
        self.assertTrue(has_number(r.summary, 180.0))
        self.assertTrue(has_number(r.summary, 150.0))  # the AutoPay price too

    def test_compare_gives_the_difference(self):
        r = calc("Is T-Mix Loaded or Verizon Unlimited Ultimate cheaper for 3 lines with autopay?")
        self.assertEqual(r.intent, "compare")
        self.assertEqual(r.figures["difference"], 0.0)  # both $200 at 3 lines
        r = calc("T-Mix Standard vs T-Mix Saver for 2 lines, how much more is standard?")
        self.assertEqual(r.figures["difference"], 5.0)  # $85 vs $80

    def test_autopay_savings_per_year(self):
        r = calc("how much would autopay save us a year on T-Mix More with 2 lines")
        self.assertEqual(r.intent, "autopay_savings")
        self.assertEqual(r.figures["yearly_savings"], 240.0)  # $150 vs $130 a month

    def test_cheapest_with_filters(self):
        r = calc("cheapest AT&T network plan for 2 lines")
        self.assertEqual(r.intent, "cheapest")
        self.assertEqual(r.answer_plan_ids, ["att_value_2"])
        self.assertTrue(has_number(r.summary, 90.0))

    def test_hotspot_minimum_and_speed_capped_hotspot(self):
        r = calc("cheapest plan for one line with at least 30 GB of hotspot")
        for q in r.quotes:
            gb = pricing.hotspot_gb(pricing.load_tables()[0].loc[q.plan_id, "hotspot"])
            self.assertGreaterEqual(gb, 30)
        self.assertNotIn("visible_plus", r.plan_ids)  # "Unlimited at up to 10 Mbps" is not GB of hotspot

    def test_under_budget_per_line(self):
        r = calc("4 lines under $30 a line, what are my options?")
        self.assertEqual(r.intent, "under_budget")
        self.assertTrue(all(q.per_line < 30 for q in r.quotes))
        self.assertIn("vz_myplan_welcome", r.plan_ids)  # $25 a line after the account credit

    def test_price_list_for_a_carrier(self):
        r = calc("what do prepaid plans on verizon cost")
        self.assertEqual(r.intent, "price_list")
        self.assertTrue(r.plan_ids and all(p.startswith("vz_prepaid") for p in r.plan_ids))

    def test_no_price_for_that_many_lines_is_said_plainly(self):
        r = calc("how much is cricket for 2 lines")
        self.assertEqual(r.quotes, [])
        self.assertIn("shows a price for 2 lines", r.summary)


class RouterTests(unittest.TestCase):
    def assertRoute(self, question, kind):
        self.assertEqual(route(question).kind, kind, question)

    def test_money_questions_go_to_price_math(self):
        for q in ["what's 2 lines of T-Mix Saver a month with autopay?",
                  "how much is Visible+ per month",
                  "Unlimited Welcome for 4 people with auto pay how much",
                  "cheapest unlimited plan on AT&T's network for 2 lines"]:
            self.assertRoute(q, "price")

    def test_allowance_questions_go_to_search(self):
        for q in ["how much hotspot comes with Visible+ Pro", "does T-Mix More include Netflix?",
                  "How much premium data does T-Mix Loaded have?", "what network is Visible on"]:
            self.assertRoute(q, "search")

    def test_phones_glossary_and_other_plans_go_to_search(self):
        for q in ["is the iPhone 18 cheaper at AT&T or Verizon?", "what does deprioritization mean",
                  "how much is the senior plan at t-mobile"]:
            self.assertRoute(q, "search")

    def test_price_and_features_go_to_both(self):
        self.assertRoute("is T-Mix Loaded worth the extra money over T-Mix More for hotspot?", "both")
        self.assertRoute("Mint Unlimited vs Visible for one line", "both")

    def test_price_route_sources_are_the_calculator_and_its_plans(self):
        r = route("How much is Verizon Unlimited Welcome for 4 lines with autopay?")
        hits = routed_hits("q", r, search=lambda q: self.fail("search should not run"))
        self.assertEqual([h.id for h in hits], [CALCULATOR_ID, "plan::vz_myplan_welcome"])

    def test_both_route_keeps_search_results(self):
        r = route("Mint Unlimited vs Visible for one line")
        hits = routed_hits("q", r, search=lambda q: [FakeHit("glossary::mvno")])
        self.assertEqual([h.id for h in hits], [CALCULATOR_ID, "plan::mint_unl", "plan::visible_base", "glossary::mvno"])


class FakeHit:
    def __init__(self, cid):
        self.id, self.text, self.metadata, self.distance = cid, "Glossary chunk. Source: x (checked 2026-12-17)", {}, 0.0


class AnswerWiringTests(unittest.TestCase):
    """The calculator inside the answer step, with the stub model (no model is called)."""

    def test_price_answer_cites_the_calculator_and_counts_as_citing_the_plan(self):
        q = {"type": "price_math", "expected_numbers": [100.0], "expected_facts": [],
             "expected_chunk_ids": ["plan::vz_myplan_welcome"], "chunk_match": "any"}
        a = ans_mod.answer("How much is Verizon Unlimited Welcome for 4 lines with autopay?", backend="stub",
                           use_router=True, search=lambda x: self.fail("search should not run"))
        self.assertEqual(a.route, "price")
        self.assertEqual(a.sources[0].id, CALCULATOR_ID)
        g = grade(q, a)
        self.assertTrue(g["numbers_ok"] and g["cited_expected"] and g["correct"])

    def test_router_off_is_milestone_6(self):
        hits = [FakeHit("glossary::mvno")]
        a = ans_mod.answer("How much is Verizon Unlimited Welcome for 4 lines?", hits=hits, backend="stub",
                           use_router=False)
        self.assertEqual(a.route, "")
        self.assertEqual([s.id for s in a.sources], ["glossary::mvno"])

    def test_calculator_rule_only_added_with_the_calculator(self):
        r = route("How much is Visible+ per month")
        with_calc = ans_mod.build_messages("q", routed_hits("q", r, None))[1]["content"]
        without = ans_mod.build_messages("q", [FakeHit("glossary::mvno")])[1]["content"]
        self.assertIn("price calculator", with_calc)
        self.assertNotIn("price calculator", without)


if __name__ == "__main__":
    unittest.main()
