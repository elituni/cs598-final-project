"""Regression checks for matched source inference and the hosted workflow."""
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hosted import (Ledger, PANEL, body_for, parsed_votes, review_plans, validated_response)
from study import (INDEPENDENT, MODELS, UNRESOLVED, certificate_action, config, decision_outcome,
                   evaluate, finding_comparison,
                   issue, lock_source, read, weighted_certificate)

HERE = Path(__file__).resolve().parent


def review(patterns, populations=None):
    labels, first, second = {}, {}, {}
    for label, cells in patterns.items():
        for i, cell in enumerate(cells):
            record = f"{label}/{i}"
            labels[record] = label
            first[record], second[record] = cell
    return labels, first, second, {"kind": "paired_srs", "selected_ids": list(labels),
                                    "population": populations or
                                    {label: len(cells) for label, cells in patterns.items()}}


class MatchedCertificate(unittest.TestCase):
    def test_equal_weights_with_different_census_sizes(self):
        reviews = {
            "small": review({"Keep": ["KK", "DK"], "Drop": ["DD"]}),
            "large": review({"Keep": ["KK"] * 9 + ["DD"], "Drop": ["KK"] * 9}),
        }
        value = weighted_certificate(reviews, config("A", "B", "test"))
        rates = value["metrics"]["both_drop"]
        self.assertAlmostEqual(rates["false_exclusion"]["estimate"], .05)
        self.assertEqual(rates["false_exclusion"]["interval"], [Fraction(1, 20)] * 2)
        self.assertEqual(rates["false_exclusion"]["status"], "pass")
        self.assertEqual(rates["false_advance"]["estimate"], .5)
        self.assertAlmostEqual(value["independence_on_advances"]["estimate"], 1 / 6)
        self.assertIn("large", value["per_review"])

    def test_sampled_advance_strata_are_not_treated_as_censuses(self):
        patterns = {"Keep": ["KK", "DD"], "Drop": ["DD"]}
        counts = {"Keep": 50, "Drop": 100}
        value = weighted_certificate({"x": review(patterns, counts), "y": review(patterns, counts)},
                                     config("A", "B", "test"))
        gap = value["independence_on_advances"]
        self.assertAlmostEqual(value["component_tail_alpha"], .05 / 32)
        self.assertEqual(gap["estimate"], 1)
        self.assertLess(gap["interval"][0], .03)
        self.assertEqual(gap["status"], UNRESOLVED)

    def test_possible_empty_miss_group_and_absent_drop_class(self):
        value = weighted_certificate(
            {"only": review({"Keep": ["KK", "KD"], "Drop": []}, {"Keep": 10, "Drop": 0})},
            config("A", "B", "test"))
        gap = value["independence_on_advances"]
        self.assertTrue(gap["after_reviewer1_error"]["empty_group_possible"])
        self.assertIsNone(gap["estimate"])
        self.assertEqual(gap["status"], UNRESOLVED)
        self.assertIsNone(value["metrics"]["both_drop"]["false_advance"]["interval"])

    def test_two_gate_admission_and_abstention(self):
        def action(risk, gap):
            return certificate_action({
                "metrics": {"both_drop": {"false_exclusion": {"status": risk}}},
                "independence_on_advances": {"status": gap},
            })

        self.assertEqual(action("pass", INDEPENDENT), "admit")
        self.assertEqual(action("fail", UNRESOLVED), "reject")
        self.assertEqual(action("pass", "meaningful_positive_dependence"), "reject")
        self.assertEqual(action("pass", UNRESOLVED), "abstain")
        self.assertEqual(decision_outcome("admit", "reject"), "false_admit")
        self.assertEqual(decision_outcome("reject", "admit"), "false_reject")
        self.assertEqual(decision_outcome("admit", "abstain"), "target_unresolved")

    def test_lock_and_packet_sizes(self):
        locked = read(HERE / "source-lock.json")
        self.assertEqual(locked, lock_source())
        target_lock = read(HERE / "data/targets-lock.json")
        plans = review_plans(locked, target_lock, HERE / "data")
        self.assertEqual(sum(len(group) for _, groups in plans.values() for group in groups), 1437)
        self.assertEqual(sum(len(spec["matched_ids"]) for spec in locked["reviews"].values()), 114)
        self.assertEqual(len(locked["reviews"]["lpvr"]["scoring_design"]["selected_ids"]), 114)

    def test_shared_target_and_primary_denominator(self):
        locked = lock_source()
        votes = {}
        for name, spec in locked["reviews"].items():
            ids = spec["scoring_design"]["selected_ids"]
            votes[name] = {slot: {record: "K" if (i + j) % 3 else "D"
                                  for i, record in enumerate(ids)}
                           for j, slot in enumerate(MODELS)}
        issued = issue(locked, votes, MODELS, "hosted")
        reference, first, _, design = review({"Keep": ["KK", "DK"], "Drop": ["DD"]})
        target_votes = {slot: dict(first) for slot in MODELS}
        for pair in issued["pairs"].values():
            pair["matched_multi"]["independence_on_advances"]["status"] = INDEPENDENT
        result = evaluate(issued, {"fixture": (reference, target_votes, design)})
        self.assertEqual(len(result["targets"]["fixture"]), 6)
        self.assertEqual(len(result["comparisons"]), 18)
        self.assertEqual(result["summary"]["matched_multi"]["denominator"], 6)
        self.assertEqual(result["summary"]["matched_multi"]["counts"]["contradiction"], 6)
        self.assertEqual(result["matched_minus_single_confirmed_share"], 0)
        self.assertEqual(result["source_majority_matched_budget"]["summary"]["denominator"], 6)
        self.assertEqual(result["summary"]["matched_multi"]["decisions"]["denominator"], 6)
        self.assertEqual(finding_comparison(INDEPENDENT, UNRESOLVED, True), "target_unresolved")


class HostedRunner(unittest.TestCase):
    def setUp(self):
        self.reports = [{"id": "r0", "title": "Title", "abstract": "Abstract", "label": "Keep"}]
        self.response = {
            "id": "gen-fixture", "model": PANEL["models"]["A"]["id"], "provider": "Darkbloom",
            "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": "0.000007"},
            "choices": [{"finish_reason": "stop", "message": {"content": "A"}}],
        }

    def test_inputs_are_blind_and_order_strict(self):
        payload = json.loads(body_for(PANEL["models"]["A"], "Criteria", self.reports))
        sent = json.loads(payload["messages"][1]["content"])["reports_in_order"][0]
        self.assertEqual(set(sent), {"id", "title", "abstract"})
        self.assertEqual(payload["provider"]["only"], ["darkbloom/fp4"])
        self.assertFalse(payload["provider"]["allow_fallbacks"])
        self.assertEqual(parsed_votes("D A", ["first", "next"]), {"first": "D", "next": "K"})
        self.assertIsNone(parsed_votes("A. D", ["first", "next"]))
        self.assertIsNone(parsed_votes("A", ["first", "next"]))

    def test_identity_cost_and_reasoning_require_validation(self):
        self.assertEqual(validated_response(self.response, "A", ["r0"]), {"r0": "K"})
        bad = deepcopy(self.response)
        bad["usage"]["completion_tokens_details"] = {"reasoning_tokens": 1}
        with self.assertRaisesRegex(ValueError, "reasoning"):
            validated_response(bad, "A", ["r0"])
        bad = deepcopy(self.response)
        bad["usage"]["cost"] = "0.01"
        with self.assertRaisesRegex(ValueError, "cost"):
            validated_response(bad, "A", ["r0"])

    def test_resume_reuses_paid_output(self):
        with TemporaryDirectory() as folder, patch("hosted.api", return_value=self.response) as api:
            path = Path(folder) / "ledger.jsonl"
            args = ("mock", {"context_length": 2000}, "A", "Criteria", self.reports, "source")
            self.assertEqual(Ledger(path).request(*args), {"r0": "K"})
            self.assertEqual(Ledger(path).request(*args), {"r0": "K"})
            self.assertEqual(Ledger(path).totals(), (Decimal("0.000007"), Decimal(0)))
            api.assert_called_once()

    def test_reconciliation_requires_matching_account_usage(self):
        with TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "ledger.jsonl")
            ledger.append({"event": "reserve", "attempt": "test/1", "packet": "test",
                           "maximum": "0.01", "stage": "development", "slot": "A"})
            with self.assertRaisesRegex(ValueError, "uncharged"):
                ledger.reconcile_one_uncharged_attempt(Decimal(".01"))
            ledger.reconcile_one_uncharged_attempt(Decimal(0))
            self.assertEqual(ledger.totals(), (Decimal(0), Decimal(0)))

    def test_interruption_retains_reservation_and_blocks_repeat(self):
        with TemporaryDirectory() as folder, patch("hosted.api", side_effect=TimeoutError) as api:
            path = Path(folder) / "ledger.jsonl"
            args = ("mock", {"context_length": 2000}, "A", "Criteria", self.reports, "source")
            with self.assertRaises(TimeoutError):
                Ledger(path).request(*args)
            with self.assertRaisesRegex(ValueError, "reconciliation"):
                Ledger(path).request(*args)
            api.assert_called_once()


if __name__ == "__main__":
    unittest.main()
