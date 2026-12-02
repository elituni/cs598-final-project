import unittest
from itertools import combinations, product
import random

from certifier.core import certify
from certifier.replay import compare, stratified_draw


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "alpha": .05, "independence_tolerance": .03,
            "rate_limits": {"both_drop": {"false_exclusion": .05}},
            "scope": "synthetic test archive", "pair": {"first": "a", "second": "b"},
        }
        self.reference = {key: "Keep" if key <= "f" else "Drop" for key in "abcdefgh"}
        self.first = dict(zip(self.reference, "DKKKKKDD"))
        self.second = dict(zip(self.reference, "DDDDDKDK"))
        self.design = {"kind": "paired_srs", "population": {"Keep": 6, "Drop": 2},
                       "selected_ids": list(self.reference)}

    def test_archive_census_uses_two_conditional_rates(self):
        result = certify(self.reference, self.first, self.second, self.design, self.config)
        gap = result["independence_on_advances"]
        self.assertAlmostEqual(gap["estimate"], .2)
        self.assertEqual(gap["interval"], [gap["estimate"]] * 2)
        self.assertEqual(gap["status"], "meaningful_positive_dependence")
        self.assertEqual(result["metrics"]["both_drop"]["false_exclusion"]["status"], "fail")
        self.assertEqual(result["rescue"]["observed"], 0)

    def test_zero_reviewer1_misses_gives_inconclusive(self):
        first = dict(self.first, a="K")
        result = certify(self.reference, first, self.second, self.design, self.config)
        self.assertEqual(result["independence_on_advances"]["status"], "inconclusive")
        self.assertIsNone(result["rescue"]["estimate"])

    def test_sample_includes_uncertainty_about_unseen_reports(self):
        design = dict(self.design, population={"Keep": 76, "Drop": 100})
        result = certify(self.reference, self.first, self.second, design, self.config)
        low, high = result["independence_on_advances"]["interval"]
        self.assertLess(low, 0)
        self.assertGreater(high, .2)
        self.assertEqual(result["independence_on_advances"]["status"], "inconclusive")

    def test_known_first_reviewer_strata_keep_their_known_denominators(self):
        selected = ["a", "b", "g"]
        design = dict(self.design, kind="reviewer1_stratified", selected_ids=selected)
        result = certify(self.reference, self.first, {key: self.second[key] for key in selected},
                         design, self.config)
        gap = result["independence_on_advances"]
        self.assertEqual(gap["after_reviewer1_error"]["interval"], [1, 1])
        self.assertFalse(gap["after_reviewer1_correct"]["empty_group_possible"])
        self.assertEqual(result["metrics"]["reviewer1"]["false_exclusion"]["interval"], [1 / 6] * 2)

    def test_boundary_and_incomplete_predictions(self):
        config = dict(self.config, independence_tolerance=.2)
        result = certify(self.reference, self.first, self.second, self.design, config)
        self.assertEqual(result["independence_on_advances"]["status"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "locked sample"):
            certify(self.reference, self.first, {}, self.design, config)

    def test_small_archive_projection_covers_the_true_gap(self):
        labels = {str(i): "Keep" for i in range(6)}
        first = {key: "D" if index < 2 else "K" for index, key in enumerate(labels)}
        for votes in product("KD", repeat=6):
            second = dict(zip(labels, votes))
            true_gap = votes[:2].count("D") / 2 - votes[2:].count("D") / 4
            known = {"Keep": 6, "Drop": 0}
            all_samples = list(combinations(labels, 3))
            uncovered = 0
            for sample in all_samples:
                design = {"kind": "paired_srs", "population": known, "selected_ids": list(sample)}
                result = certify(labels, {key: first[key] for key in sample},
                                 {key: second[key] for key in sample}, design, self.config)
                interval = result["independence_on_advances"]["interval"]
                if interval and not interval[0] - 1e-12 <= true_gap <= interval[1] + 1e-12:
                    uncovered += 1
            self.assertLessEqual(uncovered / len(all_samples), .05)

    def test_transfer_compares_the_same_pair_with_and_without_evidence(self):
        source_config = dict(self.config, scope={"review": "source"})
        target_config = dict(self.config, scope={"review": "target"})
        source = certify(self.reference, self.first, self.second, self.design, source_config)
        target = certify(self.reference, self.first, self.second, self.design, target_config)
        result = compare(source, [target])
        self.assertEqual(result["episodes"][0]["findings"]["independence"]["outcome"], "confirmed")
        simulations = result["hypothetical_workflow_comparison"]
        self.assertEqual(simulations["no_certifier"]["uses_pair_on_failed_target"], 1)
        self.assertEqual(simulations["use_when_source_policy_has_passed"]["uses_pair"], 0)

    def test_targeted_draw_prioritizes_rare_misses_and_preserves_the_other_group(self):
        rng = random.Random(730)
        draw = stratified_draw((["miss"], ["a", "b", "c"]), 2, rng, prioritize=True)
        self.assertEqual(len(set(draw)), 2)
        self.assertIn("miss", draw)


if __name__ == "__main__":
    unittest.main()
