"""Check weighting, score ties, and the matched-coverage baseline."""

from collections import Counter
from fractions import Fraction
import unittest

from certifier.comparisons import match_workload, paired_difference, probabilities_at, score_prefixes
from certifier.comparisons import source_majority, summarize


class SavedComparisonTests(unittest.TestCase):
    def test_tied_records_match_weighted_workload(self):
        labels = {"a": "Keep", "b": "Drop", "c": "Drop"}
        population = {"Keep": 1, "Drop": 10}
        sample = Counter(labels.values())
        scores = {"a": 80, "b": 80, "c": None}
        prefixes = score_prefixes(scores, labels, population, sample)
        thresholds = match_workload(prefixes, Fraction(3))
        probabilities = probabilities_at(scores, thresholds)
        self.assertEqual(probabilities, {"a": Fraction(1, 2), "b": Fraction(1, 2), "c": 0})
        self.assertAlmostEqual(summarize(probabilities, labels, population, sample)
                               ["archive_fraction_excluded"], 3 / 11)
        self.assertIsNone(match_workload(prefixes, Fraction(7)))

    def test_paired_differences_with_a_census(self):
        labels = {"a": "Keep", "b": "Drop"}
        sizes = Counter(labels.values())
        scores = {"a": None, "b": 100}
        baseline = {"a": 100, "b": None}
        cuts = [(101, Fraction(1, 2)), (100, Fraction(1, 2))]
        result = paired_difference(scores, baseline, cuts, cuts, labels, sizes, sizes, 0.0125)
        for metric in ("false_exclusion", "false_advance"):
            self.assertEqual(result[metric], {"difference": -0.5, "interval": [-0.5, -0.5]})

    def test_majority_requires_two_votes_and_matches_expected_coverage(self):
        positive = "meaningful_positive_dependence"
        rows = {"a": (10, positive), "b": (9, positive),
                "c": (3, "inconclusive"), "d": (2, "inconclusive")}
        certificates = {topic: {"population": {"Keep": size},
                                "independence_on_advances": {"status": status}}
                        for topic, (size, status) in rows.items()}
        result = source_majority(certificates)
        self.assertEqual(result["counts"]["majority"], {"no_source_call": 2, "target_unresolved": 2})
        self.assertEqual(result["single_largest_at_majority_coverage"]["expected_calls"], 2)
        self.assertEqual(result["single_largest_at_majority_coverage"]["expected_confirmed"], 1)


if __name__ == "__main__":
    unittest.main()
