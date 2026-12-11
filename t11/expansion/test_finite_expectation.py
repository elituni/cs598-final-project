from itertools import combinations, product
from collections import Counter
from math import isclose
import unittest

from finite_expectation import audit_outcomes, compare, compare_correct_decisions
from pilot_allocation import allocations, certificate, summarize
from study import decision_outcome


class FiniteWidth(unittest.TestCase):
    def test_all_small_binary_censuses_match_enumeration(self):
        for misses in range(0, 7):
            sizes = (misses, 6 - misses)
            for successes in product(*(range(n + 1) for n in sizes)):
                ids = tuple(range(6))
                reference = dict.fromkeys(ids, "Keep")
                groups = (ids[:misses], ids[misses:])
                first = {r: ("D" if r < misses else "K") for r in ids}
                second = {r: "D" if r - group[0] < positive else "K"
                          for group, positive in zip(groups, successes) for r in group}
                for budget in (2, 3, 6):
                    draws = allocations(sizes, budget)
                    actual = compare(sizes, successes, budget)
                    decisive = compare_correct_decisions(sizes, successes, budget)
                    safety = audit_outcomes(sizes, successes, budget) if min(sizes) else None
                    candidates = (
                        ("uniform", combinations(ids, budget)),
                        ("balanced", (a+b for a, b in product(*(list(combinations(group, n))
                                                                 for group, n in zip(groups, draws))))),
                    )
                    truth = certificate(reference, first, second, list(ids), ("R1", "R2"), "fixture")
                    for arm, samples in candidates:
                        gap_widths, risk_widths, coverage, correct = [], [], [], []
                        outcomes = Counter()
                        for sample in samples:
                            cert = certificate(reference, first, second, list(sample), ("R1", "R2"), "fixture")
                            summary = summarize(cert, truth)
                            correct.append(summary["gap_action"] == decisive["truth"] and
                                           decisive["truth"] != "inconclusive")
                            outcomes[decision_outcome(summary["decision"],
                                                      summarize(truth, truth)["decision"])] += 1
                            if summary["gap_width"] is not None:
                                gap_widths.append(summary["gap_width"])
                            low, high = cert["metrics"]["both_drop"]["false_exclusion"]["interval"]
                            risk_widths.append(high - low)
                            coverage.append(summary["both_cover"])
                        self.assertTrue(isclose(actual[arm]["shared_miss"],
                                                sum(risk_widths) / len(risk_widths), abs_tol=1e-12))
                        if gap_widths:
                            self.assertTrue(isclose(actual[arm]["gap"], sum(gap_widths) / len(gap_widths),
                                                    abs_tol=1e-12))
                        else:
                            self.assertIsNone(actual[arm]["gap"])
                        self.assertGreaterEqual(sum(coverage) / len(coverage), .95)
                        self.assertTrue(isclose(decisive[arm], sum(correct) / len(correct), abs_tol=1e-12))
                        if safety is not None:
                            for key,count in outcomes.items():
                                self.assertTrue(isclose(safety[arm][key], count / len(correct), abs_tol=1e-12))
                            self.assertTrue(isclose(safety[arm]["joint_cover"],
                                                    sum(coverage) / len(coverage), abs_tol=1e-12))
