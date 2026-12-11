"""Exercise the T11 certificate on finite archives with known paired votes."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from random import Random
from unittest.mock import patch

import study
import certify

PATTERNS = {
    "independent_low": (81, 9, 9, 1),
    "independent_high": (49, 21, 21, 9),
    "echo": (90, 0, 0, 10),
    "reviewer1_zero_misses": (90, 10, 0, 0),
}
DROP_PATTERN = (5, 10, 10, 75)
FRAME_SIZES = (1000, 500, 1000, 2000)
EXPECTED = {"independent_low": "admit", "independent_high": "reject",
            "echo": "reject", "reviewer1_zero_misses": "abstain"}
CONFIG = study.config("simulated_first", "simulated_second", "controlled archive")
CELL_COUNT = lru_cache(maxsize=16384)(study.cell_count)


def archive(pattern, size):
    records = study.CELLS
    reference, first, second = {}, {}, {}
    for label, proportions in (("Keep", pattern), ("Drop", DROP_PATTERN)):
        for cell, points in zip(records, proportions):
            for index in range(points * size // 100):
                record = f"{label}/{cell}/{index}"
                reference[record] = label
                first[record], second[record] = cell
    return reference, first, second


def design(frame, ids):
    return {"kind": "paired_srs", "selected_ids": ids,
            "population": {label: sum(y == label for y in frame[0].values())
                           for label in study.LABELS}}


def sample(frame, rng, quotas):
    return [record for label, amount in zip(study.LABELS, quotas)
            for record in rng.sample([record for record, actual in frame[0].items() if actual == label],
                                     amount)]


def covered(bound, truth):
    return None if bound is None or truth is None else bound[0] - 1e-12 <= truth <= bound[1] + 1e-12


def record_check(counter, result, truth, target_action):
    action = study.certificate_action(result)
    counter[action] += 1
    counter[study.decision_outcome(action, target_action)] += 1
    shared = result["metrics"]["both_drop"]["false_exclusion"]
    gap = result["independence_on_advances"]
    checks = (("shared_risk", shared["interval"], truth["shared_risk"]),
              ("gap", gap["interval"], truth["gap"]))
    for name, bound, actual in checks:
        classification = covered(bound, actual)
        if classification is not None:
            counter[f"{name}_bounded"] += 1
            counter[f"{name}_covered"] += classification


def run_trials(seed, replicates):
    rng = Random(seed)
    output = {}
    for name, pattern in PATTERNS.items():
        archives = [archive(pattern, n) for n in FRAME_SIZES]
        single_census = study.srs(*archives[0], design(archives[0], list(archives[0][0])), CONFIG)
        census = study.weighted_certificate(
            {str(i): (*frame, design(frame, list(frame[0])))
             for i, frame in enumerate(archives)}, CONFIG)
        action = study.certificate_action(census)
        assert action == EXPECTED[name] == study.certificate_action(single_census)
        truth = {"shared_risk": Fraction(pattern[-1], 100),
                 "gap": census["independence_on_advances"]["estimate"]}
        shifted = "echo" if name == "independent_low" else name
        target_action = EXPECTED[shifted]
        arms = {"single": Counter(), "matched_multi": Counter()}
        # Reuse exact finite-population bounds at repeated cell counts.
        with patch.object(study, "cell_count", CELL_COUNT), patch.object(certify, "cell_count", CELL_COUNT):
            for _ in range(replicates):
                baseline = sample(archives[0], rng, (78, 36))
                anchor_sample = [record for label, quota in (("Keep", 25), ("Drop", 9))
                                 for record in rng.sample([r for r in baseline
                                                            if archives[0][0][r] == label], quota)]
                draws = [anchor_sample, *(sample(frame, rng, (quota, 9))
                                          for frame, quota in zip(archives[1:], (24, 4, 25)))]
                single = study.srs(*archives[0], design(archives[0], baseline), CONFIG)
                multi = study.weighted_certificate({
                    str(i): (*frame, design(frame, selected))
                    for i, (frame, selected) in enumerate(zip(archives, draws))}, CONFIG)
                record_check(arms["single"], single, truth, action)
                record_check(arms["matched_multi"], multi, truth, action)
        output[name] = {"known_source_action": action, "known_source": truth,
                        "simulated_shift_target_action": target_action,
                        "census_transfer_outcome": study.decision_outcome(action, target_action),
                        "census_case": {"both_designs": action, "eligible_advance_counts": FRAME_SIZES},
                        "matched_114_record_replays": arms}
    return {"seed": seed, "replicates_per_scenario": replicates, "scenarios": output,
            "interpretation": "Monte Carlo frequencies apply to these known finite archives and samples."}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    study.write(args.output, run_trials(20261210, args.replicates))


if __name__ == "__main__":
    main()
