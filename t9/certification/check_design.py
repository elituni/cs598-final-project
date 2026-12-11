"""Exhaustive small-frame coverage check and illustrative audit-effort calculations."""
import json
import math
from pathlib import Path

from target_batch import audit_counts, upper_count


def pmf(x, population, positives, sample):
    if x < max(0, sample + positives - population) or x > min(sample, positives):
        return 0.0
    return (math.comb(positives, x) * math.comb(population - positives, sample - x)
            / math.comb(population, sample))


def validate():
    checked = 0
    worst = 0.0
    for keeps_a in range(6):
        for keeps_d in range(8):
            if keeps_a + keeps_d == 0:
                continue
            for sample_a in (0, 2, 5):
                for sample_d in (0, 3, 7):
                    violation = 0.0
                    for x_a in range(sample_a + 1):
                        for x_d in range(sample_d + 1):
                            probability = pmf(x_a, 5, keeps_a, sample_a) * pmf(x_d, 7, keeps_d, sample_d)
                            if not probability:
                                continue
                            r = audit_counts(5, 7, sample_a, sample_d, x_a, x_d, .05, .05)
                            truth_raw = keeps_d / (keeps_a + keeps_d)
                            truth_rescued = (keeps_d - x_d) / (keeps_a + keeps_d)
                            bad_raw = r["raw_policy_false_exclusion_upper"] is not None and r["raw_policy_false_exclusion_upper"] + 1e-12 < truth_raw
                            bad_rescued = r["after_audit_rescue_false_exclusion_upper"] is not None and r["after_audit_rescue_false_exclusion_upper"] + 1e-12 < truth_rescued
                            if bad_raw or bad_rescued:
                                violation += probability
                    assert violation <= .05 + 1e-12, (keeps_a, keeps_d, sample_a, sample_d, violation)
                    worst = max(worst, violation)
                    checked += 1
    assert audit_counts(5, 7, 5, 7, 2, 1, .05, .05)["after_audit_rescue_false_exclusion_upper"] == 0
    assert audit_counts(5, 7, 5, 7, 0, 0, .05, .05)["after_rescue_risk_status"] == "inconclusive"
    try:
        upper_count(2, 4, 1, .05)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid counts were accepted")
    return {"small_frame_configurations_checked": checked, "maximum_joint_noncoverage": worst}


def illustrate():
    rows = []
    # Hypothetical 1,000-record batch. Even all 200 Advance labels are supplied
    # by routine screening here, making this optimistic about certification effort.
    for known_keeps in (10, 40, 100):
        point = {"batch": 1000, "proposed_drops": 800, "known_keeps_in_200_advances": known_keeps}
        curve = []
        for sample in (20, 40, 80, 160):
            r = audit_counts(200, 800, 200, sample, known_keeps, 0, .05, .05)
            curve.append({"drop_audit_n": sample, "upper_missed_keep_count": r["drop_keeps_upper"],
                          "risk_upper": r["raw_policy_false_exclusion_upper"]})
        sample = next(n for n in range(801) if (
            (u := upper_count(0, 800, n, .05)) / (known_keeps + u) <= .05))
        point.update(zero_misses_best_case_minimum_drop_audit_n=sample,
                     minimum_extra_audit_fraction_of_batch=sample / 1000,
                     net_record_reduction_at_that_sample=(800 - sample) / 1000,
                     curve=curve)
        rows.append(point)
    return {"illustrative_only": True, "risk_tolerance": .05, "alpha": .05,
            "audit_misses_assumed": 0, "scenarios": rows}


if __name__ == "__main__":
    out = {"validation": validate(), "feasibility": illustrate()}
    path = Path(__file__).with_name("design-check.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
