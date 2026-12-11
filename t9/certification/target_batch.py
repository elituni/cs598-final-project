"""Conservative fixed-budget bounds for a frozen target batch and screening rule."""
import argparse
import json
import math
from pathlib import Path


def hypergeom_cdf(observed, population, positives, sample):
    lower = max(0, sample + positives - population)
    upper = min(observed, sample, positives)
    numerator = sum(math.comb(positives, i) * math.comb(population - positives, sample - i)
                    for i in range(lower, upper + 1))
    return numerator / math.comb(population, sample)


def upper_count(observed, population, sample, alpha):
    """Invert the lower tail of an SRS without replacement for a one-sided bound."""
    if (type(population) is not int or type(sample) is not int or type(observed) is not int
            or not 0 <= observed <= sample <= population or not 0 < alpha < 1):
        raise ValueError("Require integer 0 <= observed <= sample <= population and 0 < alpha < 1")
    low, high = observed, population - (sample - observed)
    while low < high:
        middle = (low + high + 1) // 2
        if hypergeom_cdf(observed, population, middle, sample) >= alpha:
            low = middle
        else:
            high = middle - 1
    return low


def lower_count(observed, population, sample, alpha):
    return population - upper_count(sample - observed, population, sample, alpha)


def audit_counts(advance_n, drop_n, advance_sample, drop_sample,
                 advance_keeps, drop_keeps, alpha, risk_tolerance):
    """Bound policy errors and errors after rescuing Keep records found by the audit.

    Both strata are independent simple random samples with fixed sizes. The
    reference label is the protocol-specific decision to advance to full text.
    These counts require completed, accurate reference labels for every sampled
    record. Human effort and label quality are separate certificate fields.
    """
    if not 0 <= risk_tolerance <= 1:
        raise ValueError("Risk tolerance must be in [0, 1]")
    total = advance_n + drop_n
    if total == 0:
        raise ValueError("The target batch must contain at least one record")
    # A census needs no sampling error allocation. Split alpha across uncertain
    # components so the ratio bounds hold simultaneously at level 1-alpha.
    uncertain = int(advance_sample != advance_n) + int(drop_sample != drop_n)
    component_alpha = alpha / max(1, uncertain)
    lower_advance = lower_count(advance_keeps, advance_n, advance_sample, component_alpha)
    upper_drop = upper_count(drop_keeps, drop_n, drop_sample, component_alpha)
    denominator = lower_advance + upper_drop
    raw_risk = upper_drop / denominator if denominator else None
    residual_risk = (upper_drop - drop_keeps) / denominator if denominator else None
    # If no historical Keep was directly documented, a zero/zero result supplies
    # no evidence of sensitivity. Report the endpoint as undefined.
    documented_keeps = advance_keeps + drop_keeps
    if documented_keeps == 0 and denominator == 0:
        raw_risk = residual_risk = None
    return {
        "scope": "This fixed target batch, policy realization, reference labels, and one audit look.",
        "confidence": 1 - alpha,
        "component_alpha": component_alpha,
        "advance_n": advance_n, "drop_n": drop_n,
        "advance_sample": advance_sample, "drop_sample": drop_sample,
        "advance_keeps_observed": advance_keeps, "drop_keeps_observed": drop_keeps,
        "advance_keeps_lower": lower_advance,
        "drop_keeps_upper": upper_drop,
        "residual_missed_keeps_upper": upper_drop - drop_keeps,
        "raw_policy_false_exclusion_upper": raw_risk,
        "after_audit_rescue_false_exclusion_upper": residual_risk,
        "risk_tolerance": risk_tolerance,
        "raw_policy_risk_status": "inconclusive" if raw_risk is None or raw_risk > risk_tolerance else "supported",
        "after_rescue_risk_status": "inconclusive" if residual_risk is None or residual_risk > risk_tolerance else "supported",
        "audit_distinct_records": advance_sample + drop_sample,
        "all_manual_screened_records": advance_n + drop_sample,
        "records_avoiding_manual_screening_fraction": (drop_n - drop_sample) / total,
        "effort_note": "Routine manual screening of Advance records is included. Repeat ratings, adjudication and time must be added.",
        "assumptions": ["Frozen batch and rule", "Fixed sample sizes and one look",
                        "SRS without replacement independently in each output stratum",
                        "Complete accurate reference labels", "No model or rule tuning using audit labels"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("advance_n", "drop_n", "advance_sample", "drop_sample",
                 "advance_keeps", "drop_keeps"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--risk-tolerance", type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    result = json.dumps(audit_counts(**args), indent=2) + "\n"
    if output:
        output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
