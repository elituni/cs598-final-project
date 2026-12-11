"""Report finite-archive evidence for a blinded pair of screening reviewers."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from target_batch import lower_count, upper_count


LABELS = ("Keep", "Drop")
CELLS = ("KK", "KD", "DK", "DD")


def read_rows(path, field, choices):
    content = path.read_text()
    rows = (json.loads(content) if path.suffix == ".json" else
            [json.loads(line) for line in content.splitlines() if line.strip()])
    result = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in result or row[field] not in choices:
            raise ValueError(f"Invalid or duplicate record {key!r} in {path}")
        result[key] = row[field]
    return result


def cell_count(count, population, draws, tail_alpha):
    estimate = count * population / draws if draws else (0 if not population else None)
    if draws == population:
        return count, count, count
    return (estimate, lower_count(count, population, draws, tail_alpha),
            upper_count(count, population, draws, tail_alpha))


def cell_regions(reference, first, second, design, alpha):
    selected = set(design["selected_ids"])
    if not selected or len(selected) != len(design["selected_ids"]):
        raise ValueError("The locked sample must contain unique IDs")
    if second.keys() != selected or not selected <= reference.keys():
        raise ValueError("Reviewer 2 predictions must exactly match the locked sample")
    if not selected <= first.keys():
        raise ValueError("Reviewer 1 predictions are missing from the locked sample")
    population = design["population"]
    if set(population) != set(LABELS) or any(
            type(size) is not int or size < 0 for size in population.values()):
        raise ValueError("Provide nonnegative integer populations for Keep and Drop")
    samples = Counter(reference[key] for key in selected)
    if any(samples[label] > population[label] for label in LABELS):
        raise ValueError("Sample exceeds the archive population")
    observed = {label: Counter(first[key] + second[key] for key in selected
                               if reference[key] == label) for label in LABELS}
    kind = design["kind"]
    sizes = None
    if kind == "paired_srs":
        if first.keys() != selected:
            raise ValueError("Reviewer 1 predictions must exactly match the locked sample")
        uncertain = 4 * sum(samples[label] < population[label] for label in LABELS)
        tail_alpha = alpha / (2 * max(1, uncertain))
        cells = {label: {cell: cell_count(observed[label][cell], population[label],
                                          samples[label], tail_alpha) for cell in CELLS}
                 for label in LABELS}
    elif kind == "reviewer1_stratified":
        if first.keys() != reference.keys() or Counter(reference.values()) != Counter(population):
            raise ValueError("A Reviewer 1 census and a complete reference frame are required")
        sizes = Counter((reference[key], first[key]) for key in reference)
        sampled = Counter((reference[key], first[key]) for key in selected)
        uncertain = sum(sampled[stratum] < size for stratum, size in sizes.items())
        tail_alpha = alpha / (2 * max(1, uncertain))
        cells = {label: {} for label in LABELS}
        for label in LABELS:
            for vote in "KD":
                size = sizes[label, vote]
                estimate, low, high = cell_count(observed[label][vote + "D"], size,
                                                  sampled[label, vote], tail_alpha)
                cells[label][vote + "D"] = estimate, low, high
                cells[label][vote + "K"] = (None if estimate is None else size - estimate,
                                             size - high, size - low)
    else:
        raise ValueError(f"Unknown design: {kind}")
    return cells, observed, tail_alpha, sizes


def event_rate(cells, region, population):
    if not population:
        return {"estimate": None, "interval": None, "population": 0}
    yes = [region[cell] for cell in cells]
    no = [value for cell, value in region.items() if cell not in cells]
    estimates = [entry[0] for entry in yes]
    low = max(sum(entry[1] for entry in yes), population - sum(entry[2] for entry in no))
    high = min(sum(entry[2] for entry in yes), population - sum(entry[1] for entry in no))
    return {"estimate": None if None in estimates else sum(estimates) / population,
            "interval": [low / population, high / population], "population": population}


def conditional_rate(yes, no, known_size=None):
    a, a_low, a_high = yes
    b, b_low, b_high = no
    if known_size == 0 or a_high + b_high == 0:
        return {"estimate": None, "interval": None, "empty_group_possible": True}
    if known_size is not None:
        return {"estimate": a / known_size if a is not None else None,
                "interval": [a_low / known_size, a_high / known_size],
                "empty_group_possible": False}
    point = a / (a + b) if a is not None and b is not None and a + b else None
    low = a_low / (a_low + b_high) if b_high else 1.0
    high = a_high / (a_high + b_low) if a_high else 0.0
    return {"estimate": point, "interval": [low, high],
            "empty_group_possible": a_low + b_low == 0}


def dependence(region, error, tolerance, known_sizes=None):
    correct = "K" if error == "D" else "D"
    known_sizes = known_sizes or {}
    after_error = conditional_rate(region[error + error], region[error + correct],
                                   known_sizes.get(error))
    after_correct = conditional_rate(region[correct + error], region[correct + correct],
                                     known_sizes.get(correct))
    estimate = None
    if after_error["estimate"] is not None and after_correct["estimate"] is not None:
        estimate = after_error["estimate"] - after_correct["estimate"]
    interval = None
    if after_error["interval"] is not None and after_correct["interval"] is not None:
        a_low, a_high = after_error["interval"]
        b_low, b_high = after_correct["interval"]
        interval = [a_low - b_high, a_high - b_low]
    status, reason = "inconclusive", None
    if tolerance is None:
        reason = "no prespecified tolerance"
    elif after_error["empty_group_possible"] or after_correct["empty_group_possible"]:
        reason = "comparison group may be empty"
    elif interval is not None:
        low, high = interval
        below = lambda value, boundary: value < boundary and not isclose(
            value, boundary, rel_tol=0, abs_tol=1e-12)
        if below(-tolerance, low) and below(high, tolerance):
            status = "practically_independent"
        elif below(tolerance, low):
            status = "meaningful_positive_dependence"
        elif below(high, -tolerance):
            status = "meaningful_negative_dependence"
        else:
            reason = "interval reaches a tolerance boundary"
    return {"after_reviewer1_error": after_error, "after_reviewer1_correct": after_correct,
            "estimate": estimate, "interval": interval, "status": status, "reason": reason}


def assessed(rate, limit):
    if limit is None:
        status = "descriptive"
    elif rate["interval"] is None:
        status = "inconclusive"
    elif rate["interval"][1] <= limit:
        status = "pass"
    elif rate["interval"][0] > limit:
        status = "fail"
    else:
        status = "inconclusive"
    return dict(rate, limit=limit, status=status)


def certify(reference, first, second, design, config):
    alpha = config["alpha"]
    tolerance = config.get("independence_tolerance")
    limits = config.get("rate_limits", {})
    def probability(value):
        return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1

    if not probability(alpha) or not 0 < alpha < 1:
        raise ValueError("Alpha must lie strictly between zero and one")
    if tolerance is not None and (not probability(tolerance) or tolerance <= 0):
        raise ValueError("Independence tolerance must be in (0, 1]")
    rules = {"reviewer1": {"DK", "DD"}, "reviewer2": {"KD", "DD"}, "both_drop": {"DD"}}
    if any(name not in rules or any(key not in {"false_exclusion", "false_advance"} or
                                   not probability(value) for key, value in items.items())
           for name, items in limits.items()):
        raise ValueError("Invalid rate limit")
    region, observed, tail_alpha, sizes = cell_regions(reference, first, second, design, alpha)
    population = design["population"]
    metrics = {}
    for name, drops in rules.items():
        rule_limits = limits.get(name, {})
        exclusion = event_rate(drops, region["Keep"], population["Keep"])
        advance = event_rate(set(CELLS) - drops, region["Drop"], population["Drop"])
        if name == "reviewer1" and sizes is not None:
            for rate, stratum in ((exclusion, ("Keep", "D")), (advance, ("Drop", "K"))):
                if rate["population"]:
                    exact = sizes[stratum] / rate["population"]
                    rate.update(estimate=exact, interval=[exact, exact])
        metrics[name] = {"false_exclusion": assessed(exclusion, rule_limits.get("false_exclusion")),
                         "false_advance": assessed(advance, rule_limits.get("false_advance"))}
        excluded = [event_rate(drops, region[label], population[label])["estimate"] * population[label]
                    for label in LABELS if population[label] and all(
                        region[label][cell][0] is not None for cell in drops)]
        metrics[name]["archive_fraction_excluded"] = (sum(excluded) / sum(population.values())
            if len(excluded) == sum(bool(size) for size in population.values()) else None)
        if name == "reviewer1" and sizes is not None:
            metrics[name]["archive_fraction_excluded"] = sum(sizes[label, "D"] for label in LABELS) / sum(population.values())
    known = {label: {vote: sizes[label, vote] for vote in "KD"} if sizes is not None else None
             for label in LABELS}
    keep_gap = dependence(region["Keep"], "D", tolerance, known["Keep"])
    miss = keep_gap["after_reviewer1_error"]
    rescue_interval = [1 - x for x in reversed(miss["interval"])] if miss["interval"] else None
    differences = {}
    for reviewer, discordant_cell in (("reviewer1", "DK"), ("reviewer2", "KD")):
        rescue_rate = event_rate({discordant_cell}, region["Keep"], population["Keep"])
        differences[reviewer] = {
            "false_exclusion_change": {
                "estimate": -rescue_rate["estimate"] if rescue_rate["estimate"] is not None else None,
                "interval": [-x for x in reversed(rescue_rate["interval"])] if rescue_rate["interval"] else None,
            },
            "false_advance_change": event_rate({discordant_cell}, region["Drop"], population["Drop"]),
        }
    p1 = metrics["reviewer1"]["false_exclusion"]["estimate"]
    p2 = metrics["reviewer2"]["false_exclusion"]["estimate"]
    joint = metrics["both_drop"]["false_exclusion"]["estimate"]
    expected = p1 * p2 if p1 is not None and p2 is not None else None
    return {
        "schema_version": 1, "scope": config["scope"], "pair": config["pair"],
        "reference_endpoint": "archived title-and-abstract advancement to full text",
        "population": population, "design": design["kind"], "confidence": 1 - alpha,
        "uncertainty_scope": "sampling of the named finite archive and frozen reviewer outputs",
        "component_tail_alpha": tail_alpha, "independence_tolerance": tolerance,
        "paired_counts": {label: {cell: {"observed": observed[label][cell],
            "archive_estimate": region[label][cell][0], "archive_count_interval": region[label][cell][1:]}
            for cell in CELLS} for label in LABELS},
        "metrics": metrics, "independence_on_advances": keep_gap,
        "joint_false_exclusion_on_advances": {
            "observed_rate_estimate": joint, "expected_at_independence": expected,
            "excess_at_observed_marginals": joint - expected if joint is not None and expected is not None else None,
        },
        "both_drop_paired_risk_differences": differences,
        "dependence_on_drops": dependence(region["Drop"], "K", None, known["Drop"]),
        "rescue": {"estimate": 1 - miss["estimate"] if miss["estimate"] is not None else None,
                   "interval": rescue_interval, "observed": observed["Keep"]["DK"],
                   "observed_reviewer1_misses": observed["Keep"]["DK"] + observed["Keep"]["DD"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "first", "second", "design", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    certificate = certify(read_rows(args.reference, "label", LABELS),
                          read_rows(args.first, "verdict", "KD"),
                          read_rows(args.second, "verdict", "KD"),
                          json.loads(args.design.read_text()), json.loads(args.config.read_text()))
    certificate["input_sha256"] = {name: sha256(getattr(args, name).read_bytes()).hexdigest()
                                    for name in ("reference", "first", "second", "design", "config")}
    with args.output.open("x") as output:
        json.dump(certificate, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
