"""Generate LaTeX results directly from frozen T11 analyses."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

T11 = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def unanimous_misses(target):
    labels = load(T11 / "data" / target / "reference.json")
    votes = load(T11 / "hosted-output" / f"{target}-votes.json")
    advances = [row["id"] for row in labels if row["label"] == "Keep"]
    return sum(all(votes[model][record] == "D" for model in votes) for record in advances), len(advances)


def containment_count(results, arm, metric):
    checks = [row["target_estimate_inside_source_interval"][metric] for row in results["comparisons"]
              if row["arm"] == arm]
    return sum(check is True for check in checks), sum(check is not None for check in checks)


def table(headers, rows, caption, wide=False):
    env = "table*" if wide else "table"
    columns = "l" + "r" * (len(headers) - 1)
    row_end = r" \\" + "\n"
    return (f"\\begin{{{env}}}[t]\n\\centering\\small\n"
            f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}\\toprule\n" +
            " & ".join(headers) + row_end + r"\midrule" + "\n" +
            "".join(" & ".join(map(str, row)) + row_end for row in rows) +
            r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" +
            f"\\caption{{{caption}}}\n\\end{{{env}}}\n")


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def control_data():
    cases = load(T11 / "controlled-results.json")["scenarios"]
    labels = ("independent_low", "independent_high", "echo", "reviewer1_zero_misses")
    outcomes = []
    for label, display in zip(labels, ("Low error", "Higher error", "Echo", "No R1 misses")):
        exercise = cases[label]
        rates = exercise["matched_114_record_replays"]
        outcomes.append([display, exercise["known_source_action"],
                         *(rates[arm].get("admit", 0) + rates[arm].get("reject", 0)
                           for arm in ("single", "matched_multi"))])
    simulated_arms = [arm for case in cases.values() for arm in case["matched_114_record_replays"].values()]
    shared_covered = sum(arm["shared_risk_covered"] for arm in simulated_arms)
    shared_bounded = sum(arm["shared_risk_bounded"] for arm in simulated_arms)
    gap_covered = sum(arm.get("gap_covered", 0) for arm in simulated_arms)
    gap_bounded = sum(arm.get("gap_bounded", 0) for arm in simulated_arms)
    coverage = (f"Across the two designs and all draws, source intervals contained the true shared-miss rate "
                f"in {shared_covered:,} of {shared_bounded:,} cases and the true gap in "
                f"{gap_covered:,} of {gap_bounded:,} cases with a defined gap.")
    return coverage + "\n" + table(["Case", "Census", "Single", "Multi"], outcomes,
                                  "Conclusive calls out of 1,000 draws per scenario. Census uses full evidence.")


def decision_table(summary, names, caption):
    outcomes = []
    for label, key in names:
        item = summary[key].get("decisions", summary[key])
        c = item["counts"]
        outcomes.append([label, c["correct_admit"], c["correct_reject"], c["false_admit"],
                         c["false_reject"], c["source_abstention"], c["target_unresolved"]])
    return table(["Source", "Correct admit", "Correct reject", "False admit", "False reject",
                  "Source abstain", "Target unclear"], outcomes, caption, wide=True)


def clef_data():
    values = load(T11 / "clef-replay/results.json")
    by_review = defaultdict(Counter)
    for row in values["comparisons"]["single"]:
        by_review[row["target"]][row["decision_outcome"]] += 1
    false_admits = [counts["false_admit"] for counts in by_review.values()]
    dispersion = (f"The single-source certificate made between {min(false_admits)} and "
                  f"{max(false_admits)} false admissions per held-out subset.")
    results = decision_table(
        values["summary"], [("Single review", "single"), ("Four reviews", "matched_multi")],
        "External CLEF replay. Each of 15 pairs is tested on the same 12 held-out subsets. "
        "Each source design uses 20 advances and 20 drops from the released finite frames.")
    return dispersion + "\n" + results


def percent(x):
    return "--" if x is None else f"{100 * x:.1f}"


def source_evidence(issued):
    def format_measure(metric):
        estimate = percent(metric["estimate"])
        interval = metric["interval"]
        return estimate if interval is None else f"{estimate} [{percent(interval[0])}, {percent(interval[1])}]"

    output = []
    for pair, sources in issued["pairs"].items():
        arms = [sources[key] for key in ("single", "matched_multi")]
        row = [pair]
        row += [format_measure(arm["metrics"]["both_drop"]["false_exclusion"]) for arm in arms]
        row += [format_measure(arm["independence_on_advances"]) for arm in arms]
        output.append(row)
    return table(["Pair", "Single shared", "Multi shared", "Single gap", "Multi gap"], output,
                 "Hosted source estimates and simultaneous finite-archive intervals. Shared rates are in "
                 "percent. Gaps are in percentage points. The two source arms each score 114 records.",
                 wide=True)


def hosted_data(allow_incomplete):
    path = T11 / "hosted-output/results.json"
    if not path.is_file():
        if not allow_incomplete:
            raise ValueError("Complete and verify the hosted pilot before generating final results")
        issued_path = path.with_name("issued.json")
        source_table = source_evidence(load(issued_path)) if issued_path.is_file() else ""
        return ("The hosted pilot was in progress when this working draft was generated.",
                "Held-out scoring was in progress.\n" + source_table,
                "Staff minutes were not recorded.")
    values = load(path)
    issued = load(path.with_name("issued.json"))
    summary = values["summary"]
    assert summary["single"]["denominator"] == 12
    panels = [("Single review", "single"), ("Four reviews", "matched_multi"),
              ("Four, larger budget", "full_multi"), ("Source majority", "majority")]
    table_summary = dict(summary, majority=values["source_majority_matched_budget"]["summary"])
    delta = percent(values["matched_minus_single_correct_decisive_share"])
    single_counts = summary["single"]["decisions"]["counts"]
    multi_counts = summary["matched_multi"]["decisions"]["counts"]
    if single_counts["correct_reject"] == multi_counts["correct_reject"] == 12:
        abstract = "Both source designs correctly rejected all 12 hosted pair-by-target comparisons."
    else:
        abstract = ("On 12 hosted pair-by-target comparisons, the matched multi-review minus single-review "
                    f"difference in correct decisive share was {delta} points.")
    outcomes_table = decision_table(
        table_summary, panels, "Hosted pilot decisions on the same two target reviews. Each row has 12 "
        "planned pair-by-target comparisons. The majority baseline uses the matched multi-review sample.")
    outcomes = []
    for target, label in (("cardiac", "Cardiac"), ("clinical_llm", "Clinical LLM")):
        for pair, cert in values["targets"][target].items():
            fe = cert["metrics"]["both_drop"]["false_exclusion"]
            gap = cert["independence_on_advances"]
            outcomes.append([f"{label} {pair}", cert["rescue"]["observed_reviewer1_misses"],
                             cert["rescue"]["observed"], percent(fe["estimate"]),
                             percent(gap["estimate"])])
    detail = table(["Target and pair", "Misses", "Rescues", "Shared", "Gap"], outcomes,
                   "Hosted target census among expert Advances. Misses and rescues are counts for "
                   "Reviewer~1. Shared is the shared miss rate in percent. Gap is in percentage points. "
                   "Dashes mark undefined gaps.")
    c1 = percent(summary["single"]["decisions"]["correct_decisive_share"])
    c2 = percent(summary["matched_multi"]["decisions"]["correct_decisive_share"])
    i1 = summary["single"]["counts"]["confirmation"]
    i2 = summary["matched_multi"]["counts"]["confirmation"]
    def containment(arm, metric):
        hits, observed = containment_count(values, arm, metric)
        return f"{hits} of {observed}"

    single_risk = containment("single", "both_drop.false_exclusion")
    multi_risk = containment("matched_multi", "both_drop.false_exclusion")
    single_gap = containment("single", "independence_gap")
    multi_gap = containment("matched_multi", "independence_gap")
    lowest_source_pair = min(issued["pairs"], key=lambda key: issued["pairs"][key]["matched_multi"]
                             ["metrics"]["both_drop"]["false_exclusion"]["estimate"])
    source_metric = issued["pairs"][lowest_source_pair]["matched_multi"]["metrics"]["both_drop"]["false_exclusion"]
    target_metric = values["targets"]["cardiac"][lowest_source_pair]["metrics"]["both_drop"]["false_exclusion"]
    lower, upper = map(percent, source_metric["interval"])
    example = (f"For {lowest_source_pair}, the matched-source shared-miss interval was "
               f"[{lower}, {upper}] percent and the cardiac census value was "
               f"{percent(target_metric['estimate'])} percent. ")
    uniform = all(row["source_action"] == "reject" for row in values["comparisons"]
                  if row["arm"] in ("single", "matched_multi"))
    benchmark = ("Both matched designs therefore coincide with an always-reject rule on this panel. "
                 "With these fixed source decisions, adding target reviews alone would leave the matched difference at zero. "
                 if uniform else "")
    shared_by_all, cardiac_advances = unanimous_misses("cardiac")
    body = (f"The single-review and matched four-review sources achieved {c1} and {c2} percent correct "
            f"decisive calls, respectively. The matched difference was {delta} percentage points. "
            f"The independence-only endpoint had {i1} and {i2} confirmed findings. "
            f"Target shared-miss rates fell in the source intervals in {single_risk} single-review and "
            f"{multi_risk} four-review comparisons. For the gap, the counts were {single_gap} and "
            f"{multi_gap}, respectively. "
            + example + benchmark + f"All four models missed {shared_by_all} of {cardiac_advances} "
            "cardiac Advances, so the six pair results share those errors. "
            "The two pilot reviews support a descriptive comparison. "
            "The matched source intervals expose differences in precision even when the actions agree.\n"
            + source_evidence(issued) + outcomes_table + detail)
    usage = values["usage"]
    dollars = r"\$" + f"{float(usage['cost_usd']):.4f}"
    with path.with_name("packets.jsonl").open() as ledger:
        events = [json.loads(line) for line in ledger]
    main_wait = sum(row["elapsed_seconds"] for row in events
                    if row["event"] == "response" and "development" not in row["stage"])
    effort = (f"The billing ledger records {usage['billed_responses']:,} billed responses, "
              f"{usage['prompt_tokens']:,} prompt tokens, {usage['completion_tokens']:,} completion tokens, "
              f"{usage.get('reasoning_tokens', 0):,} reasoning tokens, and {dollars} in recorded API spend "
              f"including development. Logged main-request elapsed time, including request pacing after "
              f"resumption, totaled {main_wait / 60:.1f} minutes. No new expert labels were collected. "
              "Staff minutes were not tracked.")
    return abstract, body, effort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    abstract, body, effort = hosted_data(args.allow_incomplete)
    Path(__file__).with_name("results-data.tex").write_text(
        macro("controlresults", control_data()) + macro("clefresults", clef_data()) +
        macro("hostedabstract", abstract) + macro("hostedbody", body) + macro("hostedeffort", effort))


if __name__ == "__main__":
    main()
