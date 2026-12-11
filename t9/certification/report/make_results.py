"""Generate report tables and textual results from checked experiment JSON."""

import argparse
import json
from pathlib import Path


NAMES = {"lpvr": "Lopinavir--ritonavir", "ivm": "Ivermectin", "raynauds": "Raynaud acupuncture", "ssri": "SSRI"}
STATUS = {
    "meaningful_positive_dependence": "Positive dependence",
    "meaningful_negative_dependence": "Negative dependence",
    "practically_independent": "Practical independence", "inconclusive": "Inconclusive",
    "pass": "Pass", "fail": "Fail", "confirmed": "confirmed", "contradicted": "contradicted",
    "unresolved_target": "unresolved on the target",
    "no_conclusive_source_claim": "without a conclusive source finding",
}


def load(path):
    return json.loads(path.read_text())


def pct(value, suffix=False):
    return "--" if value is None else f"{100 * value:.1f}" + (r"\%" if suffix else "")


def bounds(interval):
    return "--" if interval is None else "[" + ", ".join(pct(value) for value in interval) + "]"


def comparison_results(data):
    short_names = {"lpvr": "Lopinavir--RTV", "ivm": "Ivermectin", "raynauds": "Raynaud", "ssri": "SSRI"}

    def cell(row):
        return "--" if row is None else f"{100 * row['false_exclusion']:.2f}"

    rows = []
    for topic, review in data["reviews"].items():
        fixed = review["fixed"]
        matched = review["matched_workload_percent"]["5"]
        rows.append([short_names[topic], pct(fixed["confidence_quote"]["archive_fraction_excluded"]),
                     *(cell(matched[policy]) for policy in
                       ("agreement", "luna_confidence", "confidence_quote", "explicit_pair"))])
    table = r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & T8 max & \multicolumn{4}{c}{FE at 5\% workload} \\
Review & excl. & Pair & Luna C & T8 & Evid. \\
\midrule
""" + "\n".join(" & ".join(row) + r" \\" for row in rows) + r"""
\bottomrule
\end{tabular}
\caption{Retrospective comparisons in percent. FE is false exclusions among expert Advances. T8 is the adapted confidence-and-quote rule, Luna C uses Luna with the confidence gate, and Evid. is the paired study-type proxy. T8 max is the estimated fraction excluded at the fixed T8 operating point. A dash means the rule excluded too few records to reach the matched workload.}
\label{tab:matched}
\end{table}
"""
    wilson = data["wilson"]["fixed"]
    historic = (
        f"On the 70-record Wilson check, the original T8 rule missed {wilson['t8']['misses']}/6 "
        f"Advances and excluded an estimated {pct(wilson['t8']['weighted_workload_reduction'], True)} "
        f"of the archive. The original evidence gate missed none and excluded "
        f"{pct(wilson['explicit']['weighted_workload_reduction'], True)} with either one or two reviewers. "
    )
    dev = data["wilson_development"]
    stronger = (
        f"On the separate 64-record Wilson development set, native Qwen3.6-27B dropped "
        f"{dev['native_27b']['correct_drops']}/32 expert Drops versus {dev['native_9b']['correct_drops']}/32 "
        "with 9B. Both advanced all 32 expert Advances. The larger model has no predictions on the four main reviews.\n\n"
    )
    ivm = data["reviews"]["ivm"]["matched_workload_percent"]["5"]["luna_confidence"]["paired_vs_agreement"]
    majority = data["source_majority_replay"]
    calls = majority["counts"]["majority"]
    matched = majority["single_largest_at_majority_coverage"]
    return table + r"\subsection{Saved-output policy comparisons}" + "\n" + historic + stronger + (
        "On the four main reviews the confidence gate retained every paired Drop. Adding a verbatim quote "
        "reduced false exclusions from 4 to 2 on lopinavir--ritonavir and from 2 to 0 on ivermectin. "
        "Its ivermectin workload estimate also fell from 8.1\\% to zero. The study-type proxy excluded one "
        "sampled expert Drop on Raynaud acupuncture and no other records. Adding Qwen to this proxy changed "
        "none of its decisions.\n\n"
        r"At the matched point in Table~\ref{tab:matched}, native Qwen and the pair agreed on every scored "
        "record. Confidence-gated Luna missed fewer archived Advances in the source and on ivermectin "
        "and missed more on SSRI. The false-exclusion difference on ivermectin was "
        f"{pct(ivm['false_exclusion']['difference'])} points. The paired false-advance difference had a "
        f"95\\% interval of {bounds(ivm['false_advance']['interval'])} points. The false-exclusion values "
        "summarize the complete set of archived Advances at the selected cutoffs.\n\n"
        r"\paragraph{Source majority.} "
        f"A majority of the other three reviews made {calls['target_unresolved']} positive-dependence calls. "
        "Both target findings were inconclusive. A single-source rule based on the largest other review "
        f"would average {matched['expected_confirmed']:.0f} confirmed finding and "
        f"{matched['expected_target_unresolved']:.0f} unresolved finding after randomly retaining half its calls "
        "to match majority coverage. The four folds reuse the same reviews and give descriptive evidence.\n"
    )


def make_results(root):
    source = load(root / "source-certificate.json")
    transfer = load(root / "transfer.json")
    iteration = load(root / "iteration.json")
    wilson = load(root / "wilson-replay-certificate.json")
    comparisons = load(root / "policy-comparisons.json")
    reviews = [source] + [load(root / f"{topic}-certificate.json") for topic in ("ivm", "raynauds", "ssri")]
    review_rows, workload_rows, cost_rows = [], [], []
    for review in reviews:
        name = NAMES[review["scope"]["review"]]
        total = review["population"]
        cells = review["paired_counts"]
        votes = review["metrics"]
        gap = review["independence_on_advances"]
        rescue = review["rescue"]
        reviewed = [sum(cell["observed"] for cell in cells[label].values()) for label in ("Keep", "Drop")]
        review_rows.append([name, f"{total['Keep']}/{total['Drop']:,}", f"{reviewed[0]}/{reviewed[1]}",
            *(pct(votes[rule]["false_exclusion"]["estimate"]) for rule in ("reviewer1", "reviewer2", "both_drop")),
            f"{rescue['observed']}/{rescue['observed_reviewer1_misses']}", pct(gap["estimate"]), STATUS[gap["status"]]])
        workload_rows.append([name,
            *(bounds(votes[rule]["false_advance"]["interval"]) for rule in ("reviewer1", "reviewer2", "both_drop")),
            pct(votes["both_drop"]["archive_fraction_excluded"]), STATUS[votes["both_drop"]["false_exclusion"]["status"]]])
        effort = review["effort"]
        cost_rows.append([name, str(effort["qwen_record_calls"]), str(effort["luna_successful_packets"]),
            f"{effort['qwen_prompt_tokens']:,}", f"{effort['luna_input_tokens_all_recorded_attempts']:,}",
            f"{effort['luna_output_tokens_all_recorded_attempts']:,}"])

    def rows(values):
        return "\n".join(" & ".join(row) + r" \\" for row in values)

    main_table = r"""\begin{table*}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrl@{}}
\toprule
Review & Eligible K/D & Scored K/D & Qwen FE & Luna FE & Pair FE & Rescue & Gap & Independence \\
\midrule
""" + rows(review_rows) + r"""
\bottomrule
\end{tabular}
\caption{Held-out evidence by review. FE is the false-exclusion rate on expert Advances in percent. The gap is in percentage points. Each eligible Advance was scored, so the FE and gap entries summarize the recorded archive exactly when defined. Rescue is the number of first-reviewer misses caught over the number observed. The SSRI review was reserved for the audit revision.}
\label{tab:screening}
\end{table*}
"""
    workload_table = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Review & Qwen FA interval & Luna FA interval & Pair FA interval & Pair excluded & Pair FE check \\
\midrule
""" + rows(workload_rows) + r"""
\bottomrule
\end{tabular}
\caption{False-advance (FA) intervals on expert Drops and archive-weighted fraction excluded by the paired rule, in percent. The pair FE check uses the 5\% project benchmark. The Drop estimates reflect the probability sample and the eligible archive sizes.}
\label{tab:workload}
\end{table*}
"""
    cost_table = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Review & Qwen calls & Luna packets & Qwen prompt tokens & Luna input tokens & Luna output tokens \\
\midrule
""" + rows(cost_rows) + r"""
\bottomrule
\end{tabular}
\caption{Recorded compute use. Qwen emitted one decision token per record. Luna token counts include recorded unsuccessful attempts and session overhead. Paid API cost and the number of newly elicited expert screening decisions were both zero.}
\label{tab:effort}
\end{table*}
"""
    pair_source = source["metrics"]["both_drop"]["false_exclusion"]
    gap_source = source["independence_on_advances"]
    src_rescue = source["rescue"]
    baseline = transfer["hypothetical_workflow_comparison"]
    decision_rows = []
    for label, key in (("Same pair, no certifier", "no_certifier"),
                       ("Source policy check", "use_when_source_policy_has_passed"),
                       ("Source policy and independence", "use_when_source_policy_and_equivalence_have_passed")):
        row = baseline[key]
        decision_rows.append([label, *(str(row[item]) for item in ("uses_pair", "uses_pair_on_supported_target",
                              "uses_pair_on_failed_target", "uses_pair_on_unresolved_target", "declines_supported_targets"))])
    rule_table = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Simulated rule & Uses pair & Supported uses & Failed uses & Unresolved uses & Supported declines \\
\midrule
""" + rows(decision_rows) + r"""
\bottomrule
\end{tabular}
\caption{Consequences of hypothetical choices on two held-out reviews. The certifier returns findings. These evaluation rules apply those findings to an explicitly simulated decision.}
\label{tab:simulated}
\end{table*}
"""
    repeats = iteration["replicates"]
    uniform, targeted = (iteration["designs"][key] for key in ("paired_srs", "reviewer1_stratified"))
    if targeted["mean_gap_interval_width_when_defined"] is None:
        precision = (
            f"The uniform audit returned a mean interval width of "
            f"{pct(uniform['mean_gap_interval_width_when_defined'])} percentage points under uncertainty "
            "about the conditioning group. The targeted design observed the full first-reviewer frame and "
            "established that the group of first-reviewer misses was empty. Its gap and interval were undefined. "
            "The empty group explains the inconclusive result directly. There were no misses to oversample. "
        )
    else:
        precision = (
            f"Mean widths were {pct(uniform['mean_gap_interval_width_when_defined'])} and "
            f"{pct(targeted['mean_gap_interval_width_when_defined'])} percentage points among the "
            f"{uniform['draws_with_interval']} and {targeted['draws_with_interval']} defined draws. "
        )
    target_lines = []
    for episode in transfer["episodes"]:
        dependence = episode["findings"]["independence"]
        safety = episode["findings"]["both_drop.false_exclusion"]
        transfer_phrase = ("The source certificate left independence unresolved."
            if dependence["outcome"] == "no_conclusive_source_claim" else
            f"The source independence finding was {STATUS[dependence['outcome']]}.")
        target_lines.append(f"On {NAMES[episode['target']]}, the independence result was "
            f"{STATUS[dependence['target']].lower()}. {transfer_phrase} "
            f"The target policy error check was {STATUS[safety['target']].lower()}.")

    body = main_table + workload_table + rule_table + cost_table + r"""
\subsection{Verification on the saved Wilson run}
""" + (
        f"The revised certificate reproduced every paired cell of the saved 70-record Wilson run. "
        f"Reviewer 2 missed the only Reviewer 1 miss and four of the five expert Advances Reviewer 1 advanced. "
        f"The requested conditional gap was {pct(wilson['independence_on_advances']['estimate'])} percentage points. "
        f"The old implementation compared the first conditional rate with Reviewer 2's marginal rate, giving "
        f"{pct(wilson['legacy_conditional_minus_marginal'])} points on the same decisions. This verification "
        "isolates the changed estimand and uses the historical thresholded model pair.\n"
        r"\subsection{Whole-review transfer}" + "\n"
        f"The source agreement rule missed {source['paired_counts']['Keep']['DD']['observed']} of "
        f"{source['population']['Keep']} expert Advances ({pct(pair_source['estimate'], True)}). "
        f"The source policy false-exclusion assessment was a {STATUS[pair_source['status']].lower()}. "
        f"Luna rescued {src_rescue['observed']} of Qwen's {src_rescue['observed_reviewer1_misses']} misses. "
        f"The source independence finding was {STATUS[gap_source['status']].lower()}. "
        + " ".join(target_lines) + "\n\n"
        r"Tables~\ref{tab:screening} and~\ref{tab:workload} report the archived results and the Drop uncertainty. "
        r"Table~\ref{tab:simulated} reports coverage and target failures under the same screening policy. "
        "The absolute difference in supported uses is necessary for judging whether withholding helps. "
        "We count unresolved findings separately.\n\n"
        r"\IfFileExists{error-analysis.tex}{\input{error-analysis}}{}" + "\n" +
        comparison_results(comparisons) + "\n" +
        r"\subsection{Targeted budget replay}" + "\n"
        f"Across {repeats} resamples of the reserved review, uniform and targeted audits observed "
        f"{uniform['mean_reviewer1_misses_observed']:.2f} and {targeted['mean_reviewer1_misses_observed']:.2f} "
        f"first-reviewer misses on average. " + precision +
        f"They produced {uniform['draws_conclusive']} and {targeted['draws_conclusive']} conclusive findings, "
        f"using {targeted['reviewer2_calls_per_draw']} Reviewer 2 calls each. The respective Reviewer 1 call counts "
        f"were {uniform['reviewer1_calls_per_draw']} and {targeted['reviewer1_calls_per_draw']}. "
        "These differences apply to the reserved scored frame and the specified budgets. The improvement question is "
        "whether the added first-reviewer work yields evidence precise enough for a conclusive practical-independence call.\n\n"
        r"Table~\ref{tab:effort} records model cost. Existing labels supplied every reference judgment. "
        "The research run did not measure staff minutes for preparing archive exports or the downstream impact of any "
        "hypothetical screening action.\n"
    )
    abstract = (f"On the source archive the paired rule missed {pct(pair_source['estimate'], True)} of expert Advances. "
                f"The practical-independence finding was {STATUS[gap_source['status']].lower()}. "
                f"At equal Luna budgets, targeted and uniform sampling observed "
                f"{targeted['mean_reviewer1_misses_observed']:.2f} and {uniform['mean_reviewer1_misses_observed']:.2f} first-reviewer misses per draw. "
                "The findings characterize the archived evidence and quantify the limits of the transfer test.")
    conclusion = (f"The source independence finding was {STATUS[gap_source['status']].lower()}. "
                  f"The reserved-frame replay yielded {targeted['draws_conclusive']} conclusive draws with targeting "
                  f"and {uniform['draws_conclusive']} with uniform sampling at the same second-reviewer budget.")
    return (r"\newcommand{\resultsAbstract}{" + abstract + "}\n" +
            r"\newcommand{\resultsBody}{" + body + "}\n" +
            r"\newcommand{\resultsConclusion}{" + conclusion + "}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(make_results(args.run))


if __name__ == "__main__":
    main()
