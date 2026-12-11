"""Generate manuscript values, the paired result figure, and the course slide text."""

import argparse
from pathlib import Path
from statistics import mean, median
import json

from make_slides import slide
from transfer_results import transfer_values

RUN = Path(__file__).resolve().parents[1] / "expansion" / "confirmatory-run"
EFFORT = RUN.parent / "human-effort.json"


def read(name):
    return json.loads((RUN / name).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result, frames, issued = read("results.json"), read("frames.json"), read("issued.json")
    effort = json.loads(EFFORT.read_text())
    staff = "--".join(map(str, effort["active_staff_minutes_total"]))
    machine_seconds = f"{effort['automated_seconds']['median']:.2f}"
    primary = result["primary_family_test"]
    rows = result["family_results"]
    usage = result["usage"]
    receipts = usage["returned_receipts"]
    transfer = result["transfer_summary"]
    first_transfer = transfer["single"]
    advances = sum(row["advances"] for row in rows)
    audit = sum(row["step2_audit_budget"] for row in rows)
    misses = sum(row["r1_misses"] for row in rows)
    drops = sum(r["label"] == "Drop" for row in rows for r in frames["frames"][row["family"]]["inputs"])
    n, wins, bank = (primary[k] for k in ("observed_sample", "observed_wins", "eligible_population"))
    lower = round(primary["lower_95"] * bank)
    points = lambda v: f"{100 * v:.1f}"
    gain = points(mean(row["effect"] for row in rows))
    correct = {arm: points(mean(row["expected_correct_dependence"][arm] for row in rows))
               for arm in ("uniform", "balanced")}
    receipt_packets = sum(len(v["inputs"]) for v in frames["frames"].values()) + advances + drops + sum(
        len(frames["frames"][name]["inputs"]) for name in frames["source"])
    stats = {"SampleN": n, "FamilyWins": wins, "BankN": bank, "LowerCount": lower,
             "LowerPercent": points(primary["lower_95"]), "NullCount": primary["null_count"],
             "RawFamilies": len(frames["target_bank"]), "ExpertAdvances": f"{advances:,}",
             "ExpertDrops": f"{drops:,}", "TotalMisses": misses, "AuditCalls": f"{audit:,}",
             "RoneMissRate": points(mean(r["r1_misses"] / r["advances"] for r in rows)),
             "BothMissRate": points(mean(r["shared_miss"] for r in rows)),
             "GapGain": gain, "MedianGain": points(median(row["effect"] for row in rows)),
             "UniformCorrect": correct["uniform"], "BalancedCorrect": correct["balanced"],
             "SourceCorrect": first_transfer["counts"]["correct_reject"],
             "TransferUnresolved": first_transfer["counts"]["target_unresolved"],
             "ProjectSpend": usage["all_project_cost_usd"], "StudySpend": usage["study_cost_usd"],
             "StaffMinutes": staff, "CertificateSeconds": machine_seconds,
             "TimingTrials": len(effort["automated_seconds"]["trials"]),
             "TimingAdvances": effort["case"]["expert_advances"], "TimingVotes": effort["case"]["reviewer2_votes"],
             "AuditPackets": f"{receipt_packets:,}", "PromptTokens": f"{receipts['prompt_tokens']:,}",
             "CompletionTokens": f"{receipts['completion_tokens']:,}",
             "LostCharges": usage["charged_without_receipt"],
             "HealthyWins": result["subgroups"]["health_specialty"]["wins"],
             "HealthyTotal": result["subgroups"]["health_specialty"]["families"],
             "ClinicalWins": result["subgroups"]["clinical_interventions"]["wins"],
             "ClinicalTotal": result["subgroups"]["clinical_interventions"]["families"]}
    for arm, prefix in (("uniform", "Uniform"), ("balanced", "Balanced")):
        for metric, name in (("gap", "GapWidth"), ("shared_miss", "MissWidth")):
            stats[prefix + name] = points(mean(row["expected_widths"][arm][metric] for row in rows))
        for metric, name in (("joint_cover", "Coverage"), ("correct_reject", "Reject"),
                             ("source_abstention", "Abstain")):
            stats[prefix + name] = points(mean(row["expected_audit_safety"][arm].get(metric, 0) for row in rows))
        stats[prefix + "MinCoverage"] = points(min(row["expected_audit_safety"][arm]["joint_cover"] for row in rows))
    for arm, prefix in (("single", "Single"), ("four", "Four")):
        certificate = issued["certificates"][arm]
        for key, metric in (("Risk", certificate["metrics"]["both_drop"]["false_exclusion"]),
                            ("Dependence", certificate["independence_on_advances"])):
            stats[prefix + key + "Range"] = ", ".join(map(points, metric["interval"]))
        transfer_rows = [row for row in result["prospective_transfer"] if row["arm"] == arm]
        for key, field in (("Risk", "shared_miss_covered"), ("Dependence", "gap_covered")):
            stats[prefix + key + "Hits"] = str(sum(row[field] is True for row in transfer_rows)) + "/" + str(
                sum(row[field] is not None for row in transfer_rows))
    stats.update(transfer_values())
    commands = [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in stats.items()]
    (args.output / "confirmatory-values.tex").write_text("\n".join(commands) + "\n")

    figure = [r"\setlength{\unitlength}{1pt}\begin{picture}(420,114)"]
    for pct in (0, 25, 50, 75, 100):
        x = 28 + pct * 3.83
        figure.append(rf"\put({x},14){{\makebox(0,0){{\scriptsize {pct}}}}}")
        figure.append(rf"\put({x},23){{\color{{gray!35}}\line(0,1){{76}}}}")
    figure.append(r"\put(47.15,23){\color{orange!85!black}\line(0,1){76}}")
    # Horizontal coordinates represent gain. Families are sorted by gain on the vertical axis.
    for i, row in enumerate(sorted(rows, key=lambda r: r["effect"])):
        ink = "blue!60!black" if row["win"] else "gray!65"
        figure.append(rf"\put(28,{24+i*2.5}){{\color{{{ink}}}\rule{{{max(.25,383*row['effect']):.3f}pt}}{{1.8pt}}}}")
    figure.extend([r"\put(220,3){\makebox(0,0){\scriptsize Gain in correct dependence decisions (percentage points)}}",
                   r"\put(28,106){\makebox(0,0)[l]{\scriptsize One bar per held-out review family}}", r"\end{picture}"])
    (args.output / "confirmatory-gain.tex").write_text("\n".join(figure) + "\n")

    deck = [
        {"key": "title", "template": "title", "text": ["Task T11", "Certifying paired", "AI screeners",
         "A matched audit and a separate 36-family transfer study."],
         "notes": "We test how to allocate a fixed number of second-reviewer calls when certifying screening errors. A separate expanded study tests nine ordered pairs on 36 fresh review families."},
        slide("iteration", "C11.1  Improve the audit design", "A rare first-reviewer miss can be invisible in a uniform audit.",
              [("T10 finding", "The second reader repeated first-reader misses"), ("Pilot", "Six pairs, two targets, same source calls"),
               ("Baseline", "Uniform audit with exact post-stratification"), ("Improvement", "Balance calls across misses and correct votes")],
              "We evaluated the allocation while keeping both reviewers and their votes fixed.",
              "The source pilot was a complete first iteration. A later CLEF development replay supported the targeted allocation. Neither pilot supplies the primary study observations."),
        slide("rules", "C11.1  What the certificate tests", "Use exact finite-archive bounds on two screening quantities.",
              [("Shared miss", "Both models Drop an expert Advance"), ("Gap", "Second-reader miss rate by first vote"),
               ("Admit rule", "At most 5% shared misses and a ±3-point gap"), ("Outcomes", "Admit, reject, or abstain")],
              "A 95% confidence region describes the named archive and the frozen votes.",
              "The dependence gap compares the second reviewer's miss rate after a first-reviewer miss versus a correct Advance. When the first reviewer never misses, the gap is undefined."),
        slide("controls", "C11.1  Verify against known answers", "Four constructed cases check the decision code.",
              [("Low error", "Independent pair · admit"), ("High error", "Independent pair · reject"),
               ("Echoing pair", "Reject"), ("Zero misses", "First reader · gap undefined")],
              "A source can admit correctly and still fail on a shifted target.",
              "Full censuses recovered the four known decisions. With only 114 source records the four-source arm abstained in all controlled draws. The expanded transfer study adds real source admissions and evaluates them on independent review families."),
        slide("pilot", "C11.1  Freeze a larger evaluation", "Original human title-and-abstract decisions across six domains.",
              [(f"{len(frames['target_bank'])} candidates", "After text, label and family checks"), (f"{bank} eligible", "Eligibility from first-reviewer votes"),
               (f"{n} held out", f"{advances:,} Advances and {drops:,} Drops"), ("Matched audit", f"{audit:,} second-reader calls per arm")],
              "A separate transfer study used 36 additional review families and nine ordered pairs.",
              "The primary audit used one ordered pair and a random draw of 30 cross-domain families. Both audit arms see the same first-reviewer census and use the same exact inference. The expanded transfer study froze a separate random sample of 30 families and six follow-ups. Its 6,126 expert Advances were all paired-scored. A sample of 2,160 expert Drops measured workload. All source calls were issued before the target phase."),
        slide("external", "C11.2  Audit results at equal cost", "Same reviewer pair, same number of calls, different records sampled.",
              [("Uniform", f"{correct['uniform']}% expected correct"), ("Balanced", f"{correct['balanced']}% expected correct"),
               (f"{wins} of {n}", "Families gained at least 5 points"), (f"{points(primary['lower_95'])}%", "95% lower bound in the eligible bank")],
              f"The 50% null allows at most {primary['null_count']} wins in the entire bank. We directly observed {wins}.",
              f"The uniform audit samples from all expert Advances. The balanced audit deliberately allocates calls across first-reviewer misses and correct Advances. Both use the same intervals and audit budget. A correct decisive call agrees with the dependence category from the full vote census. The mean gain was {gain} points. The exact null tail is zero because its support ends at {primary['null_count']}. The one-sided 95% lower bound is {lower} of {bank}."),
        slide("limits", "C11.2  What transferred to new reviews", "Nine pairs and 36 fresh families. Both admissions use Nemo second.",
              [("Positive gap", f"{stats['TransferWarnSign']}/30 same sign\nGemma → Mistral"),
               ("Negative gap", f"{stats['TransferNegativeSign']}/30 same sign\nNemo → Haiku"),
               ("Haiku 4.5", f"{stats['TransferAdmitFalse']}/30 false admissions"),
               ("DeepSeek", f"{stats['TransferSecondFalse']}/30 false admissions")],
              f"95% bank lower bounds are {stats['TransferWarnLower']}% for replication and {stats['TransferAdmitLower']}% for false admissions.",
              "The source certificates were issued before fresh scoring. Gemma 3 27B followed by Mistral Small had 26 same-sign confirmations, one opposite result and three unresolved. Nemo followed by Haiku reproduced its negative warning in 3 of 30. Viguie 2020 admitted Haiku followed by Nemo and DeepSeek followed by Nemo. Each was correct on four, false on 24 and unresolved on two. Shared misses for Haiku followed by Nemo exceeded 5% on 15 sampled targets. Haiku with the strict DeepSeek variant gave 17 correct and 11 false admissions. The strict Nemo fallback pair saved no expert Drop screening work."),
        slide("power", "C11.2  What the result supports", "The confirmed gain applies to the eligible frozen review bank.",
              [("Coverage", f"{stats['BalancedCoverage']}% joint coverage under balanced sampling"),
               ("Health", f"{stats['HealthyWins']}/{stats['HealthyTotal']} met the gain threshold"),
               ("Interventions", f"{stats['ClinicalWins']}/{stats['ClinicalTotal']} met the gain threshold"),
               ("Transfer", "Requires comparable screening conditions")],
              "Historical audit precision and new-review decision accuracy are separate outcomes.",
              "The health and clinical intervention subgroups are descriptive. The audit result covers the original pair and eligible bank. In the expanded transfer study, the matched single source made more decisive correct calls on 28 families and fewer on none. Excluding fallback pairs left 12 such wins. The single source also made more false rejections. At 300 Advances, the separate matched historical audit gained correct calls only through fallback pairs. The source-majority baseline abstained on 180 of 270 pair-family comparisons. Predictive claims outside the frozen banks need evidence of comparable screening conditions."),
        slide("paper", "C11.3  Final ACL paper", "Eight pages for readers outside the course.",
              [("Method", "Exact risk and dependence intervals"), ("Evaluation", "Random family draw and matched budget"),
               ("Transfer", "Nine pairs on 36 new review families"), ("Limitations", "Archive validity and transfer are separate")],
              "The paper includes T7 related work and the T10-to-T11 iteration.",
              "Certifying Paired AI Screeners with a Stratified Audit presents both complete studies, signed dependence and admission outcomes, and the finite-population scope of each confidence bound."),
        slide("replay", "C11.4  Reproduce the evidence", "Replay all frozen votes and interval calculations offline.",
              [("Splits", "Original labels, pinned archives and seeds"), ("Inference", f"{stats['TransferPackets']} replayed transfer requests"),
               ("API spend", f"USD {stats['TransferSpend']} for transfer"), ("Staff time", f"{staff.replace('--', '–')} min estimated per prepared archive")],
              f"Zero new labels · USD {stats['CombinedSpend']} total with pilots · {machine_seconds} s median offline certificate.",
              f"C10.3 labor is a planning estimate for one prepared archive and pair. Verify labels and settings, configure and launch, review outputs, then interpret and record the decision. Archive curation, new labels, unattended inference and adjudication are outside the estimate. The original audit used {receipt_packets:,} scoring requests. The extension used {stats['TransferPromptTokens']} prompt tokens and {stats['TransferCompletionTokens']} completion tokens. Offline replay checks routes, prompts, splits, source issuance, billed receipts, exact family intervals and saved votes."),
    ]
    (args.output / "confirmatory-slides.json").write_text(json.dumps(deck, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
