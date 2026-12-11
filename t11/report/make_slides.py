"""Build the T11 section's native-slide text and speaker notes from frozen results."""
import argparse
import json
from pathlib import Path

from make_results import containment_count, unanimous_misses

T11 = Path(__file__).resolve().parents[1]


def slide(key, title, subtitle, cards, footer, notes):
    return {"key": key, "template": "cards", "text": [title, subtitle,
            *(word for card in cards for word in card), footer], "notes": notes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = json.loads((T11 / "hosted-output/results.json").read_text())
    s = results["summary"]["single"]["decisions"]["counts"]
    m = results["summary"]["matched_multi"]["decisions"]["counts"]
    hits_single = s["correct_admit"] + s["correct_reject"]
    hits_multi = m["correct_admit"] + m["correct_reject"]
    delta = 100 * results["matched_minus_single_correct_decisive_share"]
    formatted_delta = f"{delta:+.1f}" if delta else "0.0"
    usage = results["usage"]
    cardiac_misses, cardiac_total = unanimous_misses("cardiac")
    single_risk = containment_count(results, "single", "both_drop.false_exclusion")
    multi_risk = containment_count(results, "matched_multi", "both_drop.false_exclusion")
    single_gap = containment_count(results, "single", "independence_gap")
    multi_gap = containment_count(results, "matched_multi", "independence_gap")
    result = [
        {"key": "title", "template": "title",
         "text": ["Task T11", "Can a screening", "certificate transfer?",
                  "We compare one source review with four at the same scoring budget."],
         "notes": "Task T11 evaluates the certifier's admit, reject and abstain decisions for AI title and abstract screening."},
        slide("iteration", "C11.1  Match the source budget", "Keep the votes, thresholds, and held-out targets fixed.",
              [("One source", "Lopinavir plus ritonavir"), ("Four sources", "Equal weight within each expert class"),
               ("Each arm", "78 Advances and 36 Drops"), ("Held out", "Two reviews and six model pairs")],
              "Score each record once per model and reuse its vote across all comparisons.",
              "The archives contain title, abstract, criteria and original human Advance/Drop labels. We reran the routes in one-report mode after a packet-composition check."),
        slide("rules", "C11.1  Test the certificate’s calls", "Use a supported 5% shared-miss cap and a ±3-point gap band.",
              [("Admit", "Evidence supports both requirements"), ("Reject", "Evidence establishes either violation"),
               ("Abstain", "Evidence leaves a requirement unresolved"), ("95% bounds", "Finite archive and frozen votes")],
              "Source confidence and transfer to a new review are separate questions.",
              "The gap is Reviewer 2's miss rate when Reviewer 1 misses minus the rate when Reviewer 1 advances, among expert Advances."),
        slide("controls", "C11.1  Verify against known answers", "Both designs recover all four expected census decisions.",
              [("Independent", "Low error · admit"), ("Independent", "High error · reject"),
               ("Echo", "Rejects repeated misses"), ("No R1 misses", "Gap undefined · abstain")],
              "At 114 records, the four-review arm abstained in all draws for each case.",
              "Each case has 1,000 seeded draws at the matched pilot budget. The single-review arm rejected echoing in 961 draws. Under simulated shift, the exact low-error source admitted an echoing target."),
        slide("pilot", "C11.2  What transferred in the pilot", "Six pairs on cardiac surgery and clinical LLM screening.",
              [("One source", f"{hits_single} correct of 12"), ("Four sources", f"{hits_multi} correct of 12"),
               ("Difference", f"{formatted_delta} percentage points"),
               (f"{cardiac_misses} of {cardiac_total}", "Cardiac Advances missed by all four models")],
              f"Shared-miss rates inside source bounds · {single_risk[0]}/{single_risk[1]} for one review, "
              f"{multi_risk[0]}/{multi_risk[1]} for four.",
              f"The source decisions are identical. Single-source false rejections: {s['false_reject']}. "
              f"Matched four-source false rejections: {m['false_reject']}. The gaps fell inside source intervals in "
              f"{single_gap[0]} of {single_gap[1]} single-source and {multi_gap[0]} of {multi_gap[1]} four-source comparisons. "
              "Each of the six pairs shares the same two target reviews. Interval containment is descriptive."),
        slide("external", "C11.2  External archived check", "A separate CLEF replay uses reconstructed abstract labels.",
              [("12 targets", "Balanced archived review subsets"), ("15 pairs", "Six independently recorded models"),
               ("One source", "31 correct, 68 false admissions"), ("Four sources", "180 of 180 abstentions")],
              "Broader source coverage can reduce decisive calls when the sample per review is small.",
              "The replay reuses a published reconstruction and keeps it separate from the original first-stage label pilot. Each source arm scores 20 Advances and 20 Drops."),
        slide("limits", "C11.2  Insights and transfer limits", "Scaling depends on the number of reviews and naturally occurring misses.",
              [("12 candidates", "SYNERGY+ topic shortlist, including 3 borderline"), ("14 questions", "Public guideline data with stage labels"),
               ("689 Advances", "Largest review on the topic shortlist"), ("60 families", "Planning target for confirmatory transfer")],
              "Verify the source quota and power the paired family-level test before scaling.",
              "SYNERGY+ has 54 entries with both complete first-stage classes. The shortlist checks topics only. "
              "We still need to verify original labels, permitted text, family overlap and prior use. "
              "The planned single-source quota is roughly 12,000 Advances."),
        slide("power", "C11.2  How many reviews and records?", "The primary comparison needs independent review families.",
              [("300 Advances", "One shared-miss cap"), ("≈12,000", "Advances for the gap at 10% misses"),
               ("≈22,000", "Advances for the gap at 5% first-reviewer misses"),
               ("126–283", "Review families for a five-point transfer effect")],
              "These are planning estimates under explicit error rates and between-family variation.",
              "For 300 Advances, power is about 85% for the 5% shared-miss cap when the true shared rate is 2%. "
              "The gap examples target about 80% power at zero true gap and a 10% second-reviewer miss rate. "
              "The family count assumes 80% power, 5% two-sided size and paired standard deviations of 0.20 to 0.30."),
        slide("paper", "C11.3  Final ACL paper", "The paper follows the T10 finding through the new tests.",
              [("Method", "Certificate and finite-archive uncertainty"), ("Evaluation", "Controlled, hosted, and archived replay"),
               ("Insights", "When narrow samples lead to abstention"), ("Limitations", "Coverage and review-level transfer")],
              "The separate eight-page report includes T7 related work and a C11 crosswalk.",
              "The course slides summarize the results. The paper explains the settings, assumptions and empirical evidence for outside readers."),
        slide("replay", "C11.4  Reproduce the evidence", "Freeze the source, target, and protocol before scoring.",
              [("Splits", "Seeds, record IDs and file hashes"), ("Inference", "Pinned providers and frozen votes"),
               ("API spend", "USD " + f"{float(usage['cost_usd']):.4f}"), ("Expert labels", "0 new labels collected")],
              "Replay the analysis from saved outputs without API calls.",
              "The ledger records billed tokens, request IDs and response waits. Archive preparation and staff screening minutes were not measured in this experiment."),
    ]
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
