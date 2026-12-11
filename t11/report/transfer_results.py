"""Read independently verified transfer results for the paper and course deck."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / "transfer" / "fresh-run"


def read(name):
    return json.loads((RUN / f"{name}.json").read_text())


def transfer_values():
    frames, results, verified = (read(name) for name in ("frames", "results", "verified"))
    if verified["result_sha256"] != sha256((RUN / "results.json").read_bytes()).hexdigest():
        raise ValueError("Generate report numbers only from the independently replayed transfer result")
    sample = set(frames["target_sample"])
    all_rows = results["comparisons"]
    primary = [r for r in all_rows if r["family"] in sample]
    source = read("issued")["certificates"]
    bounds = results["random_sample_pair_bounds"]
    subgroup = lambda pair, arm: [r for r in primary if r["pair"] == pair and r["arm"] == arm]
    stats = {"TransferBank": len(frames["target_bank"]), "TransferSample": len(sample),
             "TransferReserve": len(frames["target_reserve"]),
             "TransferPairs": len(source), "TransferPackets": f"{sum(verified['packets'].values()):,}",
             "TransferSpend": f"{float(verified['study_cost_usd']):.4f}",
             "CombinedSpend": f"{float(verified['project_cost_usd']):.4f}"}
    labels = Counter(r["label"] for name in frames["target_bank"] for r in frames["frames"][name]["inputs"])
    stats |= {"TransferAdvances": f"{labels['Keep']:,}", "TransferDrops": f"{labels['Drop']:,}"}
    for field, label in (("prompt_tokens", "PromptTokens"), ("completion_tokens", "CompletionTokens")):
        stats["Transfer" + label] = f"{sum(r[field] for r in verified['tokens'].values()):,}"
    for arm, prefix in [("single", "One"), ("four", "Four"), ("majority", "Majority")]:
        calls = Counter(r["outcome"] for r in primary if r["arm"] == arm)
        stats["Transfer" + prefix + "Correct"] = calls["correct_admit"] + calls["correct_reject"]
        stats["Transfer" + prefix + "Abstain"] = calls["source_abstention"]
        stats["Transfer" + prefix + "FalseReject"] = calls["false_reject"]
    for pair, arm, prefix in [("BD", "single", "Warn"), ("LH", "admission_lead", "Admit"),
                              ("JH", "admission_lead", "Second"), ("HL", "admission_lead", "Negative"),
                              ("LP", "single", "Control"), ("LQ", "admission_lead", "Strict")]:
        rows = subgroup(pair, arm)
        calls = Counter(r["outcome"] for r in rows)
        dependence = Counter(r["dependence_transfer"] for r in rows)
        full = results["full_bank_counts"][f"{arm}/{pair}"]
        for suffix, count in [("Correct", calls["correct_admit"] + calls["correct_reject"]),
                              ("False", calls["false_admit"] + calls["false_reject"]),
                              ("Unresolved", calls["target_unresolved"]),
                              ("Sign", dependence["confirmed"]), ("Opposite", dependence["contradicted"]),
                              ("GapUnresolved", dependence["target_unresolved"]),
                              ("HighRisk", sum(r["risk"] > .05 for r in rows)),
                              ("RiskHits", sum(r["risk_contained"] is True for r in rows)),
                              ("AllFalse", full.get("false_admit", 0)),
                              ("AllSign", full.get("dependence_confirmed", 0))]:
            stats["Transfer" + prefix + suffix] = count
        metric = "false_admit" if rows[0]["source_action"] == "admit" else "dependence_confirmed"
        lower = bounds[f"{arm}/{pair}"][metric]["lower_95_one_sided"]
        stats["Transfer" + prefix + "Lower"] = f"{100 * lower:.1f}"
    admitting_archive = source["LH"]["admission_lead"]
    stats["TransferLeadAdvances"] = admitting_archive["population"]["Keep"]
    stats["TransferLeadYield"] = f"{100*(1-admitting_archive['metrics']['both_drop']['false_advance']['estimate']):.1f}"
    stats["TransferFourLosses"] = results["paired_family_comparison"]["four_source_losses"]["count"]
    stats["TransferFourWins"] = results["paired_family_comparison"]["four_source_wins"]["count"]
    nonfallback_pairs = {r["pair"] for r in primary if "P" not in r["pair"]}
    stats["TransferNaturalWins"] = sum(
        sum(r["outcome"] in ("correct_admit", "correct_reject") for r in primary
            if r["pair"] in nonfallback_pairs and r["family"] == name and r["arm"] == "single") >
        sum(r["outcome"] in ("correct_admit", "correct_reject") for r in primary
            if r["pair"] in nonfallback_pairs and r["family"] == name and r["arm"] == "four") for name in sample)
    audit = read("stratified-results")
    for arm in ("uniform", "balanced"):
        stats["TransferAudit" + arm.title()] = sum(
            r["sample_bounds"]["decisive_correct"]["count"] for key, r in audit.items()
            if key.endswith(f"/300/{arm}"))
        stats["TransferAudit" + arm.title() + "Natural"] = sum(
            r["sample_bounds"]["decisive_correct"]["count"] for key, r in audit.items()
            if key.split("/")[0] in nonfallback_pairs and key.endswith(f"/300/{arm}"))
    return stats
