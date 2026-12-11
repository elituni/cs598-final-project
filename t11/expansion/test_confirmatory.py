"""Check study design gates and statistics without invoking the model provider."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyze_confirmatory import family_test, issue
from confirmatory import PROTOCOL, StudyLedger, source_design, target_design, policy, hosted
from study import read, write


def family(name, advances, drops):
    rows = [{"id": sha256(f"{name}/{y}/{i}".encode()).hexdigest()[:20], "label": y}
            for y, n in (("Keep", advances), ("Drop", drops)) for i in range(n)]
    first = {r["id"]: ("D" if i < max(2, advances//6) or r["label"] == "Drop" else "K")
             for i, r in enumerate(rows)}
    return {"inputs": rows, "domain": "fixture"}, first


class ConfirmatoryProtocol(unittest.TestCase):
    def test_a_lost_billed_response_counts_without_becoming_a_vote(self):
        from decimal import Decimal
        with TemporaryDirectory() as temp:
            path = Path(temp) / "packets.jsonl"
            ledger = StudyLedger(path, Decimal(".4"))
            attempt = ledger.reserve("p", Decimal(".01"), {"family": "test", "slot": "B", "id": "record"})
            info = {"data": {"usage": Decimal(".40005"), "limit": 20, "is_free_tier": False}}
            with patch.object(hosted, "api", return_value=info), patch("confirmatory.time.sleep"):
                ledger.verify_account("test")
            self.assertEqual(ledger.log.rows[-1]["attempt"], attempt)
            self.assertEqual(StudyLedger(path, Decimal(".4")).spent, Decimal(".00005"))
            self.assertFalse(ledger.responses)
            self.assertFalse(ledger.active)

    def test_irregular_output_advances_and_retains_the_billed_receipt(self):
        from decimal import Decimal
        with TemporaryDirectory() as temp:
            path = Path(temp) / "packets.jsonl"
            ledger = StudyLedger(path, Decimal(0))
            attempt = ledger.reserve("packet", Decimal(".01"), {"family": "test", "slot": "B", "id": "record"})
            response = {"id": "test-id", "model": hosted.PANEL["models"]["B"]["id"], "provider": "DeepInfra",
                        "usage": {"cost": ".00004", "prompt_tokens": 1000, "completion_tokens": 2},
                        "choices": [{"message": {"content": "D A"}, "finish_reason": "stop"}]}
            self.assertEqual(ledger.finish("packet", attempt, response, .1, "B", ["record"]), {"record": "K"})
            reread = StudyLedger(path, Decimal(0))
            self.assertEqual(reread.responses, {"packet": {"record": "K"}})
            self.assertTrue(reread.log.rows[-1]["advance_on_unusable_output"])
            self.assertEqual(reread.spent, Decimal(".00004"))

    def test_target_draw_uses_one_family_and_uses_first_votes_only(self):
        names = [f"target-{i}" for i in range(40)]
        cases = {name: family(name, 60, 40) for name in names}
        manifest = {"target_bank": names, "frames": {k: p[0] for k, p in cases.items()}}
        first = {k: p[1] for k, p in cases.items()}
        selected = target_design(manifest, first)
        self.assertEqual(selected, target_design(manifest, first))
        self.assertEqual(selected["eligible_count"], 40)
        self.assertEqual(len(set(selected["target_families"])), PROTOCOL["target_families"])
        self.assertEqual(set(selected["policies"].values()), {1.0})
        self.assertTrue(all(policy("K", row["id"], .3) == "K" for row in cases[names[0]][0]["inputs"]))

    def test_full_family_test_obeys_exact_one_sided_size(self):
        for population, sample in ((31, 30), (35, 30), (40, 30), (50, 30), (100, 30)):
            outcomes = [family_test(population, sample, k, .05) for k in range(sample + 1)]
            self.assertTrue(all(a["p_one_sided"] >= b["p_one_sided"] - 1e-12
                                for a, b in zip(outcomes, outcomes[1:])))
            self.assertTrue(outcomes[-1]["reject_null"])
            self.assertFalse(outcomes[0]["reject_null"])

    def test_matched_source_issues_reproducibly_with_prespecified_quotas(self):
        source = [f"source-{i}" for i in range(4)]
        cases = {name: family(name, 110, 40) for name in source}
        manifest = {"source": source, "frames": {k: p[0] for k, p in cases.items()}}
        picked = source_design(manifest)
        self.assertEqual(sum(map(len, picked["single"].values())), 140)
        self.assertEqual(sum(map(len, picked["four"].values())), 140)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            write(path/"manifest.json", manifest)
            write(path/"reviewer1.json", {k:p[1] for k,p in cases.items()})
            write(path/"source-reviewer2.json", {k:p[1] for k,p in cases.items()})
            write(path/"source-samples.json", picked)
            write(path/"selection.json", {"selection": "fixture"})
            issue(path, path/"manifest.json")
            issued = read(path/"issued.json")
            self.assertEqual(set(issued["certificates"]), {"single", "four"})
            issue(path, path/"manifest.json")
            self.assertEqual(read(path/"issued.json"), issued)


if __name__ == "__main__":
    unittest.main()
