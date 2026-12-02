"""Check that the portable data bundle still produces the presentation results."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from certifier.inputs import read_json


class ReplayTests(unittest.TestCase):
    def test_full_replay_from_the_bundled_votes(self):
        with TemporaryDirectory() as directory:
            result = Path(directory)
            subprocess.run(
                [sys.executable, "-B", "-m", "certifier.replay", "--output", str(result)],
                check=True,
                capture_output=True,
                text=True,
            )
            source = read_json(result / "source-certificate.json")
            self.assertEqual(source["paired_counts"]["Keep"]["DD"]["observed"], 4)
            self.assertAlmostEqual(source["independence_on_advances"]["estimate"], 1 - 34 / 74)
            self.assertEqual(source["independence_on_advances"]["status"], "meaningful_positive_dependence")

            transfer = read_json(result / "transfer.json")
            outcomes = {row["target"]: row["findings"]["independence"]["outcome"]
                        for row in transfer["episodes"]}
            self.assertEqual(outcomes, {"ivm": "confirmed", "raynauds": "unresolved_target"})

            audit = read_json(result / "ivm-iteration-sensitivity.json")["designs"]
            self.assertAlmostEqual(audit["reviewer1_stratified"]["mean_gap_interval_width_when_defined"], .448)
            self.assertEqual(audit["reviewer1_stratified"]["mean_reviewer1_misses_observed"], 2)

            comparisons = read_json(result / "policy-comparisons.json")["reviews"]
            self.assertEqual(comparisons["lpvr"]["fixed"]["agreement_quote"]["scored_excluded"]["Keep"], 2)
            self.assertEqual(comparisons["ivm"]["fixed"]["agreement_quote"]["scored_excluded"]["Keep"], 0)
