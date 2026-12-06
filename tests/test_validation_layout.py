"""Check the frozen source identity and the evidence paths used by team members."""
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_frozen import DENS, FREEZE, OUTPUT, SEEDS, identity


class ValidationLayoutTest(unittest.TestCase):
    def test_frozen_source_identity(self):
        self.assertEqual(identity(), FREEZE["fingerprint"])

    def test_public_results_match_episode_files(self):
        with (OUTPUT / "episodes.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        cases = {(int(r["seed"]), float(r["density"])) for r in rows}
        self.assertEqual(cases, {(s, d) for s in SEEDS for d in DENS})
        self.assertEqual(len(rows), len(cases))
        for row in rows:
            record = OUTPUT / row["record"]
            meta = json.loads(record.read_text())
            self.assertEqual((meta["seed"], meta["density"]), (int(row["seed"]), float(row["density"])))
            self.assertTrue(record.with_suffix(".npz").is_file())
