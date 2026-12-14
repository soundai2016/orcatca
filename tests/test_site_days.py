"""Check paired rules against the recording inventory and the exported omissions."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from common import BINARY, read
from site_days import reconstruct, summarize


class TestSiteDays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = ROOT / "data"
        cls.days = read(data / "day_inventory.csv")
        cls.full = read(data / "full_counts.csv")
        cls.deleted = read(data / "day_deletions.csv.gz")
        cls.pairs = reconstruct(cls.full, cls.deleted, cls.days)
        cls.summary = summarize(cls.pairs)

    def test_unique_dates_and_counts(self):
        self.assertFalse(self.days.duplicated(["fold", "site", "start_day"]).any())
        self.assertEqual(len(self.days), 681)
        self.assertEqual(len(self.deleted), 16344)
        self.assertEqual(len(self.pairs), 8172)
        result = self.summary
        self.assertTrue(result.on_previous_days.add(result.on_new_days).eq(result.extra_hits).all())
        self.assertEqual(result.previous_fraction.count(), 34)
        self.assertTrue(result.previous_fraction.isna().eq(result.extra_hits.eq(0)).all())

    def test_increments(self):
        primary = self.summary.loc[self.summary.method == BINARY].sort_values("seed")
        scripps = primary.loc[primary.fold == "fold00"]
        self.assertEqual(scripps.days_added.tolist(), [3, 1, 0])
        self.assertEqual(scripps.extra_hits.tolist(), [695, 456, 397])
        dfo = self.pairs.query('method == @BINARY and fold == "fold01" and seed == 17')
        added = dfo.loc[dfo.hits_1.eq(0) & dfo.hits_5.gt(0)]
        self.assertEqual((len(added), added.hits_5.sum(), added.targets.eq(1).sum()), (21, 29, 12))

    def test_population_shares(self):
        shares = read(ROOT / "data" / "population_representation.csv")
        subset = shares.loc[shares.fold.eq("fold00") & shares.ecotype.eq("SRKW")]
        shares_by_fit = subset.pivot(index="seed", columns="alpha", values="detected_share")
        self.assertEqual(shares_by_fit.shape, (3, 2))
        self.assertEqual((100 * shares_by_fit[0.01]).round(1).tolist(), [1.9, 2.3, 2.1])
        self.assertEqual((100 * shares_by_fit[0.05]).round(1).tolist(), [2.7, 3.1, 2.8])

    def test_duplicate_omission(self):
        rows = pd.concat([self.deleted, self.deleted.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate deletion"):
            reconstruct(self.full, rows, self.days)

    def test_changed_threshold(self):
        rows = self.deleted.copy()
        rows.loc[0, "threshold"] += 0.001
        with self.assertRaisesRegex(ValueError, "Threshold changed"):
            reconstruct(self.full, rows, self.days)

    def test_reversed_rules(self):
        def flip(frame):
            return frame.replace({"alpha": {0.01: 0.05, 0.05: 0.01}})

        with self.assertRaisesRegex(ValueError, "Inverted thresholds"):
            reconstruct(flip(self.full), flip(self.deleted), self.days)
