"""Check the numeric exports against the saved fold and window data."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import report
import site_days
from common import BINARY, read, write_table
from field_checks import bout_ids, coverage


class TestTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.data = Path(tmp.name) / "data"
        cls.tables = Path(tmp.name) / "table_rows"
        shutil.copytree(ROOT / "data", cls.data)
        report.run(cls.data, cls.tables)
        site_days.run(cls.data, cls.tables)

    def rows(self, name):
        return json.loads((self.tables / f"{name}.json").read_text(encoding="utf-8"))

    def test_table_set(self):
        sizes = {
            "split": 16,
            "thresholds": 6,
            "eco": 15,
            "sites": 9,
            "quiet": 4,
            "gain": 15,
            "objectives": 24,
            "site_days": 9,
        }
        self.assertEqual({p.name for p in self.tables.iterdir()}, {f"{k}.json" for k in sizes})
        for name, size in sizes.items():
            rows = self.rows(name)
            self.assertEqual(len(rows), size)
            json.dumps(rows, allow_nan=False)
            self.assertTrue(all(isinstance(row, dict) for row in rows))

    def test_split_precision(self):
        expected = read(ROOT / "data/split_summary.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(self.rows("split")), expected, check_exact=True)

    def test_missing_data(self):
        for row in self.rows("thresholds"):
            self.assertEqual(row["full"]["n"], 3)
            if row["fold"] == "fold01":
                self.assertIsNone(row["split"])
            else:
                self.assertEqual(row["split"]["n"], 30)
        labels = {(r["fold"], r["ecotype"]): r for r in self.rows("eco")}
        self.assertIsNone(labels["fold00", "NRKW"]["holdout"])
        sr = labels["fold00", "SRKW"]["holdout"]
        self.assertEqual((sr["windows"], sr["recordings"]), (81, 5))
        self.assertEqual([v["detected_target_windows"] for v in sr["detections"]], [28, 37, 40])

    def test_zero_gain(self):
        primary = {
            r["fold"]: r
            for r in self.rows("objectives")
            if r["method"] == BINARY and r["alpha"] == 0.01
        }
        for row in self.rows("gain"):
            if row["digital_gain_db"] == 0:
                for role in ("calibrate", "holdout"):
                    self.assertEqual(row[role], primary[row["fold"]][role])

    def test_scripps_background(self):
        rows = [r for r in self.rows("sites") if r["fold"] == "fold00" and r["label"] == "AB"]
        self.assertEqual(sum(r["split_flags"] for r in rows), 280)
        self.assertEqual(sum(r["n"] for r in rows), 52)
        for row in rows:
            share = row["inband_share_ge_1khz"]
            self.assertTrue(0 <= share["median"] <= 1)
            self.assertTrue(0 <= share["median_by_file"] <= 1)
        levels = [r for r in self.rows("quiet") if r["label"] == "AB"]
        self.assertEqual(sum(r["full_flags"] for r in levels), 27)
        self.assertAlmostEqual(levels[0]["median_db_re_fs"], -71.5666343394)

    def test_days_by_seed(self):
        days = pd.DataFrame(self.rows("site_days"))
        reference = read(ROOT / "data/day_summary.csv")
        expected = reference[reference.method == BINARY].reset_index(drop=True)
        pd.testing.assert_frame_equal(days, expected, check_exact=True)

    def test_nonfinite_values(self):
        path = self.data / "invalid.json"
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                write_table(path, [{"score": value}])
            self.assertFalse(path.exists())


class TestBouts(unittest.TestCase):
    def test_gap_and_overlap(self):
        windows = pd.DataFrame(
            {
                "recording": ["a", "b", "a", "a", "a"],
                "annotation_start_s": [0, 1, 1, 1805, 3607],
                "annotation_end_s": [5, 3, 2, 1806, 3608],
            }
        )
        self.assertEqual(bout_ids(windows, 30).tolist(), [1, 3, 1, 1, 2])

    def test_recording_totals(self):
        data = ROOT / "data"
        counts = pd.DataFrame(coverage(read(data / "native_bands.csv"), data))
        reference = read(data / "bout_counts.csv")
        pd.testing.assert_frame_equal(counts, reference)
        at_30 = counts[counts.minutes == 30]
        self.assertEqual(len(at_30), 6)
        self.assertTrue(at_30.detected_bouts.eq(6).all())
        at_10 = counts[(counts.minutes == 10) & (counts.alpha == 0.01)]
        self.assertEqual(at_10.detected_bouts.tolist(), [6, 7, 7])
