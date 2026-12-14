"""Frozen detector inputs, fitting rule, split integrity and paired switches."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from common import at16, read
from comparisons import panel, threshold
from rescore import features, measure


class TestLevelControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = ROOT / "data"
        cls.p = p
        cls.windows = read(p / "control_windows.csv.gz")
        cls.models = read(p / "control_models.csv")
        cls.scores = read(p / "control_scores.csv.gz")

    def test_window_contract(self):
        signal = np.zeros(80_000, dtype=np.float32)
        self.assertIs(at16(signal, 16_000), signal)
        self.assertEqual(at16(signal.repeat(2), 32_000).shape, signal.shape)
        for invalid in (signal[:-1], signal[:, None], signal + np.nan):
            with self.assertRaisesRegex(ValueError, "mono window"):
                at16(invalid, 16_000)

    def test_common_scale(self):
        x = np.random.default_rng(17).normal(0, 0.03, size=80000).astype("float32")
        a, la = measure(x)
        b, lb = measure(x * 2)
        self.assertAlmostEqual(lb - la, 20 * np.log10(2), places=10)
        self.assertEqual(features(a, la).shape, (3, 1, 234, 497))
        np.testing.assert_array_equal(features(a, la)[1:], features(b, lb)[1:])

    def test_threshold_excludes_ties(self):
        df = pd.DataFrame(dict(raw_class=np.repeat(["HW", "AB"], 200), score=np.zeros(400)))
        df.loc[:2, "score"] = [0.55, 0.9, 0.55]
        df.loc[200:202, "score"] = [0.3, 0.4, 0.3]
        t = threshold(df, "score")
        self.assertEqual(t, np.nextafter(0.55, np.inf))
        self.assertEqual((df.score >= t).sum(), 1)

    def test_provenance(self):
        t = panel(self.windows, self.models, self.scores, self.p)
        self.assertEqual(t.groupby("fold").size().tolist(), [1114, 2230])
        self.assertEqual(t.id.nunique(), 3294)
        with self.assertRaisesRegex(ValueError, "release mismatch"):
            panel(self.windows, self.models.assign(version="other"), self.scores, self.p)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            panel(self.windows, self.models.assign(sha256="wrong"), self.scores, self.p)

    def test_transfer_changes(self):
        d = read(self.p / "control_comparisons.csv")
        z = d[(d.protocol == "subset") & (d["transform"] == "rms60")]
        self.assertEqual(len(z), 12)
        self.assertTrue(z.difference.gt(0).all() and z.difference_change.lt(0).all())
        a = read(self.p / "control_fidelity.csv")
        self.assertEqual(a.n.sum(), 4260)
        self.assertEqual(a.full_flips.sum(), 0)
        self.assertEqual(a.split_flips.sum(), len(read(self.p / "control_mismatches.csv")))

    def test_srkw_file_counts(self):
        t = read(self.p / "control_srkw_files.csv")
        f = t[t.fold.eq("fold00") & t["transform"].eq("rms60")]
        self.assertTrue((f.raw - f.lost + f.gained == f.normalized).all())
        self.assertEqual(f.groupby("seed").raw.sum().tolist(), [28, 37, 40])
        self.assertEqual(f.groupby("seed").normalized.sum().tolist(), [21, 25, 33])
        self.assertEqual(f.groupby("recording").lost.sum().max(), 23)
        self.assertEqual(f.lost.sum(), 26)
        self.assertEqual(f.gained.sum(), 0)
