"""Exercise the detector's threshold, split and transfer code without neural network weights."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orcatca import __version__
from orcatca.analysis import crossfit_plan, decomposition, rates
from orcatca.cli import build_parser
from orcatca.config import load
from orcatca.metrics import fpr_threshold
from orcatca.utils import sha256


def table(name):
    return pd.read_csv(ROOT / "data" / name, float_precision="round_trip")


class TestReplay(unittest.TestCase):
    def test_model_and_configurations(self):
        self.assertEqual(__version__, "2.5.0")
        # Frozen checkpoints require the same architecture. Administrative files
        # and the removed pre-release source manifest are not runtime inputs.
        model = "src/orcatca/model.py"
        self.assertEqual(
            sha256(ROOT / model),
            "8fcd6d2c29832007d67f01478af39506c669d51df5f00c413a9592db767404ab",
        )
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            self.assertTrue(load(path))

    def test_gpu_defaults(self):
        cli = build_parser()
        init = cli.parse_args(["gpu-init", "--data-root", "corpus"])
        plan = cli.parse_args(["gpu-plan", "--config", "gpu.yaml", "--out", "plan"])
        for args in (init, plan):
            self.assertEqual(args.gpus, [0, 1])
            self.assertEqual((args.updates, args.warmup, args.timeout), (12, 2, 1200))
            self.assertIsNone(args.profile)
        self.assertFalse(init.start)
        check = cli.parse_args(["gpu-check", "--gpus", "2"])
        self.assertEqual(check.gpus, [2])
        self.assertEqual(check.profile, "rtx6000_ada_dual")

    def test_ties_and_threshold_equality(self):
        rows = [dict(label=0, raw_class="AB") for _ in range(100)]
        scores = np.array([0.91, 0.91] + [0.2] * 98)
        threshold = fpr_threshold(rows, scores, 0.01)
        self.assertEqual(threshold, np.nextafter(0.91, np.inf))
        self.assertEqual(rates(rows, scores, threshold)["fp"], 0)
        self.assertEqual(rates(rows, scores, 0.91)["fp"], 2)
        self.assertEqual(fpr_threshold(rows, scores, 0.05), np.nextafter(0.2, np.inf))
        scores[:2] = 1.0
        self.assertGreater(fpr_threshold(rows, scores, 0.01), 1.0)
        scores[0] = np.nan
        with self.assertRaises(ValueError):
            fpr_threshold(rows, scores, 0.01)

    def test_stricter_label_and_sparse_class(self):
        rows = [dict(label=0, raw_class=c) for c, n in [("AB", 100), ("HW", 14)] for _ in range(n)]
        scores = np.array([0.9, 0.8] + [0.1] * 98 + [0.86] + [0.12] * 13)
        for alpha in (0.01, 0.05):
            threshold = fpr_threshold(rows, scores, alpha)
            self.assertEqual(threshold, np.nextafter(0.86, np.inf))
            self.assertEqual(rates(rows, scores, threshold)["HW_fp"], 0)
        self.assertLess(
            fpr_threshold(rows, scores, 0.01, by_subtype=False), np.nextafter(0.9, np.inf)
        )
        self.assertEqual(fpr_threshold(rows[::-1], scores[::-1], 0.01), threshold)

    def test_source_partitions(self):
        settings = load(ROOT / "configs/recorded.yaml")["evaluation"]
        membership = table("calibration_membership.csv.gz")
        ref = table("check_blocks.csv")
        for k, (fold, group) in enumerate(membership.groupby("fold", sort=True)):
            rows = group.assign(label=group.raw_class.eq("KW").astype(int)).to_dict("records")
            result = crossfit_plan(rows, settings, repeats=5, seed=20261029 + k)
            if fold == "fold01":
                self.assertEqual(result["status"], "not_estimable")
                self.assertEqual((result["subtype"], result["available_units"]), ("HW", 2))
                continue
            self.assertEqual(result["status"], "ready")
            self.assertEqual(len(result["plans"]), 5)
            for plan in result["plans"]:
                self.assertFalse(set(plan["left"]) & set(plan["right"]))
                self.assertEqual(len(plan["left"]) + len(plan["right"]), len(rows))
                for side, part in enumerate(["right", "left"]):
                    expected = ref[
                        (ref.fold == fold) & (ref.repeat == plan["repeat"]) & (ref.side == side)
                    ]
                    self.assertEqual(set(group.iloc[plan[part]].block), set(expected.block))
                    self.assertEqual(len(plan[part]), expected[["AB", "HW", "KW"]].sum().sum())

    def test_all_binary_thresholds(self):
        t = table("binary_thresholds.csv")
        self.assertEqual(len(t), 276)
        self.assertTrue(t["saved_matches_recomputed"].all())
        np.testing.assert_array_equal(np.nextafter(t.boundary_score, np.inf), t.label_cutoff)
        keys = ["fold", "method", "seed", "alpha", "procedure", "repeat", "side"]
        groups = t.groupby(keys, dropna=False)
        self.assertEqual(groups.ngroups, 138)
        np.testing.assert_array_equal(groups.label_cutoff.transform("max"), t.selected_threshold)
        self.assertTrue(t.selected_errors.le(t.allowed_errors).all())

    def test_transfer_implementation(self):
        all_scores = table("transfer_scores.csv")
        comparisons = table("split_comparisons.csv")
        seen = 0
        for (fold, method, seed), group in all_scores.groupby(["fold", "method", "seed"]):
            rows = group.assign(label=0).to_dict("records")
            for c in comparisons[
                (comparisons.fold == fold)
                & (comparisons.method == method)
                & (comparisons.seed == seed)
            ].itertuples():
                result = rates(rows, group.score.to_numpy(), c.test_threshold)
                self.assertEqual((result["AB_fp"], result["HW_fp"]), (c.test_AB_fp, c.test_HW_fp))
                source = {
                    name: getattr(c, "check_" + name)
                    for name in ["AB_n", "AB_fpr", "HW_n", "HW_fpr", "fpr"]
                }
                value = decomposition(source, result)
                self.assertAlmostEqual(value["mixture_only"], c.projected, places=13)
                self.assertAlmostEqual(
                    value["target_weighted_conditional"], c.difference, places=13
                )
                self.assertAlmostEqual(value["identity_residual"], 0.0, places=13)
                seen += 1
        self.assertEqual(seen, 480)


if __name__ == "__main__":
    unittest.main()
