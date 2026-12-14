"""Summarize held-out detections and calibration checks."""

import numpy as np
import pandas as pd
from common import BINARY, SEEDS, binary_rows, read, require, write, write_table

COLLECTIONS = {"fold00": "Scripps", "fold02": "JASCO–ONC", "fold01": "DFO"}
METHODS = (
    BINARY,
    "natural_subtype_mixstyle",
    "natural_coarse_mixstyle",
    "natural_threeclass_mixstyle",
)
SITES = {
    "Cpe_Elz": "Cape Elizabeth",
    "Quin_Can": "Quinault Canyon",
    "BoundaryPass": "Boundary Pass",
    "HaroStraitNorth": "Haro Strait North",
    "HaroStraitSouth": "Haro Strait South",
    "StraitofGeorgia": "Strait of Georgia",
    "BarkleyCanyon": "Barkley Canyon",
}
RATES = ["AB_flag_rate", "HW_flag_rate", "annotated_negative_flag_rate", "target_recall"]


def validate(split, full, populations, gains):
    require(len(full) == 144 and len(split) == 480, "Incomplete transfer results")
    require(split.check_threshold.eq(split.test_threshold).all(), "Split threshold changed")
    np.testing.assert_allclose(split.AB_contribution + split.HW_contribution, split.difference)
    np.testing.assert_allclose(split.test_fpr, split.test_fp / split.test_negative)
    np.testing.assert_allclose(split.check_tpr, split.check_tp / split.check_positive)
    np.testing.assert_allclose(split.test_tpr, split.test_tp / split.test_positive)
    np.testing.assert_array_equal(full.AB_flagged + full.HW_flagged, full.flagged_negative_windows)
    np.testing.assert_array_equal(full.AB_windows + full.HW_windows, full.negative_windows)
    np.testing.assert_allclose(
        full.annotated_negative_flag_rate, full.flagged_negative_windows / full.negative_windows
    )
    np.testing.assert_allclose(
        full.target_recall, full.detected_target_windows / full.target_windows
    )
    keys = ["fold", "seed", "role", "alpha"]
    binary = full[full.method == BINARY].set_index(keys).sort_index()
    for col in ("target_windows", "detected_target_windows"):
        pd.testing.assert_series_equal(
            binary[col], populations.groupby(keys)[col].sum().sort_index(), check_dtype=False
        )
    raw = gains[gains.digital_gain_db == 0].set_index(keys).sort_index()
    for col in ("detected_target_windows", "flagged_negative_windows"):
        pd.testing.assert_series_equal(binary[col], raw[col], check_dtype=False)


def split_rates(split):
    columns = {
        "check_HW_fpr": "check_HW",
        "check_AB_fpr": "check_AB",
        "test_HW_fpr": "test_HW",
        "test_AB_fpr": "test_AB",
        "projected": "projected",
        "test_fpr": "observed",
        "difference": "difference",
        "maximum": "maximum",
        "over_max": "above_maximum",
    }
    groups = split.groupby(["fold", "alpha", "method"])
    for fold in ("fold00", "fold02"):
        for alpha in (0.01, 0.05):
            for method in METHODS:
                fits = groups.get_group((fold, alpha, method))
                require(len(fits) == 30, "Expected ten split comparisons per seed")
                yield {
                    "fold": fold,
                    "rule": alpha,
                    "objective": method,
                    **{key: fits[col].mean() for col, key in columns.items()},
                    "n_above_maximum": int(fits.over_max.gt(0).sum()),
                }


def thresholds(full, split):
    def stats(scores):
        if scores.empty:
            return None
        return {"n": len(scores), "mean": scores.mean(), "min": scores.min(), "max": scores.max()}

    held = full[(full.method == BINARY) & full.role.eq("holdout")]
    source = split[split.method == BINARY]
    for (fold, alpha), group in held.groupby(["fold", "alpha"]):
        selected = source[(source.fold == fold) & (source.alpha == alpha)]
        yield {
            "fold": fold,
            "collection": COLLECTIONS[fold],
            "alpha": alpha,
            "full": stats(group.threshold),
            "split": stats(selected.test_threshold),
        }


def population_rates(populations):
    def counts(rows):
        if rows.empty:
            return None
        rows = rows.sort_values("seed")
        require(tuple(rows.seed) == SEEDS, "Incomplete population counts")
        row = rows.iloc[0]
        return {
            "windows": int(row.target_windows),
            "recordings": int(row.recordings),
            "blocks": int(row.blocks),
            "detections": rows[["seed", "detected_target_windows"]].to_dict("records"),
            "recall": rows.target_recall.mean(),
        }

    for (fold, ecotype), group in populations.groupby(["fold", "ecotype"]):
        yield {
            "fold": fold,
            "collection": COLLECTIONS[fold],
            "ecotype": ecotype,
            "alpha": 0.01,
            "calibrate": counts(group[group.role == "calibrate"]),
            "holdout": counts(group[group.role == "holdout"]),
        }


def standardize(populations):
    named = populations[populations.ecotype.ne("Unspecified")]
    for fold in COLLECTIONS:
        for seed in SEEDS:
            rows = named[(named.fold == fold) & (named.seed == seed)]
            paired = rows.pivot(
                index="ecotype", columns="role", values=["target_windows", "target_recall"]
            ).dropna()
            n, recall = paired.target_windows, paired.target_recall
            yield {
                "fold": fold,
                "seed": seed,
                "common_labels": ",".join(sorted(paired.index)),
                "calibration_N": int(n.calibrate.sum()),
                "test_N": int(n.holdout.sum()),
                "calibration_recall": np.average(recall.calibrate, weights=n.calibrate),
                "reweighted_calibration_recall": np.average(recall.calibrate, weights=n.holdout),
                "test_recall": np.average(recall.holdout, weights=n.holdout),
            }


def flag_counts(rows):
    return {
        "n": len(rows),
        "full_flags": int(rows.full_seeds.sum()),
        "split_flags": int(rows.split_flags.sum()),
        "full_rate": rows.full_seeds.mean() / len(SEEDS),
        "split_rate": rows.split_flags.mean() / 30,
    }


def site_rates(windows, split, acoustic):
    for key, site in SITES.items():
        at_site = windows[windows.site.str.endswith("::" + key)]
        for label, group in at_site.groupby("raw_class"):
            fold = group.fold.unique().item()
            checks = split[split.fold == fold]
            rate = checks[f"check_{label}_fpr"].mean()
            count = flag_counts(group)
            expected = len(group) * rate
            contribution = (
                count["split_flags"] / len(checks) - expected
            ) / checks.test_negative.mean()
            row = {
                "fold": fold,
                "site": site,
                "label": label,
                **count,
                "recordings": group.recording.nunique(),
                "blocks": group.block.nunique(),
                "check_rate": rate,
                "contribution": contribution,
            }
            if fold == "fold00" and label == "AB":
                examples = acoustic.loc[group.id]
                row["inband_share_ge_1khz"] = {
                    "median": examples.above1_share.median(),
                    "median_by_file": examples.groupby("recording").above1_share.median().median(),
                }
            yield row


def level_groups(windows):
    for label, group in windows.groupby("raw_class"):
        median = group.low_decile_db.median()
        below = group.low_decile_db < median
        for half, rows in (("below", group[below]), ("at_or_above", group[~below])):
            yield {"label": label, "median_db_re_fs": median, "half": half, **flag_counts(rows)}


def exclusions(windows, split):
    rates = {label: split[f"check_{label}_fpr"].mean() for label in ("AB", "HW")}
    for name, rows in (
        ("all", windows),
        ("omit_sweep", windows[windows.sweep_similarity < 0.4]),
        ("farther_than_10s", windows[windows.nearest_KW_center_s > 10]),
        ("farther_than_30s", windows[windows.nearest_KW_center_s > 30]),
    ):
        observed = rows.split_flags.mean() / len(split)
        projected = rows.raw_class.map(rates).mean()
        yield {
            "analysis": name,
            "windows": len(rows),
            "AB_windows": rows.raw_class.eq("AB").sum(),
            "split_flags": rows.split_flags.sum(),
            "observed": observed,
            "projected": projected,
            "difference": observed - projected,
        }


def operating_points(results, keys):
    for key, group in results.groupby(keys):
        rates = group.groupby("role")[RATES].mean()
        yield {
            **dict(zip(keys, key)),
            "collection": COLLECTIONS[key[0]],
            "calibrate": rates.loc["calibrate"].to_dict(),
            "holdout": rates.loc["holdout"].to_dict(),
        }


def run(src, tables):
    tables.mkdir(parents=True, exist_ok=True)
    full = read(src / "full_counts.csv")
    split = read(src / "split_comparisons.csv")
    populations = read(src / "population_counts.csv")
    gains = read(src / "digital_gain.csv")
    validate(split, full, populations, gains)

    rates = pd.DataFrame(split_rates(split))
    write(rates, src / "split_summary.csv")
    write_table(tables / "split.json", rates.to_dict("records"))
    write_table(tables / "thresholds.json", thresholds(full, split))
    primary = binary_rows(populations)
    write_table(tables / "eco.json", population_rates(primary))
    write(pd.DataFrame(standardize(primary)), src / "population_standardization.csv")

    windows = read(src / "two_transfers_binary.csv")
    index = read(src / "acoustic_windows.csv")
    points = index[index.role == "all_SIO_annotated_negative"].set_index(
        "id", verify_integrity=True
    )
    require(len(index) == 201 and len(points) == 152, "Incomplete acoustic sample")
    require((points.all_full_flags > 0).sum() == 53, "Incomplete inspection set")
    require((points.full_seeds > 0).sum() == 20, "Full flag count changed")
    require((points.split_flags > 0).sum() == 29, "Split flag count changed")
    require(points.loc[points.split_flags > 0, "all_full_flags"].gt(0).all(), "Missing split case")

    checks = binary_rows(split)
    sites = list(site_rates(windows, checks, points))
    write_table(tables / "sites.json", sites)
    cols = ["fold", "site", "label", "n", "full_flags", "split_flags", "check_rate", "contribution"]
    contributions = pd.DataFrame(sites)[cols]
    write(contributions, src / "site_contributions.csv")
    for fold, group in contributions.groupby("fold"):
        np.testing.assert_allclose(
            group.contribution.sum(), checks[checks.fold == fold].difference.mean()
        )
    write_table(tables / "quiet.json", level_groups(points))
    sensitivity = exclusions(points, checks[checks.fold == "fold00"])
    write(pd.DataFrame(sensitivity), src / "acoustic_sensitivity.csv")
    gain = operating_points(binary_rows(gains), ["fold", "digital_gain_db", "alpha"])
    write_table(tables / "gain.json", gain)
    write_table(tables / "objectives.json", operating_points(full, ["fold", "method", "alpha"]))
