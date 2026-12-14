"""Recover day counts at two thresholds from matched block-deletion exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from release_data import ALL_FOLDS, manifest, member
from common import BINARY, read, require, write, write_table

FIT = ["fold", "method", "seed"]
BLOCK = ["fold", "block"]
COUNTS = {
    "target_windows": "targets",
    "detected_target_windows": "hits",
    "negative_windows": "nontargets",
    "flagged_negative_windows": "flags",
}


def inventory(path):
    rows = read(
        path,
        usecols=[
            "fold",
            "split",
            "site",
            "block",
            "block_utc",
            "recording_utc",
            "recording",
            "raw_class",
        ],
    )
    rows = rows.loc[rows.split == "holdout"].copy()
    require(rows.block_utc.notna().all(), "Missing file start")
    require(
        (rows.recording_utc // 86400).eq(rows.block_utc // 86400).all(),
        "Block date disagrees with file start",
    )
    rows["start_day"] = pd.to_datetime(rows.block_utc, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    rows["target"] = rows.raw_class.eq("KW")
    days = rows.groupby(BLOCK + ["site", "start_day"], as_index=False).agg(
        targets=("target", "sum"), windows=("target", "size"), recordings=("recording", "nunique")
    )
    require(not days.duplicated(BLOCK).any(), "Block spans sites or UTC start dates")
    require(
        not days.duplicated(["fold", "site", "start_day"]).any(), "Site-day split across blocks"
    )
    days["nontargets"] = days.pop("windows") - days.targets
    return days


def extract(exports, data):
    parts = []
    for fold in ALL_FOLDS:
        with manifest(exports, fold) as windows:
            parts.append(inventory(windows))
    write(pd.concat(parts, ignore_index=True), data / "day_inventory.csv")
    with member(exports, "01_report_001/runs/evidence/recording_sensitivity.csv") as source:
        deleted = read(source, usecols=FIT + ["alpha", "threshold", "removed_linked_unit", *COUNTS])
    require(deleted.removed_linked_unit.str.startswith("b:").all(), "Unexpected deletion unit")
    deleted["block"] = deleted.pop("removed_linked_unit").str[2:]
    write(deleted, data / "day_deletions.csv.gz")


def reconstruct(full, deleted, days):
    keys = FIT + ["alpha"]
    full = full.loc[full.role.eq("holdout"), keys + ["threshold", *COUNTS]]
    require(not days.duplicated(BLOCK).any(), "Duplicate block")
    require(not days.duplicated(["fold", "site", "start_day"]).any(), "Duplicate site-day")
    require(not deleted.duplicated(keys + ["block"]).any(), "Duplicate deletion")
    joined = deleted.merge(full, on=keys, suffixes=("_omit", ""), validate="many_to_one")
    require(len(joined) == len(deleted), "Unknown fitted detector")
    require(joined.threshold.eq(joined.threshold_omit).all(), "Threshold changed after omission")
    for col, name in COUNTS.items():
        joined[name] = joined[col] - joined[col + "_omit"]
    totals = joined.groupby(keys)[list(COUNTS.values())].sum().sort_index()
    expected = full.set_index(keys)[list(COUNTS)].rename(columns=COUNTS).sort_index()
    pd.testing.assert_frame_equal(totals, expected)
    pairs = joined[keys + ["block", "threshold", *COUNTS.values()]]
    check = pairs.merge(days, on=BLOCK + ["targets", "nontargets"], validate="many_to_one")
    expected_size = len(full[keys].merge(days[BLOCK], on="fold"))
    require(len(check) == len(pairs) == expected_size, "Day count differs from manifest")
    require(pairs.hits.between(0, pairs.targets).all(), "Out-of-range target count")
    require(pairs["flags"].between(0, pairs.nontargets).all(), "Out-of-range flag count")
    ids = FIT + ["block", "targets", "nontargets"]
    cols = ids + ["threshold", "hits", "flags"]
    first, second = [pairs.loc[pairs.alpha.eq(a), cols] for a in (0.01, 0.05)]
    paired = first.merge(second, on=ids, suffixes=("_1", "_5"), validate="one_to_one")
    require(len(paired) * 2 == len(pairs), "Unpaired rules")
    require(paired.threshold_5.le(paired.threshold_1).all(), "Inverted thresholds")
    require(paired.hits_5.ge(paired.hits_1).all(), "Inverted detections")
    require(paired.flags_5.ge(paired.flags_1).all(), "Inverted flags")
    return paired.sort_values(FIT + ["block"])


def summarize(paired):
    rows = []
    for key, group in paired.groupby(FIT):
        g = group.loc[group.targets > 0]
        already = g.hits_1.gt(0)
        now = g.hits_5.gt(0)
        extra = g.hits_5 - g.hits_1
        new = now & ~already
        one = g.targets.eq(1)
        result = dict(zip(FIT, key))
        result.update(
            target_days=len(g),
            target_windows=g.targets.sum(),
            days_1=already.sum(),
            days_5=now.sum(),
            days_added=new.sum(),
            extra_hits=extra.sum(),
            on_previous_days=extra[already].sum(),
            on_new_days=extra[new].sum(),
            previous_fraction=extra[already].sum() / extra.sum() if extra.sum() else np.nan,
            additional_flags=(group.flags_5 - group.flags_1).sum(),
            single_window_days=one.sum(),
            single_days_1=already[one].sum(),
            single_days_5=now[one].sum(),
        )
        rows.append(result)
    return pd.DataFrame(rows)


def run(data, tables=None):
    days = read(data / "day_inventory.csv")
    paired = reconstruct(read(data / "full_counts.csv"), read(data / "day_deletions.csv.gz"), days)
    summary = summarize(paired)
    require(len(summary) == 36, "Incomplete fit panel")
    write(summary, data / "day_summary.csv")
    primary = paired.loc[paired.method.eq(BINARY)]
    write(primary, data / "day_pairs.csv.gz")
    sr = read(data / "srkw_files.csv")
    subset = primary.loc[primary.fold.eq("fold00")].merge(sr, on="block", validate="many_to_one")
    require(len(subset) == 15 and subset.targets.eq(subset.windows).all(), "SRKW block mismatch")
    for seed, g in subset.groupby("seed"):
        require(g.hits_1.eq(g[f"det_{seed}"]).all(), "File-level recovery differs")
    pop = read(data / "population_counts.csv")
    pop = pop[
        (pop.method == BINARY)
        & (pop.fold == "fold00")
        & (pop.ecotype == "SRKW")
        & (pop.role == "holdout")
    ]
    for p in pop.itertuples():
        v = subset.loc[subset.seed.eq(p.seed), f"hits_{int(100 * p.alpha)}"]
        require(v.sum() == p.detected_target_windows, "Inconsistent SRKW total")
    write(subset[["block", "seed", "targets", "hits_1", "hits_5"]], data / "srkw_rule_pairs.csv")
    if tables is not None:
        tables.mkdir(parents=True, exist_ok=True)
        binary = summary.loc[summary.method == BINARY].sort_values(["fold", "seed"])
        rows = binary.astype(object).where(binary.notna(), None).to_dict("records")
        write_table(tables / "site_days.json", rows)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--tables", type=Path, help="directory for site_days.json")
    args = parser.parse_args()
    if args.exports:
        extract(args.exports, args.data)
    print(run(args.data, args.tables).query("method == @BINARY").to_string(index=False))
