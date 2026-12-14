"""Verify sample membership using the original annotations, split blocks and manifests."""

import argparse
from pathlib import Path

import pandas as pd
from release_data import DEFAULT_EXPORTS, annotated_windows
from common import BASE, FOLDS, read, require


def choose(manifest, blocks):
    dfo = manifest[manifest.split.eq("calibrate") & manifest.group.eq("DFO")]
    dfo = dfo.merge(blocks[["block", "side"]], on="block", how="left", validate="m:1")
    require(dfo.side.notna().all(), "DFO split assignments missing")
    dfo = dfo.sort_values("id")
    controls = dfo[dfo.raw_class.isin(["AB", "HW"])].groupby(["raw_class", "side"]).head(200)
    source = dfo[dfo.raw_class.eq("KW") & dfo.Ecotype.eq("SRKW")].head(81)
    test = manifest[manifest.split.eq("holdout")].sort_values("id")
    targets = test[test.raw_class.eq("KW") & test.Ecotype.eq("SRKW")].head(81)
    other = test[test.raw_class.isin(["AB", "HW"])]
    selected = pd.concat([controls, source, other.assign(side=-1), targets.assign(side=-1)])
    selected["side"] = selected.side.astype(int)
    return selected.sort_values("id")


def verify(exports, annotations):
    src = BASE / "data"
    expected = read(src / "control_windows.csv.gz")
    blocks = read(src / "check_blocks.csv")
    labels = read(annotations, usecols=["Soundfile", "Ecotype"], low_memory=False)
    labels.index += 2
    chosen = []
    for f in FOLDS:
        m = annotated_windows(exports, f, labels)
        subset = choose(m, blocks.loc[blocks.fold.eq(f) & blocks.repeat.eq(0)])
        chosen.append(subset[expected.columns])
    actual = pd.concat(chosen, ignore_index=True)
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    print(f"Matched {len(actual):,} fold-window pairs, {actual.id.nunique():,} distinct windows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--exports", type=Path, default=DEFAULT_EXPORTS, help="exports ZIP or extracted directory"
    )
    p.add_argument("--annotations", type=Path, required=True, help="Original Annotations.csv")
    args = p.parse_args()
    verify(args.exports, args.annotations)
