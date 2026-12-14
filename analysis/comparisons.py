"""Full thresholds and disjoint DFO recalibration on the same level-adjusted windows."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from common import BINARY, FOLDS, SEEDS, SUITE, VARIANTS, read, require, write


def threshold(frame, score):
    """For each label exclude ties at rank three among 200 fitting windows."""
    limits = []
    for label in ("AB", "HW"):
        x = frame.loc[frame.raw_class.eq(label), score].to_numpy(dtype=np.float64)
        require(len(x) == 200 and np.isfinite(x).all(), "Expected 200 fitting scores per label")
        limits.append(np.nextafter(np.sort(x)[-3], np.inf))
    return max(limits)


def panel(records, weights, out, src):
    require(
        len(records) == len(out) == 3344 and records.id.nunique() == 3294, "Incorrect sample count"
    )
    require(
        set(weights.version) == {"2.5.0"} and set(weights.suite) == {SUITE},
        "Model release mismatch",
    )
    require(len(weights) == 6 and weights.method.eq(BINARY).all(), "Wrong model panel")
    fit = read(src / "fit_index.csv").query("method==@BINARY").set_index(["fold", "seed"])
    for w in weights.itertuples():
        original = fit.loc[(w.fold, w.seed), :]
        require(
            w.sha256 == original.best_sha256
            and w.identity == original.identity
            and w.checkpoint_epoch == original.checkpoint_epoch
            and w.run == f"{BINARY}_s{w.seed}"
            and w.path == f"{w.fold}/{w.run}/best.pt",
            "Fit identity mismatch",
        )
    m = records.merge(out, on=["fold", "id"], validate="1:1")
    require(
        len(m) == len(records) and np.isfinite(m.level_db_re_fs).all(), "Incomplete paired scores"
    )
    for key in ["recording", "block"]:
        require(
            m.groupby(["fold", key]).side.nunique().max() == 1, "Calibration/check/test overlap"
        )
    require(m.loc[m.raw_class.eq("KW"), "Ecotype"].eq("SRKW").all(), "Unexpected target population")
    for seed in SEEDS:
        for variant in VARIANTS:
            require(m[f"{BINARY}_s{seed}_{variant}"].between(0, 1).all(), "Invalid detector scores")
    blocks = read(src / "check_blocks.csv")
    cal = m.loc[m.side.ne(-1)]
    checked = cal.merge(blocks[blocks.repeat.eq(0)], on=["fold", "block"], validate="m:1")
    require(
        len(checked) == len(cal) and checked.side_x.eq(checked.side_y).all(),
        "Wrong original partition",
    )
    require(cal.group.eq("DFO").all(), "Only DFO sets the subset thresholds")
    return m


def rates(d, k, t, prefix, row):
    flags = d[k].to_numpy(np.float64) >= t
    for c in ("AB", "HW", "KW"):
        mask = d.raw_class.eq(c).to_numpy()
        n = int(mask.sum())
        hits = int(flags[mask].sum())
        row[f"{prefix}_{c}_n"] = n
        row[f"{prefix}_{c}_hit"] = hits
        row[f"{prefix}_{c}"] = hits / n if n else np.nan
    if prefix == "test":
        row["observed"] = (row["test_AB_hit"] + row["test_HW_hit"]) / (
            row["test_AB_n"] + row["test_HW_n"]
        )
        row["srkw_files"] = d.loc[flags & d.raw_class.eq("KW").to_numpy(), "recording"].nunique()
    return flags


def summarize_control(records, weights, out, src, folder):
    m = panel(records, weights, out, src)
    original = read(src / "transfer_scores.csv")
    full = read(src / "full_counts.csv")
    split = read(src / "split_comparisons.csv")
    stored = full[
        (full.method == BINARY) & (full.role == "holdout") & (full.alpha == 0.01)
    ].set_index(["fold", "seed"])
    details = []
    audit = []
    mismatch = []
    changes = []
    recordings = []
    for fold in FOLDS:
        target = m[(m.fold == fold) & m.side.eq(-1)]
        source = m[(m.fold == fold) & m.side.ne(-1)]
        require(
            len(source) == 881
            and source.raw_class.eq("KW").sum() == 81
            and target.raw_class.eq("KW").sum() == 81,
            "Unexpected cohort",
        )
        for seed in SEEDS:
            name = f"{BINARY}_s{seed}_"
            raw = name + "raw"
            ref = original[
                (original.fold == fold) & (original.method == BINARY) & (original.seed == seed)
            ]
            r = target.merge(
                ref[["id", "raw_class", "score"]], on=["id", "raw_class"], validate="1:1"
            )
            require(len(ref) == len(r) == target.raw_class.ne("KW").sum(), "Missing original score")
            baseline = stored.loc[(fold, seed), :]
            tau = float(baseline.threshold)
            require(len(r) == baseline.negative_windows, "Holdout count mismatch")
            columns = split.loc[
                (split.method == BINARY)
                & split.fold.eq(fold)
                & split.seed.eq(seed)
                & split.alpha.eq(0.01),
                "test_threshold",
            ]
            require(len(columns) == 10, "Missing split thresholds")
            delta = (r.score - r[raw]).abs()
            differences = (r.score.to_numpy()[:, None] >= columns.to_numpy()) != (
                r[raw].to_numpy()[:, None] >= columns.to_numpy()
            )
            audit.append(
                dict(
                    fold=fold,
                    seed=seed,
                    n=len(r),
                    max_abs_error=delta.max(),
                    mean_abs_error=delta.mean(),
                    full_flips=int(((r.score >= tau) != (r[raw] >= tau)).sum()),
                    split_flips=int(differences.sum()),
                )
            )
            for setting, limit in enumerate([tau, *columns]):
                for r0 in r.loc[(r.score >= limit) != (r[raw] >= limit)].itertuples():
                    mismatch.append(
                        dict(
                            fold=fold,
                            seed=seed,
                            id=r0.id,
                            raw_class=r0.raw_class,
                            setting="full" if setting == 0 else f"split_{setting}",
                            threshold=limit,
                            exported=r0.score,
                            rerun=getattr(r0, raw),
                        )
                    )
            for protocol, side in (("full", -1), ("subset", 0), ("subset", 1)):
                fit = source[source.side.eq(side)]
                check = source[source.side.ne(side)]
                for variant in VARIANTS:
                    col = name + variant
                    cut = tau if protocol == "full" else threshold(fit, col)
                    rec = dict(
                        fold=fold,
                        seed=seed,
                        protocol=protocol,
                        fit_side=side,
                        transform=variant,
                        threshold=cut,
                    )
                    flags = rates(target, col, cut, "test", rec)
                    rec["dfo_KW"] = (source.loc[source.raw_class.eq("KW"), col] >= cut).mean()
                    if protocol == "subset":
                        rates(fit, col, cut, "fit", rec)
                        rates(check, col, cut, "check", rec)
                        require(
                            max(rec["fit_AB_hit"], rec["fit_HW_hit"]) <= 2,
                            "Flag allowance exceeded",
                        )
                        rec["projected"] = sum(
                            rec[f"test_{c}_n"] * rec[f"check_{c}"] for c in ("AB", "HW")
                        ) / len(r)
                        rec["difference"] = rec["observed"] - rec["projected"]
                    if variant == "raw":
                        initial = flags
                    else:
                        if protocol == "full":
                            by_file = target.loc[:, ["recording", "raw_class"]].assign(
                                raw=initial,
                                normalized=flags,
                                lost=initial & ~flags,
                                gained=flags & ~initial,
                            )
                            groups = by_file.loc[by_file.raw_class.eq("KW")].groupby("recording")
                            for recording, bundle in groups:
                                recordings.append(
                                    dict(
                                        fold=fold,
                                        seed=seed,
                                        transform=variant,
                                        recording=recording,
                                        n=len(bundle),
                                        raw=bundle.raw.sum(),
                                        normalized=bundle.normalized.sum(),
                                        lost=bundle.lost.sum(),
                                        gained=bundle.gained.sum(),
                                    )
                                )
                        for c in ("AB", "HW", "KW"):
                            valid = target.raw_class.eq(c).to_numpy()
                            changes.append(
                                dict(
                                    fold=fold,
                                    seed=seed,
                                    protocol=protocol,
                                    fit_side=side,
                                    transform=variant,
                                    label=c,
                                    n=valid.sum(),
                                    gained=(valid & flags & ~initial).sum(),
                                    lost=(valid & ~flags & initial).sum(),
                                    retained=(valid & flags & initial).sum(),
                                )
                            )
                    details.append(rec)
    z = pd.DataFrame(details)
    require(
        len(z) == 54 and z.loc[z.protocol.eq("subset"), "difference"].notna().all(),
        "Unpaired level settings",
    )
    base = z[z["transform"] == "raw"].set_index(["fold", "protocol", "seed", "fit_side"])
    z = z.join(base[["difference", "observed", "test_KW"]].add_prefix("raw_"), on=base.index.names)
    for col in ["difference", "observed", "test_KW"]:
        z[col + "_change"] = z[col] - z["raw_" + col]
    write(
        pd.DataFrame(
            mismatch,
            columns=[
                "fold",
                "seed",
                "id",
                "raw_class",
                "setting",
                "threshold",
                "exported",
                "rerun",
            ],
        ),
        folder / "control_mismatches.csv",
    )
    write(pd.DataFrame(audit), folder / "control_fidelity.csv")
    write(pd.DataFrame(changes), folder / "control_switches.csv")
    by_file = pd.DataFrame(recordings)
    require(
        (by_file.raw - by_file.lost + by_file.gained == by_file.normalized).all(),
        "Inconsistent file totals",
    )
    write(by_file, folder / "control_srkw_files.csv")
    write(z, folder / "control_comparisons.csv")
    fields = [
        "dfo_KW",
        "test_AB",
        "test_HW",
        "observed",
        "projected",
        "difference",
        "test_KW",
        "difference_change",
        "observed_change",
        "test_KW_change",
    ]
    keys = ["fold", "protocol", "transform"]
    groups = z.groupby(keys, sort=False)
    summary = groups[fields].mean()
    summary["comparisons"] = groups.size()
    summary["min_files"] = groups.srkw_files.min()
    summary["max_files"] = groups.srkw_files.max()
    summary["min_excess"] = groups.difference.min()
    summary["max_excess"] = groups.difference.max()
    summary["lower_excess"] = groups.difference_change.apply(
        lambda a: (a < 0).sum() if a.notna().all() else np.nan
    )
    summary = summary.reset_index()
    write(summary, folder / "control_summary.csv")
    return summary


def gap_bound(folder):
    pop = read(folder / "population_counts.csv")
    rows = []
    for v in read(folder / "gap_support.csv").itertuples():
        a = pop[
            pop.fold.eq(v.fold)
            & pop.role.eq("calibrate")
            & pop.method.eq(BINARY)
            & pop.alpha.eq(0.01)
            & pop.ecotype.eq("SRKW")
        ]
        assert len(a) == 3 and a.target_windows.eq(v.cal_srkw).all()
        n = v.cal_srkw - v.near_cal_srkw
        for w in a.itertuples():
            low = max(0, w.detected_target_windows - v.near_cal_srkw)
            high = min(w.detected_target_windows, n)
            rows.append(
                dict(
                    fold=v.fold,
                    seed=w.seed,
                    hours=v.hours,
                    remain=n,
                    lowest=low / n,
                    highest=high / n,
                )
            )
    write(pd.DataFrame(rows), folder / "gap_bounds.csv")


KEYS = ["fold", "id"]
COLS = [f"{BINARY}_s{s}_{v}" for s in SEEDS for v in VARIANTS]


def key_hash(frame):
    return hashlib.sha256(frame[KEYS].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def check_repeat(src):
    primary = read(src / "control_scores.csv.gz")
    rows = read(src / "control_windows.csv.gz")
    fits = read(src / "control_models.csv")
    with np.load(src / "control_repeat.npz", allow_pickle=False) as f:
        require(f["key_hash"].item() == key_hash(primary), "Repeat key mismatch")
        other = primary.copy()
        other[COLS] = f["scores"].astype(float)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        summarize_control(rows, fits, other, src, tmp)
        for f in ("control_summary", "control_switches", "control_srkw_files"):
            pd.testing.assert_frame_equal(
                read(src / f"{f}.csv"), read(tmp / f"{f}.csv"), check_exact=True
            )
        a = read(src / "control_comparisons.csv")
        b = read(tmp / "control_comparisons.csv")
        pd.testing.assert_frame_equal(
            a.drop(columns="threshold"), b.drop(columns="threshold"), check_exact=True
        )
        windows = rows.merge(primary[KEYS], on=KEYS, validate="1:1")
        pd.testing.assert_frame_equal(windows[KEYS], primary[KEYS])
        for x, y in zip(a.itertuples(), b.itertuples(), strict=True):
            col = f"{BINARY}_s{x.seed}_{x.transform}"
            idx = windows.fold.eq(x.fold)
            np.testing.assert_array_equal(
                primary.loc[idx, col] >= x.threshold, other.loc[idx, col] >= y.threshold
            )
        audits = []
        for label, folder in [("streamed", src), ("ordered", tmp)]:
            d = read(folder / "control_fidelity.csv")
            d.insert(0, "pass_order", label)
            audits.append(d)
        write(pd.concat(audits, ignore_index=True), src / "control_repeat_audit.csv")
    print("Both passes agree on all paired decisions, rates and recording counts.")


def run(p):
    summarize_control(
        read(p / "control_windows.csv.gz"),
        read(p / "control_models.csv"),
        read(p / "control_scores.csv.gz"),
        p,
        p,
    )
    gap_bound(p)
    check_repeat(p)
