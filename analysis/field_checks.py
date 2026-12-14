"""Recording and bout counts, time separation, and native-rate bandwidth diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from release_data import ALL_FOLDS, annotated_windows, member
from common import BASE, BINARY, SEEDS, read, require, write
from scipy.fft import rfft


def gap_rows(fold, m):
    g = m[m.split.ne("holdout")].copy()
    g["srkw_cal"] = (g.split.eq("calibrate") & g.raw_class.eq("KW") & g.Ecotype.eq("SRKW")).astype(
        int
    )
    v = g.groupby(["site", "recording", "split"], as_index=False).agg(
        start=("block_utc", "first"),
        duration=("recording_duration", "first"),
        srkw_cal=("srkw_cal", "sum"),
    )
    assert v.recording.is_unique and v.start.notna().all() and (v.duration > 0).all()
    v["end"] = v.start + v.duration
    d = []
    for site, s in v.groupby("site"):
        for role, r in s.groupby("split"):
            others = s[s.split != role]
            if not len(others):
                continue
            ends = np.sort(others.end.to_numpy())
            starts = np.sort(others.start.to_numpy())
            x = r.start.to_numpy()
            y = r.end.to_numpy()
            j = np.searchsorted(ends, x, "right")
            k = np.searchsorted(starts, y, "left")
            assert np.array_equal(j, k), site
            before = x - np.r_[-np.inf, ends][j]
            after = np.r_[starts, np.inf][k] - y
            g1 = np.minimum(before, after)
            assert (g1 > 1800).all(), (fold, site, g1.min())
            d.append(r.assign(nearest=g1))
    near = pd.concat(d)
    for h in [0.5, 1, 6, 12, 24]:
        close = near[near.nearest <= 3600 * h]
        yield {
            "fold": fold,
            "hours": h,
            "development_files": len(v),
            "comparable_files": len(near),
            "min_gap_min": near.nearest.min() / 60,
            "near_files": len(close),
            "near_train": close.split.eq("train").sum(),
            "near_select": close.split.eq("select").sum(),
            "near_calibrate": close.split.eq("calibrate").sum(),
            "cal_srkw": v.srkw_cal.sum(),
            "near_cal_srkw": close.srkw_cal.sum(),
        }


def srkw_blocks(m, deletions, whole):
    target = m[m.split.eq("holdout") & m.raw_class.eq("KW")]
    sr = target[target.Ecotype.eq("SRKW")].copy()
    assert len(sr) == 81 and sr.recording.nunique() == 5
    d = deletions[
        deletions.method.eq(BINARY) & deletions.fold.eq("fold00") & deletions.alpha.eq(0.01)
    ]
    f = whole[
        whole.method.eq(BINARY)
        & whole.fold.eq("fold00")
        & whole.alpha.eq(0.01)
        & whole.role.eq("holdout")
    ].set_index("seed")
    for audio, g in sr.groupby("audio"):
        block = g.block.unique().item()
        assert len(target[target.block.eq(block)]) == len(g) and g.recording.nunique() == 1
        omit = d[d.removed_linked_unit.eq("b:" + block)].set_index("seed")
        assert len(omit) == 3
        info = {"audio": audio, "block": block, "recording": g.recording.iloc[0], "windows": len(g)}
        for seed in SEEDS:
            assert f.at[seed, "target_windows"] - omit.at[seed, "target_windows"] == len(g)
            hit = int(
                f.at[seed, "detected_target_windows"] - omit.at[seed, "detected_target_windows"]
            )
            assert 0 <= hit <= len(g)
            info["det_" + str(seed)] = hit
            info["remaining_" + str(seed)] = int(omit.at[seed, "detected_target_windows"])
        yield info


def bout_ids(windows, minutes):
    ordered = windows.sort_values(["recording", "annotation_start_s"])
    previous = ordered.groupby("recording").annotation_end_s.transform(
        lambda ends: ends.cummax().shift()
    )
    start = previous.isna() | ((ordered.annotation_start_s - previous) > 60 * minutes)
    return start.cumsum().reindex(windows.index)


def coverage(windows, inputs):
    scores = read(inputs / "control_scores.csv.gz")
    scores = scores[scores.fold == "fold00"].set_index("id", verify_integrity=True)
    files = read(inputs / "srkw_files.csv").set_index("recording")
    expected = read(inputs / "srkw_rule_pairs.csv")
    full = read(inputs / "full_counts.csv")
    fits = full[(full.method == BINARY) & (full.fold == "fold00") & (full.role == "holdout")]
    counts = windows.groupby("recording").size()
    sizes = counts.rename(index=files.block).sort_index()
    scores = scores.loc[windows.id]
    bouts = {gap: bout_ids(windows, gap) for gap in (10, 30, 60, 120)}
    for fit in fits.itertuples():
        column = f"{BINARY}_s{fit.seed}_raw"
        found = scores[column].to_numpy() >= fit.threshold
        hits = pd.Series(found, index=windows.index)
        file_hits = hits.groupby(windows.recording).sum().rename(index=files.block).sort_index()
        ref = expected[expected.seed == fit.seed].set_index("block").sort_index()
        rule = f"hits_{round(100 * fit.alpha)}"
        require(
            sizes.equals(ref.targets) and file_hits.equals(ref[rule]), "SRKW file count changed"
        )
        for minutes, ids in bouts.items():
            detected = hits.groupby(ids).any()
            yield {
                "seed": fit.seed,
                "alpha": fit.alpha,
                "minutes": minutes,
                "files": len(sizes),
                "positive_files": file_hits.gt(0).sum(),
                "macro_recall": (file_hits / sizes).mean(),
                "pooled_recall": hits.mean(),
                "largest_removed": file_hits.drop(sizes.idxmax()).sum()
                / (sizes.sum() - sizes.max()),
                "bouts": len(detected),
                "detected_bouts": detected.sum(),
            }


def recording_summary(d):
    for (fold, c), g in d.groupby(["fold", "raw_class"]):
        for field, k in [("full_seeds", 3), ("split_flags", 30)]:
            per = g.groupby("recording")[field].agg(["sum", "size"])
            yield {
                "fold": fold,
                "label": c,
                "rule": field,
                "files": len(per),
                "any_flag_files": (per["sum"] > 0).sum(),
                "mean_file_rate": (per["sum"] / per["size"] / k).mean(),
                "window_rate": g[field].mean() / k,
            }


def native_contrast(x, w, intervals):
    fs = 200000
    assert len(x) == fs * 5 and np.isfinite(x).all()
    win = np.hanning(6401)[:-1]
    z = np.lib.stride_tricks.sliding_window_view(x, 6400)[::2000]
    p = np.abs(rfft(z * win, axis=1, workers=1) / win.sum()) ** 2
    start = w.start_frame / fs + np.arange(len(z)) * 0.01
    end = start + 0.032
    inside = (start >= w.FileBeginSec) & (end <= w.FileEndSec)
    flank = (end <= w.FileBeginSec) | (start >= w.FileEndSec)
    for a, b in intervals:
        flank &= ~((end > a) & (start < b))
    assert not (inside & flank).any()

    def energy(a):
        return p[:, a].sum(axis=1) * 2 / 1.5

    low = energy(slice(7, 241))
    high = energy(slice(241, 641))
    h = {
        "id": w.id,
        "recording": w.recording,
        "annotation_line": w.annotation_line,
        "annotation_start_s": w.FileBeginSec,
        "annotation_end_s": w.FileEndSec,
        "signal_frames": inside.sum(),
        "flank_frames": flank.sum(),
        "hi_fraction": high[inside].sum() / (high[inside] + low[inside]).sum(),
    }
    for label, band in [("pass", low), ("upper", high), ("extended", low + high)]:
        h[label + "_diff_db"] = (
            10 * np.log10(band[inside].mean() / band[flank].mean()) if flank.sum() >= 25 else np.nan
        )
    return h


def band_table(sr, ann, loader):
    for audio, g in sr.groupby("audio"):
        t = ann[ann.Soundfile.eq(Path(audio).name) & (ann.KW.eq(1) | ann.ClassSpecies.eq("KW"))]
        intervals = t[["FileBeginSec", "FileEndSec"]].to_numpy()
        assert len(t) >= len(g)
        for w in g.itertuples():
            yield native_contrast(loader(w), w, intervals)


def extract(exports, corpus, out, cache=None):
    out.mkdir(exist_ok=True, parents=True)
    inputs = BASE / "data"
    cols = ["Soundfile", "Ecotype", "FileBeginSec", "FileEndSec"]
    ann = read(corpus / "Annotations.csv", usecols=cols + ["KW", "ClassSpecies"], low_memory=False)
    ann.index += 2
    gaps = []
    for f in ALL_FOLDS:
        m = annotated_windows(exports, f, ann[cols])
        gaps += list(gap_rows(f, m))
        if f == "fold00":
            m0 = m
    write(pd.DataFrame(gaps), out / "gap_support.csv")
    with member(exports, "01_report_001/runs/evidence/recording_sensitivity.csv") as stream:
        d = read(stream)
    detail = pd.DataFrame(srkw_blocks(m0, d, read(inputs / "full_counts.csv")))
    write(detail, out / "srkw_files.csv")
    s = m0[m0.Ecotype.eq("SRKW") & m0.split.eq("holdout") & m0.raw_class.eq("KW")]

    def wave(w):
        if cache:
            return np.load(cache / (w.id + ".npy"))
        import soundfile as sf

        path = (corpus / w.audio).resolve()
        assert path.is_relative_to(corpus.resolve())
        with sf.SoundFile(path) as fp:
            assert fp.samplerate == 200000 and fp.channels == 1
            fp.seek(w.start_frame)
            return fp.read(1000000, dtype="float32")

    write(pd.DataFrame(band_table(s, ann, wave)), out / "native_bands.csv")
    summarize_field(out, inputs)


def summarize_field(src, inputs):
    d = read(src / "srkw_files.csv")
    full = read(inputs / "full_counts.csv")
    full = full[
        (full.method == BINARY)
        & (full.fold == "fold00")
        & (full.role == "holdout")
        & (full.alpha == 0.01)
    ].set_index("seed")
    for k in SEEDS:
        assert (
            d["det_" + str(k)] + d["remaining_" + str(k)] == full.at[k, "detected_target_windows"]
        ).all()
    write(
        pd.DataFrame(recording_summary(read(inputs / "two_transfers_binary.csv"))),
        src / "recording_rates.csv",
    )
    b = read(src / "native_bands.csv")
    assert len(b) == 81 and b.id.is_unique and b.hi_fraction.between(0, 1).all()
    assert b.groupby("recording").size().to_dict() == d.set_index("recording").windows.to_dict()
    require(b.annotation_end_s.ge(b.annotation_start_s).all(), "Invalid annotation interval")
    write(pd.DataFrame(coverage(b, inputs)), src / "bout_counts.csv")
    g = read(src / "gap_support.csv")
    assert len(g) == 15 and g.min_gap_min.gt(30).all() and g[g.hours.eq(0.5)].near_files.sum() == 0
    z = b.dropna(subset=["pass_diff_db"]).copy()
    z["extension_db"] = z.extended_diff_db - z.pass_diff_db
    rows = []
    for name, v in [("all", z), *z.groupby("recording")]:
        rows.append(
            {
                "recording": name,
                "eligible": len(v),
                "pass_db": v.pass_diff_db.median(),
                "upper_db": v.upper_diff_db.median(),
                "extended_db": v.extended_diff_db.median(),
                "change_db": v.extension_db.median(),
                "up_1db": v.extension_db.gt(1).sum(),
                "down_1db": v.extension_db.lt(-1).sum(),
                "upper_fraction": v.hi_fraction.median(),
            }
        )
    write(pd.DataFrame(rows), src / "band_summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exports", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path, help="directory for field summaries")
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    extract(a.exports, a.corpus, a.out, a.cache)
