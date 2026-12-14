"""Rebuild the spectrogram index and verify all 201 measurements."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from atlas import atlas, make_index
from common import BASE, at16, read, read_clip, spectrum, write
from panels import figure3, figure4
from scipy import signal
from scipy.io import wavfile


def from_collection(root, windows, clips):
    import soundfile as sf

    clips.mkdir()
    for row in windows.itertuples():
        path = (root / row.audio).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(row.audio)
        with sf.SoundFile(path) as f:
            assert f.channels == 1 and f.samplerate == row.native_sample_rate
            f.seek(int(row.start_frame))
            x = f.read(5 * f.samplerate, dtype="float32")
            assert len(x) == 5 * f.samplerate
            wavfile.write(clips / (row.audit_id + ".wav"), f.samplerate, x)


def similarities(a, t, k, lo, hi):
    ref = a[k - 1][:, (t >= lo) & (t < hi)]

    def match(d):
        s = signal.correlate(d, ref, mode="valid", method="fft").flatten()
        norm = np.convolve((d * d).sum(0), np.ones(ref.shape[1]), "valid")
        c = s / np.sqrt((ref**2).sum() * np.maximum(norm, 1e-14))
        return np.max(c), t[c.argmax()]

    return np.array([match(d) for d in a])


def patterns(df, a, t):
    for name, n, x, y in [
        ("sweep", 1, 1.4, 2.4),
        ("burst", 1, 4.23, 4.95),
        ("train", 16, 0.55, 2.55),
    ]:
        m = similarities(a, t, n, x, y)
        df[name + "_similarity"] = m[:, 0]
        df[name + "_time_s"] = m[:, 1]
    return df


def measure_windows(clips, dest, cache):
    windows = read(dest / "acoustic_windows.csv")
    cache.mkdir()
    examples = []
    for row in windows.itertuples():
        fs = row.native_sample_rate
        samples = read_clip(clips / (row.audit_id + ".wav"), fs)
        rms = 10 * np.log10(np.mean(samples.astype(float) ** 2))
        assert abs(rms - row.rms_dbfs) < 1e-6
        hz, t, power = spectrum(at16(samples, fs))
        # The one-sided Hann spectrum has an equivalent bandwidth of 1.5 bins.
        energy = power[(hz >= 200) & (hz <= 7500)].sum(axis=0) * 2 / 1.5
        lo, mid, hi = np.quantile(10 * np.log10(np.maximum(energy, 1e-20)), [0.1, 0.5, 0.9])
        np.testing.assert_allclose(
            [lo, mid, hi, hi - lo, 10 * np.log10(energy.mean())],
            [
                row.low_decile_db,
                row.median_db,
                row.high_decile_db,
                row.spread_db,
                row.inband_rms_db,
            ],
            atol=2e-5,
            rtol=1e-6,
        )
        db = 10 * np.log10(np.maximum(power, 1e-14))
        np.save(cache / f"{row.number:03d}.npy", db.astype("float32"))
        band = db[(hz >= 800) & (hz <= 3500)]
        examples.append(np.clip(band - np.median(band, axis=1, keepdims=True) - 6, 0, 24))
    f = patterns(windows, np.array(examples), t)
    write(f, dest / "acoustic_windows.csv")
    s = f.iloc[:52]
    out = []
    for cut in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        for match in [True, False]:
            z = s[(s.sweep_similarity >= cut) == match]
            out.append(
                dict(
                    similarity=cut,
                    matched=match,
                    windows=len(z),
                    recordings=z.recording.nunique(),
                    blocks=z.block.nunique(),
                    full_ever=(z.full_seeds > 0).sum(),
                    full_flags=z.full_seeds.sum(),
                    split_flags=z.split_flags.sum(),
                    split_rate=z.split_flags.mean() / 30,
                    full_rate=z.full_seeds.mean() / 3,
                )
            )
    write(pd.DataFrame(out), dest / "pattern_sensitivity.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--clips", type=Path, help="native-rate float WAV files named by audit_id")
    choice.add_argument(
        "--corpus", type=Path, help="NCEI collection root containing paths in acoustic_windows.csv"
    )
    parser.add_argument("output", type=Path, help="new directory for generated files")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Please run without -O.")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    csv = "acoustic_windows.csv"
    shutil.copy(BASE / "data" / csv, out / csv)
    windows = read(out / csv)
    clips = args.clips
    if args.corpus:
        clips = out / "native"
        from_collection(args.corpus, windows, clips)
    cache = out / "spectra"
    measure_windows(clips, out, cache)
    rebuilt = read(out / csv)
    for key in ("sweep_similarity", "burst_similarity", "train_similarity"):
        np.testing.assert_allclose(rebuilt[key], windows[key], atol=2e-5)
    pd.testing.assert_frame_equal(
        read(out / "pattern_sensitivity.csv"), read(BASE / "data/pattern_sensitivity.csv")
    )
    for file in (BASE / "measured").glob("*.npy"):
        np.testing.assert_allclose(np.load(cache / file.name), np.load(file), atol=0.005)
    figure3(cache, out)
    figure4(BASE / "data", cache, out)
    shutil.copy(BASE / "data" / "inspection_notes.csv", out)
    make_index(out, cache, out / "window_index.html")
    atlas(out, cache, out / "Window_atlas.pdf")
    print(
        "Verified 201 clips and rebuilt Fig3.pdf, Fig4.pdf, window_index.html and Window_atlas.pdf."
    )


if __name__ == "__main__":
    main()
