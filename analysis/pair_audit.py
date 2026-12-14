"""Match the anonymous listening packet to the native windows. No species inference."""

import argparse
import hashlib
import io
import zipfile
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from common import read
from scipy.io import wavfile
from scipy.signal import resample_poly


def ordered(ids):
    return sorted(ids, key=lambda k: hashlib.sha256(("20261213|" + k).encode("ascii")).hexdigest())


def transformed(x):
    # Direct, unpadded 512-point FFT. Work down to 50 dB below the largest in-band bin.
    w = np.hanning(513)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160]
    z = np.abs(np.fft.rfft(frames * w, axis=1) / w.sum())[:, :241]
    assert z.shape == (497, 241)
    p = 20 * np.log10(np.maximum(z, 1e-16))
    return np.maximum(p - p.max(), -50)


def audit(clips, packet, regenerated, rows, windows, output):
    cases = read(windows)
    a = pd.read_csv(rows, encoding="utf-8-sig")
    assert len(a) == 201 and set(a.audit_id) == set(cases.audit_id)
    assert a.audit_id.is_unique and a["clip"].is_unique and a.spectrogram.is_unique
    checked = cases.merge(a, on="audit_id", validate="1:1")
    rank = {aid: j + 1 for j, aid in enumerate(ordered(a.audit_id)[:12])}

    def sha(x):
        return hashlib.sha256(x).hexdigest()

    results = []

    def feature(x):
        # Use localized blocks for a nearest-neighbor search, independent of filenames.
        z = x[:496, :240].reshape(62, 8, 60, 4).max((1, 3)).ravel()
        z -= z.mean()
        return z / np.linalg.norm(z)

    v1 = []
    v2 = []
    with zipfile.ZipFile(packet) as z, zipfile.ZipFile(regenerated) as reg:
        for r in checked.itertuples():
            k = r.audit_id
            assert r.clip == "clips/" + k + ".wav" and r.spectrogram == "spectrograms/" + k + ".jpg"
            yb = z.read(r.clip)
            ib = z.read(r.spectrogram)
            assert yb == reg.read(r.clip) and ib == reg.read(r.spectrogram)
            rate, y = wavfile.read(io.BytesIO(yb))
            assert rate == 16000 and y.shape == (80000,) and y.dtype == np.int16
            fs, x = wavfile.read(clips / (k + ".wav"))
            assert fs == r.native_sample_rate and len(x) == 5 * fs
            d = gcd(fs, rate)
            if fs != rate:
                x = resample_poly(x, rate // d, fs // d, window=("kaiser", 5.0))
            assert np.array_equal(y, np.rint(x / np.max(np.abs(x)) * 16384).astype(np.int16))
            p = transformed(x.astype(float))
            q = transformed(y.astype(float))
            v1.append(feature(p))
            v2.append(feature(q))
            results.append(
                dict(
                    number=r.number,
                    audit_id=k,
                    draw=rank.get(k, 0),
                    audio_sha256=sha(yb),
                    plot_sha256=sha(ib),
                    paired_audio_matches=True,
                    paired_plot_matches=True,
                    relative_rms_error_db=np.sqrt(np.mean((p - q) ** 2)),
                )
            )
    corr = np.array(v2) @ np.array(v1).T
    assert np.array_equal(np.argmax(corr, axis=1), np.arange(201))
    for i, row in enumerate(results):
        row["similarity"] = corr[i, i]
        row["next_best"] = np.sort(corr[i])[-2]
    result = pd.DataFrame(results)
    print(
        "Pairs, 12 draws, min correlation, max RMS error (dB)",
        len(result),
        result.query("draw>0").sort_values("draw").number.tolist(),
        result.similarity.min(),
        result.relative_rms_error_db.max(),
    )
    print(
        result.query("draw>0")
        .sort_values("draw")[["draw", "number", "relative_rms_error_db", "similarity", "next_best"]]
        .round(7)
        .to_string(index=False)
    )
    result.to_csv(output, index=False, float_format="%.12g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["clips", "packet", "regenerated", "rows", "windows", "output"]:
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
