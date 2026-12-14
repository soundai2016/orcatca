"""Shared fit identifiers, score precision and audio transforms."""

import json
import warnings
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

BASE = Path(__file__).resolve().parents[1]
BINARY = "natural_mixstyle"
SUITE = "orcatca_20261209T043226Z_1d03f29c"
VARIANTS = ("raw", "rms60", "rms50")
FOLDS = ("fold00", "fold02")
SEEDS = (17, 29, 43)


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def write(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g")


def write_table(path, rows):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported table value: {type(value).__name__}")

    text = json.dumps(list(rows), ensure_ascii=False, allow_nan=False, indent=2, default=scalar)
    path.write_text(text + "\n", encoding="utf-8")


def binary_rows(frame, alpha=0.01):
    return frame[frame.method.eq(BINARY) & frame.alpha.eq(alpha)].copy()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_clip(path, rate):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Chunk .non-data.", wavfile.WavFileWarning)
        fs, samples = wavfile.read(path)
    require(fs == rate and np.issubdtype(samples.dtype, np.floating), f"Invalid native clip {path}")
    return samples


def at16(x, fs):
    require(
        x.ndim == 1 and fs >= 16000 and len(x) == fs * 5 and np.isfinite(x).all(),
        "Expected a complete five-second mono window",
    )
    g = gcd(16000, fs)
    return resample_poly(x, 16000 // g, fs // g).astype("float32") if fs != 16000 else x


def spectrum(x):
    f, t, z = stft(
        x.astype(float),
        16000,
        window="hann",
        nperseg=512,
        noverlap=352,
        nfft=512,
        boundary=None,
        padded=False,
    )
    return f, t, abs(z) ** 2
