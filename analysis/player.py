"""Build and check the 24-clip audio player."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from common import BASE, at16, read, read_clip, spectrum
from panels import spectral
from PIL import Image
from scipy.io import wavfile

DOCS = BASE / "docs"
DATA = BASE / "data"


def index():
    windows = read(DATA / "acoustic_windows.csv")
    listed = read(DATA / "playback_set.csv")
    fields = ["audit_id", "number", "audio_sha256", "draw"]
    sample = listed[fields].merge(windows, on=["audit_id", "number"], validate="1:1")
    assert len(sample) == len(listed) == 24
    return sample


def metadata(row):
    label = {"AB": "Background", "HW": "Humpback whale", "KW": "Killer whale"}[row.raw_class]
    population = {
        "SRKW": "Southern Resident",
        "NRKW": "Northern Resident",
        "TKW": "Transient",
        "OKW": "Offshore",
    }
    name = population.get(row.ecotype)
    ecotype = row.ecotype if name else None
    origin = "Scripps" if row.provider == "SIO" else "DFO"
    site = {"Cpe_Elz": "Cape Elizabeth", "Quin_Can": "Quinault Canyon"}.get(
        row.dataset, row.dataset
    )
    scored = row.role == "all_SIO_annotated_negative"
    return dict(
        label=label,
        code=row.raw_class,
        population=name,
        ecotype=ecotype,
        origin=origin,
        site=site,
        recording=row.recording[:16],
        offset=round(row.start_s, 3),
        low=round(row.low_decile_db, 2),
        draw=row.draw,
        full=int(row.full_seeds) if scored else None,
        split=int(row.split_flags) if scored else None,
    )


def assets(file, row):
    x = at16(read_clip(file, row.native_sample_rate), row.native_sample_rate)
    _, _, power = spectrum(x)
    db = (10 * np.log10(np.maximum(power, 1e-14))).astype(np.float32)
    assert db.shape == (257, 497)
    reference = DATA.parent / "measured" / f"{row.number:03d}.npy"
    if reference.exists():
        np.testing.assert_allclose(db, np.load(reference), atol=0.002, rtol=0)
    image = Image.fromarray(
        np.rint(np.clip((db[:241][::-1] + 119) / 69, 0, 1) * 255).astype("uint8")
    )
    image.putpalette(spectral(np.arange(256), bytes=True)[:, :3].ravel().tolist())
    png = BytesIO()
    image.save(png, format="PNG", optimize=True)
    audio = BytesIO()
    wavfile.write(audio, 16000, np.round(x / max(np.max(np.abs(x)), 1e-8) * 16384).astype(np.int16))
    assert hashlib.sha256(audio.getvalue()).hexdigest() == row.audio_sha256, (
        f"Audio mismatch for {row.number}"
    )
    return audio.getvalue(), png.getvalue()


def encode(meta):
    return (
        "window.ORCA_DATA = "
        + json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + ";\n"
    )


def rebuild(clips, sample):
    generated = {}
    for row in sample.itertuples():
        key = f"W{row.number:03d}"
        wav, png = assets(clips / (row.audit_id + ".wav"), row)
        generated["audio/" + key + ".wav"] = wav
        generated["spectra/" + key + ".png"] = png
    for name, content in generated.items():
        path = DOCS / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    (DOCS / "records.js").write_text(
        encode({f"W{r.number:03d}": metadata(r) for r in sample.itertuples()}), encoding="utf-8"
    )


def review(sample):
    cases = {}
    for row in sample.itertuples():
        key = f"W{row.number:03d}"
        cases[key] = metadata(row)
        aud = "audio/" + key + ".wav"
        spec = "spectra/" + key + ".png"
        assert hashlib.sha256((DOCS / aud).read_bytes()).hexdigest() == row.audio_sha256
        fs, x = wavfile.read(DOCS / aud)
        assert fs == 16000 and x.shape == (80000,) and x.dtype == np.int16
        with Image.open(DOCS / spec) as im:
            assert im.mode == "P" and im.size == (497, 241)
            im.verify()
    assert (DOCS / "records.js").read_text(encoding="utf-8") == encode(cases)
    print(f"Checked {len(cases)} WAV files, spectra and metadata against the archived tables.")
    return cases


def standalone(cases, dest):
    def url(path, mime):
        return (
            "data:"
            + mime
            + ";base64,"
            + base64.b64encode((DOCS / path).read_bytes()).decode("ascii")
        )

    for key, row in cases.items():
        row["wav"] = url(f"audio/{key}.wav", "audio/wav")
        row["image"] = url(f"spectra/{key}.png", "image/png")
    html = (DOCS / "index.html").read_text(encoding="utf8")
    html = html.replace(
        '<link rel="stylesheet" href="player.css">',
        "<style>" + (DOCS / "player.css").read_text(encoding="utf8") + "</style>",
    )
    html = html.replace(
        '<script src="records.js"></script>', "<script>" + encode(cases) + "</script>"
    )
    html = html.replace(
        '<script src="player.js"></script>',
        "<script>" + (DOCS / "player.js").read_text(encoding="utf8") + "</script>",
    )
    assert html.count("data:audio/wav;base64,") == html.count("data:image/png;base64,") == len(cases)
    if dest.resolve().is_relative_to(DOCS.resolve()):
        raise ValueError("Export outside docs/ to preserve the source page.")
    dest.write_text(html, encoding="utf8")
    print("Wrote", dest)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable integrity checks.")
    p = ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--corpus", type=Path, help="DCLDE collection root")
    inputs.add_argument("--clips", type=Path, help="Native-rate WAV directory keyed by audit_id")
    p.add_argument("--standalone", type=Path, help="Optional self-contained HTML output")
    args = p.parse_args()
    sample = index()
    if args.clips:
        rebuild(args.clips, sample)
    if args.corpus:
        from rebuild_atlas import from_collection

        with TemporaryDirectory() as t:
            folder = Path(t) / "clips"
            from_collection(args.corpus, sample, folder)
            rebuild(folder, sample)
    cases = review(sample)
    if args.standalone:
        standalone(cases, args.standalone)
