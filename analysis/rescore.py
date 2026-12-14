"""Recompute the level experiment with the frozen OrcaTCA 2.5.0 binary detectors."""

import argparse
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    BASE,
    BINARY,
    FOLDS,
    SEEDS,
    SUITE,
    VARIANTS,
    at16,
    read,
    require,
    write,
)
from comparisons import summarize_control
from scipy.fft import rfft

MODEL_HASH = "8fcd6d2c29832007d67f01478af39506c669d51df5f00c413a9592db767404ab"
CONTRACT = dict(
    objective="binary",
    binary_order=["nonKW", "KW"],
    subtype_order=["AB", "HW", "KW"],
    score_head="binary_KW",
)


def read_window(corpus, w):
    import soundfile as sf

    file = (corpus / w.audio).resolve()
    require(file.is_relative_to(corpus.resolve()), "Invalid archive path")
    with sf.SoundFile(file) as f:
        require(f.channels == 1 and w.start_frame >= 0, "Invalid window metadata")
        f.seek(int(w.start_frame))
        return at16(f.read(5 * f.samplerate, dtype="float32"), f.samplerate)


def from_cache(signals, w):
    p = signals / w.fold / (w.id + ".npy")
    x = np.load(p, allow_pickle=False)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768
    require(x.dtype == np.float32 and len(x) % 5 == 0, f"Bad signal array {w.id}")
    return at16(x, len(x) // 5)


def measure(x):
    hann = np.hanning(513)[:-1].astype("float32")
    fft = rfft(np.lib.stride_tricks.sliding_window_view(x, 512)[::160] * hann, axis=1, workers=1)[
        :, 7:241
    ]
    power = (fft.real**2 + fft.imag**2) / float(hann.sum() ** 2)
    level = 10 * np.log10((2 / 1.5) * power.astype(float).sum(axis=1).mean())
    require(power.shape == (497, 234) and np.isfinite(level), "Invalid in-band power")
    return power, level


def features(power, level):
    stack = []
    for shift in (0, -60 - level, -50 - level):
        scaled = power * np.float32(10 ** (shift / 10))
        db = 10 * np.log10(np.maximum(scaled, 1e-12))
        stack.append(np.clip(db.T, -120, 40))
    # Match the float16 feature cache used during fitting.
    x = np.stack(stack).astype(np.float16).astype(np.float32)
    return np.ascontiguousarray(((x + 60) / 40)[:, None])


def architecture():
    path = BASE / "src/orcatca/model.py"
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_HASH, "Detector definition changed"
    )
    spec = importlib.util.spec_from_file_location("orcatca_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.AcousticNet


def checkpoints(root, models):
    paths = set(models.path)
    if root.is_file():
        found = {}
        with tarfile.open(root, "r|gz") as tar:
            for member in tar:
                rel = "/".join(Path(member.name).parts[-3:])
                if rel not in paths:
                    continue
                require(
                    member.isfile() and 0 < member.size < 16000000 and rel not in found,
                    f"Invalid checkpoint entry {rel}",
                )
                found[rel] = tar.extractfile(member).read()
        require(set(found) == paths, "Missing binary checkpoints in archive")
        return found
    for parent in (root, root / SUITE, root / "runs" / SUITE, root / "orcatca-gpu25/runs" / SUITE):
        if all((parent / rel).is_file() for rel in paths):
            return {rel: (parent / rel).read_bytes() for rel in paths}
    raise FileNotFoundError(f"No complete {SUITE} checkpoint set under {root}")


def load_models(root, models, device):
    import torch

    require(
        len(models) == 6
        and models.version.eq("2.5.0").all()
        and models.suite.eq(SUITE).all()
        and models.method.eq(BINARY).all(),
        "Expected six v2.5.0 binary fits",
    )
    require(
        set(zip(models.fold, models.seed)) == {(f, s) for f in FOLDS for s in SEEDS},
        "Incomplete seed panel",
    )
    blobs = checkpoints(root, models)
    net = architecture()
    output = {}
    for row in models.itertuples():
        blob = blobs[row.path]
        require(
            hashlib.sha256(blob).hexdigest() == row.sha256,
            f"Checkpoint SHA-256 mismatch {row.path}",
        )
        t = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        require(
            t["format"] == "orcatca/2"
            and t["identity"] == row.identity
            and t["method"] == row.method
            and t["epoch"] == row.checkpoint_epoch
            and t["selection_metric"] == "macro_auc"
            and t["manifest_sha256"] == row.manifest
            and t["output_contract"] == CONTRACT,
            f"Wrong fit {row.path}",
        )
        model = net(t["width"], t["dropout"])
        model.load_state_dict(t["model"], strict=True)
        output.setdefault(row.fold, {})[row.run] = (
            model.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)
        )
    return output


def predict(nets, rows, loader, batch_size=6):
    import torch

    require(rows.fold.nunique() == 1, "Each batch series must use the matching fold")
    device = next(next(iter(nets.values())).parameters()).device
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start : start + batch_size]
            samples = [measure(loader(w)) for w in batch.itertuples()]
            arr = np.concatenate([features(p, lev) for p, lev in samples])
            x = torch.from_numpy(arr).to(device=device, memory_format=torch.channels_last)
            result = dict(
                fold=batch.fold.values, id=batch.id.values, level_db_re_fs=[v for _, v in samples]
            )
            for key, model in nets.items():
                prob = torch.softmax(model(x)[:, :2], dim=1)[:, 1].cpu().numpy().reshape(-1, 3)
                for j, name in enumerate(VARIANTS):
                    result[key + "_" + name] = prob[:, j].astype(float)
            pieces.append(pd.DataFrame(result))
            if (start // batch_size + 1) % 40 == 0 or start + batch_size >= len(rows):
                print(
                    batch.fold.iloc[0],
                    min(start + batch_size, len(rows)),
                    "/",
                    len(rows),
                    flush=True,
                )
    return pd.concat(pieces, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=BASE / "huggingface/best_models.tar.gz",
        help="checkpoint archive or run directory (default: huggingface/best_models.tar.gz)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--corpus", type=Path, help="DCLDE audio root")
    group.add_argument("--signals", type=Path, help="fold00/ and fold02/ arrays keyed by window ID")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("output", type=Path, nargs="?", default=Path("results/normalized"))
    args = parser.parse_args()
    if not __debug__ or args.batch_size < 1 or args.threads < 1:
        parser.error("Use positive batch size and thread count, with assertions enabled")
    src = BASE / "data"
    if args.output.exists():
        parser.error("Use a new output directory")
    if not args.weights.exists():
        parser.error(
            f"Missing {args.weights}. Use --weights to specify the archive or run directory."
        )
    if args.corpus and not args.corpus.is_dir():
        parser.error("Supply the DCLDE directory containing the original recordings.")
    if args.signals and not all((args.signals / fold).is_dir() for fold in FOLDS):
        parser.error("The signal cache must contain fold00/ and fold02/.")
    import torch

    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    windows = read(src / "control_windows.csv.gz")
    weights = read(src / "control_models.csv")
    nets = load_models(args.weights, weights, args.device)
    args.output.mkdir(parents=True)

    def load(w):
        return from_cache(args.signals, w) if args.signals else read_window(args.corpus, w)

    frames = []
    for fold, rows in windows.groupby("fold"):
        frames.append(predict(nets[fold], rows, load, args.batch_size))
    scores = pd.concat(frames, ignore_index=True)
    write(scores, args.output / "control_scores.csv.gz")
    summary = summarize_control(windows, weights, scores, src, args.output)
    from plot_levels import draw

    draw(args.output)
    audit = read(args.output / "control_fidelity.csv")
    print(audit.to_string(index=False))
    if audit.full_flips.sum() or audit.split_flips.sum():
        print("See control_mismatches.csv for changed decisions against the original export.")
    meta = dict(
        suite=SUITE,
        version="2.5.0",
        device=args.device,
        torch=str(torch.__version__),
        windows=len(scores),
        checkpoint_hashes=dict(zip(weights.path, weights.sha256)),
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        summary[["fold", "protocol", "transform", "observed", "test_KW"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
