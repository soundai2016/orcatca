"""Read saved protocol inputs from current or historical release archives.

Paper material generation uses data/ directly. These readers support the optional
raw-archive extraction commands without a dependency on a verification entry point.
"""

import gzip
import io
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd
from common import BASE, read, require

RELEASE = BASE / "huggingface"
DEFAULT_EXPORTS = RELEASE / "training-results.zip"
ALL_FOLDS = ("fold00", "fold01", "fold02")


def _names(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Invalid archive member: {name}")
    names = [relative.as_posix()]
    prefix = "01_report_001/runs/"
    if name.startswith(prefix):
        names.append("runs/" + name[len(prefix):])
    return list(dict.fromkeys(names + ["exports/" + item for item in names]))


@contextmanager
def member(exports, name):
    """Open a known member; support the legacy exports/ archive prefix."""
    exports = Path(exports)
    candidates = _names(name)
    if exports.is_dir():
        root = exports.resolve()
        for candidate in candidates:
            path = exports / candidate
            if path.is_file():
                require(not path.is_symlink() and path.resolve().is_relative_to(root),
                        f"Unsafe release member: {path}")
                with path.open("rb") as stream:
                    yield stream
                return
    else:
        with ZipFile(exports) as bundle:
            names = set(bundle.namelist())
            for candidate in candidates:
                if candidate in names:
                    with bundle.open(candidate) as stream:
                        yield stream
                    return
    raise FileNotFoundError(f"Missing release member {name!r} in {exports}")


@contextmanager
def manifest(exports, fold):
    """Expose a CSV stream from either analyzed CSV or frozen JSONL protocol."""
    require(fold in ALL_FOLDS, f"Unknown fold: {fold}")
    with ExitStack() as stack:
        try:
            source = stack.enter_context(member(exports, f"analysis_result/{fold}_window_manifest.csv.gz"))
        except FileNotFoundError:
            source = stack.enter_context(member(exports, f"state/protocol/{fold}.jsonl.gz"))
            with gzip.GzipFile(fileobj=source) as compressed:
                rows = [dict(json.loads(line), fold=fold) for line in compressed if line.strip()]
            require(bool(rows), f"Empty protocol: {fold}")
            with io.StringIO(pd.DataFrame(rows).to_csv(index=False, float_format="%.17g")) as csv:
                yield csv
        else:
            with gzip.GzipFile(fileobj=source) as csv:
                yield csv


def annotated_windows(exports, fold, annotations):
    with manifest(exports, fold) as stream:
        rows = read(stream).join(annotations, on="annotation_line")
    files = rows.audio.str.split("/").str[-1].str.lower()
    require(files.eq(rows.Soundfile.str.lower()).all(), "Annotation file mismatch")
    return rows
