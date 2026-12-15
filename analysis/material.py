#!/usr/bin/env python3
"""Regenerate the paper's four figures and numerical JSON tables, without HTML."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from common import BASE, read
from material_checks import (
    PAPER_INPUT_SHA256,
    PAPER_REPOSITORY,
    PAPER_REVISION,
    check_inputs,
    compare_derived,
    replay,
    sha256,
    summarize,
)


SCHEMA = "orcatca.material/v1"
PROTECTED = (
    "analysis", "configs", "src", "scripts", "data", "measured",
    "runs", "state", "huggingface", "tests", "docs", "assets",
)
LEGACY_OUTPUTS = (
    "results.html", "OrcaTCA_Explorer.html", "data/window_index.html",
    "threshold_transfer_summary.svg", "full_calibration_summary.csv",
    "split_calibration_summary.csv", "site_day_summary.csv",
    "Fig1.pdf", "Fig2.pdf", "Fig3.pdf", "Fig4.pdf", "Level_comparison.pdf",
    "fig1.pdf", "fig2.pdf", "fig3.pdf", "fig4.pdf",
)
FIGURE_SOURCES = {
    "Figure1.pdf": {
        "function": "panels.figure1",
        "description": "Within-label excess flag rates and mixture decomposition",
        "sources": ["data/split_comparisons.csv"],
    },
    "Figure2.pdf": {
        "function": "panels.figure2",
        "description": "Site rates, population recall, quieter-frame power and detection units",
        "sources": [
            "data/site_contributions.csv", "data/full_counts.csv",
            "data/population_counts.csv", "data/acoustic_windows.csv",
            "data/day_summary.csv", "data/srkw_rule_pairs.csv",
        ],
    },
    "Figure3.pdf": {
        "function": "panels.figure3",
        "description": "Measured example spectrograms and frame-power curves",
        "sources": [f"measured/{n:03d}.npy" for n in (16, 17, 132, 133, 159, 173, 184, 191, 194)],
    },
    "Figure4.pdf": {
        "function": "panels.figure4",
        "description": "Repeated sweeps, mean spectra and within-recording level differences",
        "sources": [
            "data/acoustic_windows.csv", "data/within_recording_pairs.csv",
            "measured/001.npy", "measured/002.npy", "measured/155.npy",
        ],
    },
}


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def destination(path):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError("The output directory must not be a symlink")
    target = path.resolve()
    root = BASE.resolve()
    if target == root or root.is_relative_to(target):
        raise ValueError("Choose a material directory, not the project or one of its parents")
    for name in PROTECTED:
        protected = (root / name).resolve()
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError(f"The material directory must not overlap {name}/")
    if target.exists() and not target.is_dir():
        raise ValueError(f"Output exists and is not a directory: {target}")
    return target


@contextmanager
def output_lock(output):
    """Serialize publishers; a failed generation leaves the old material intact."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.material.lock"
    if lock.is_symlink():
        raise ValueError("The material lock must not be a symlink")
    with lock.open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another material command is publishing to {output}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def copy_paper_inputs(folder):
    hashes = check_inputs(BASE)
    for relative in PAPER_INPUT_SHA256:
        if relative.startswith("analysis/"):
            continue
        dest = folder / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / relative, dest)
    # The checked copy is used throughout, including for the measured spectra.
    check_inputs(folder, include_code=False)
    return hashes


def export_data_json(data, stage):
    """Keep raw precision and explicit missing values for every distributed CSV."""
    index = {}
    for source in sorted(data.iterdir()):
        if not source.name.endswith((".csv", ".csv.gz")):
            continue
        stem = source.name.removesuffix(".gz").removesuffix(".csv")
        relative = f"data_json/{stem}.json"
        frame = read(source)
        # JSON has no NaN token. Null denotes a missing cell, never a zero rate.
        rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
        payload = {
            "source": f"data/{source.name}",
            "columns": list(frame.columns),
            "rows": rows,
        }
        write_json(stage / relative, payload)
        index[relative] = {"source": payload["source"], "rows": len(rows)}
    return index


def build(stage, working):
    # Imports stay here so --help does not load plotting or optional archive IO.
    from paper_fonts import configure as configure_paper_fonts

    fonts = configure_paper_fonts()
    from comparisons import run as control
    from contrasts import summarize as check_contrasts
    from field_checks import summarize_field
    from panels import FIGURE_STYLE, figure1, figure2, figure3, figure4
    from paper_tables import generate_paper_tables
    from report import run as summarize_tables
    from site_days import run as site_days

    hashes = copy_paper_inputs(working)
    data = working / "data"
    measured = working / "measured"
    tables = stage / "table_rows"
    summarize_tables(data, tables)
    check_contrasts(data)
    site_days(data, tables)
    summarize_field(data, data)
    control(data)
    comparison = compare_derived(BASE / "data", data)
    replay(data)
    summarize(data)
    paper_check = generate_paper_tables(data, tables)
    expected_tables = [f"table{n}.json" for n in range(1, 4)] + [
        f"table_s{n}.json" for n in range(1, 12)
    ]
    missing = [name for name in expected_tables if not (tables / name).is_file()]
    if missing:
        raise ValueError(f"Paper table exports are missing: {', '.join(missing)}")

    # Render the frozen numerical inputs with the declared presentation style.
    figure1(data, stage)
    figure2(data, stage)
    figure3(measured, stage)
    figure4(data, measured, stage)
    for number in range(1, 5):
        original = stage / f"Fig{number}.pdf"
        if not original.is_file() or original.stat().st_size < 1000:
            raise ValueError(f"Figure {number} was not generated")
        with original.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"Figure {number} is not a PDF")
        original.rename(stage / f"Figure{number}.pdf")

    table_index = export_data_json(data, stage)
    for path in sorted(tables.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("rows", [])
        table_index[path.relative_to(stage).as_posix()] = {"rows": len(rows)}
    write_json(stage / "tables.json", {
        "schema": "orcatca.material.tables/v1",
        "paper_tables": {
            **{f"Table {n}": f"table_rows/table{n}.json" for n in range(1, 4)},
            **{f"Table S{n}": f"table_rows/table_s{n}.json" for n in range(1, 12)},
        },
        "notes": [
            "Paper table rows retain full precision; display_rows use the paper's printed precision.",
            "The original report summaries and the underlying CSV tables are indexed separately.",
            "A null cell is missing or not applicable; it is not a zero.",
        ],
        "tables": table_index,
    })
    files = {
        path.relative_to(stage).as_posix(): sha256(path)
        for path in sorted(stage.rglob("*")) if path.is_file()
    }
    write_json(stage / "material_manifest.json", {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository": PAPER_REPOSITORY,
        "paper_revision": PAPER_REVISION,
        "input_sha256": hashes,
        "runtime": {"python": sys.version.split()[0], **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")
        }},
        "fonts": fonts,
        "figure_style": FIGURE_STYLE,
        "checks": {
            "paper_inputs_match": True,
            "derived_tables": comparison,
            "replayed_decisions": 374880,
            "split_settings": 480,
            "full_settings": 48,
            "acoustic_windows": 201,
            "paper_tables": paper_check,
        },
        "figures": FIGURE_SOURCES,
        "files": files,
    })
    return paper_check


def publish(stage, output):
    """Prepare a complete replacement, preserving unrelated files, then swap."""
    if destination(output) != output:
        raise ValueError("Output path changed while material was being generated")
    replacement = Path(tempfile.mkdtemp(prefix=f".{output.name}-publish-", dir=output.parent))
    backup = None
    try:
        if output.exists():
            # Symlinks are copied as links, never followed while preserving notes.
            shutil.copytree(output, replacement, dirs_exist_ok=True, symlinks=True)

        def local_path(relative):
            path = replacement / relative
            for parent in path.parents:
                if parent == replacement:
                    break
                if parent.is_symlink():
                    raise ValueError(f"Managed output overlaps a symlink: {relative}")
            return path

        for relative in LEGACY_OUTPUTS:
            path = local_path(relative)
            if path.is_file() or path.is_symlink():
                path.unlink()
        # Remove only known old copies of the same frozen data, not user notes.
        for relative in PAPER_INPUT_SHA256:
            if not relative.startswith("data/"):
                continue
            path = local_path(relative)
            if path.is_file() or path.is_symlink():
                path.unlink()
        old_data = replacement / "data"
        if old_data.is_dir() and not old_data.is_symlink() and not any(old_data.iterdir()):
            old_data.rmdir()
        for path in sorted(stage.rglob("*")):
            relative = path.relative_to(stage)
            dest = local_path(relative)
            # Do not write through a preserved symlink at any path component.
            for parent in [dest, *dest.parents]:
                if parent == replacement:
                    break
                if parent.is_symlink():
                    raise ValueError(f"Managed output overlaps a symlink: {relative}")
            if path.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        if destination(output) != output:
            raise ValueError("Output path changed while material was being prepared")
        if output.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{output.name}-previous-", dir=output.parent))
            backup.rmdir()
            output.rename(backup)
        try:
            replacement.rename(output)
        except BaseException:
            if backup is not None:
                backup.rename(output)
                backup = None
            raise
        if backup is not None:
            try:
                shutil.rmtree(backup)
            except OSError as exc:
                print(f"Material was published; previous files remain at {backup}: {exc}", file=sys.stderr)
            backup = None
    finally:
        if replacement.exists():
            shutil.rmtree(replacement)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output", "-o", type=Path, default=BASE / "material",
                        help="material directory (default: PROJECT/material)")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="refuse an existing nonempty output directory")
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Paper checks require assertions; remove -O or PYTHONOPTIMIZE")
    try:
        output = destination(args.out)
        with output_lock(output):
            if args.no_overwrite and output.exists() and any(output.iterdir()):
                raise ValueError(f"Output is not empty: {output}")
            with tempfile.TemporaryDirectory(prefix=f".{output.name}-build-", dir=output.parent) as temp:
                temp = Path(temp)
                stage = temp / "material"
                stage.mkdir()
                paper_check = build(stage, temp / "inputs")
                publish(stage, output)
        print(f"Material: {output}")
        print("Figures: Figure1.pdf, Figure2.pdf, Figure3.pdf, Figure4.pdf")
        print("Tables: tables.json, table_rows/*.json, data_json/*.json")
        print(
            f"Paper tables: {paper_check['table_count']}; "
            f"{paper_check['numeric_cells_checked']} numeric cells match the printed precision."
        )
        if paper_check.get("implementation_notes"):
            print("Table S1: implementation wording differences are documented in table_rows/table_s1.json.")
    except (OSError, ValueError, AssertionError) as exc:
        parser.exit(1, f"material: {exc}\n")


if __name__ == "__main__":
    main()
