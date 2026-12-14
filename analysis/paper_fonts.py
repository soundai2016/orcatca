"""Pin the bundled Liberation Sans build used for repeatable paper layouts."""

import hashlib
from pathlib import Path

from common import BASE

FONT_DIRECTORY = "assets/fonts/liberation-sans-1.07.4"
FONT_SHA256 = {
    "LiberationSans-Regular.ttf": "f8ace1f892b2bd9dc1792ba7f097fa7588f84fed48321480e04de5390828221f",
    "LiberationSans-Bold.ttf": "361c61b82d575c5c35fd9157fda8b0194bcfcd0d88ea8521a4fb5dd53d33dddc",
    "LiberationSans-Italic.ttf": "832b4406dbef23628800d3aaad21048534ac84d7e3ad955be83b8172ed8ef512",
    "LiberationSans-BoldItalic.ttf": "a224075ac17495ad0a3af3bc0a419ac0704a8b3fd1095456201fb9b095fc281d",
}


def configure():
    from matplotlib import font_manager as fm
    from matplotlib import ft2font

    folder = BASE / FONT_DIRECTORY
    checked = {}
    for name, expected in FONT_SHA256.items():
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing bundled paper font: {path}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Bundled paper font changed: {path}")
        checked[f"{FONT_DIRECTORY}/{name}"] = actual

    # A newer system font with the same family name would otherwise win a tie.
    fm.fontManager.ttflist = [entry for entry in fm.fontManager.ttflist
                             if entry.name != "Liberation Sans"]
    for name in FONT_SHA256:
        fm.fontManager.addfont(str(folder / name))
    fm.fontManager._findfont_cached.cache_clear()
    for style, weight, name in (
        ("normal", "normal", "Regular"), ("normal", "bold", "Bold"),
        ("italic", "normal", "Italic"), ("italic", "bold", "BoldItalic"),
    ):
        actual = Path(fm.findfont(fm.FontProperties(
            family="Liberation Sans", style=style, weight=weight), fallback_to_default=False))
        if actual.resolve() != (folder / f"LiberationSans-{name}.ttf").resolve():
            raise ValueError("Matplotlib did not select the bundled paper font")
    return {
        "family": "Liberation Sans", "version": "1.07.4",
        "distribution": "Debian fonts-liberation 1:1.07.4-11",
        "sha256": checked, "freetype_version": ft2font.__freetype_version__,
        "provenance": f"{FONT_DIRECTORY}/PROVENANCE.json",
        "note": "Data, labels and image pixels are checked separately from renderer-dependent text layout.",
    }
