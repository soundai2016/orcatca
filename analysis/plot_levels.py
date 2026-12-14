"""Plot the paired level comparison from control_comparisons.csv."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE = {
    "font.family": "Liberation Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "axes.spines.right": False,
}
navy = "#153651"
teal = "#00766C"
rust = "#AE481B"
grey = "#4F6370"
grid = "#DAE3E4"
white = "#FFFFFF"


def draw(folder, output=None):
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        _draw(folder, output)


def _draw(folder, output):
    df = pd.read_csv(folder / "control_comparisons.csv")
    fig = plt.figure(figsize=(10.8, 6.3), facecolor=white)

    def text(x, y, label, size, color=navy, weight="normal", **kw):
        fig.text(x, y, label, fontsize=size, color=color, weight=weight, va="top", **kw)

    text(0.043, 0.96, "Level normalization across two recording collections", 19, weight="bold")
    text(
        0.043,
        0.895,
        "OrcaTCA 2.5.0   /   Each comparison uses the same detector and the same five-second windows.",
        11,
        grey,
    )
    text(0.043, 0.81, "A    Excess flags after resetting thresholds", 13, weight="bold")
    text(0.543, 0.81, "B    Southern Resident recall at fixed thresholds", 13, weight="bold")
    text(0.043, 0.765, "Observed minus projected rate (percentage points)", 10, grey)
    text(0.543, 0.765, "Windows detected (%)", 10, grey)
    for idx, (protocol, metric, ylim, ticks) in enumerate(
        [
            ("subset", "difference", 13, np.arange(0, 13, 3)),
            ("full", "test_KW", 71, np.arange(0, 61, 15)),
        ]
    ):
        for j, (fold, name, color) in enumerate(
            [("fold00", "Scripps", teal), ("fold02", "JASCO–ONC", rust)]
        ):
            x = 0.08 + idx * 0.50 + j * 0.225
            ax = fig.add_axes([x, 0.34, 0.169, 0.302])
            text(x + 0.084, 0.698, name, 11, color, "bold", ha="center")
            frame = df.loc[(df.protocol == protocol) & (df.fold == fold)]
            data = (
                100
                * frame.pivot(index=["seed", "fit_side"], columns="transform", values=metric)[
                    ["raw", "rms60", "rms50"]
                ].to_numpy()
            )
            ax.set_xlim(-0.31, 2.31)
            ax.set_ylim(0, ylim)
            ax.set_axisbelow(True)
            ax.spines["bottom"].set_color("#7A929F")
            ax.set_yticks(ticks)
            ax.grid(axis="y", color=grid, lw=0.7)
            ax.tick_params(length=0, pad=6, colors=grey, labelsize=9.6)
            ax.set_xticks([0, 1, 2], ["Original", "−60", "−50"])
            for line in data:
                ax.plot(
                    [0, 1, 2], line, color=color, alpha=0.33, lw=0.95, marker="o", markersize=3.4
                )
            avg = data.mean(axis=0)
            ax.plot(
                [0, 1, 2], avg, color=color, lw=2.1, marker="D", markersize=4.7, mec=white, mew=0.7
            )
            for xx, n in enumerate(avg):
                ax.text(
                    xx,
                    -0.255,
                    f"{n:.2f}" if idx == 0 else f"{n:.1f}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10.6,
                    weight="bold",
                    clip_on=False,
                )
    fig.add_artist(
        mpl.lines.Line2D([0.518, 0.518], [0.24, 0.815], transform=fig.transFigure, lw=0.85, c=grid)
    )
    fig.add_artist(
        mpl.lines.Line2D([0.044, 0.96], [0.21, 0.21], transform=fig.transFigure, lw=0.85, c=grid)
    )
    text(
        0.043,
        0.181,
        "Input levels in dB re FS. Thin lines trace paired comparisons. Diamonds and bold values give the means.",
        10.7,
        navy,
        "bold",
    )
    text(
        0.043,
        0.133,
        "A    Each fit used 200 DFO windows per label to set its threshold and 200 to estimate the reference rate. The halves then switched roles.",
        10,
        grey,
    )
    text(
        0.043,
        0.094,
        "B    Three fits per collection kept their original 1% thresholds. Scripps contributes all 81 Southern Resident windows from five files.",
        10,
        grey,
    )
    text(
        0.043,
        0.059,
        "      JASCO–ONC contributes the first 81 of 7,440 by identifier, from 44 files. The comparisons share recordings.",
        10,
        grey,
    )
    fig.savefig(
        (output or folder) / "Level_comparison.pdf",
        metadata={"Title": "Level normalization with the original binary detectors"},
    )
    plt.close(fig)
