"""Plot transfer rates, recording counts and measured spectra."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from common import BINARY, binary_rows, read
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ink = "#132c3b"
blue = "#125b89"
orange = "#bd4a15"
green = "#007b70"
gray = "#516674"
rule = "#b2c4ce"
grid = "#dae4e9"
light = "#e5eef4"
warm = "#f9e8dc"
width = 6.56
HEIGHT_SCALE = 0.90 * 0.95
TEXT_SIZE = 8.5
TITLE_SIZE = 9.0
HEADER_OFFSET_PT = 6.0
PANEL_LEFT = (0.005, 0.505)
FIGURE_STYLE = {
    "revision": "material-layout/3",
    "width_inches": width,
    "height_scale": HEIGHT_SCALE,
    "text_size_pt": TEXT_SIZE,
    "title_size_pt": TITLE_SIZE,
    "panel_header_offset_pt": HEADER_OFFSET_PT,
    "panel_header_alignment": "left/center; shared baseline within each row",
    "panel_dividers": False,
}
folds = ["fold00", "fold02", "fold01"]
names = ["Scripps", "JASCO–ONC", "DFO"]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": TEXT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": TEXT_SIZE,
        "legend.fontsize": TEXT_SIZE,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": gray,
        "axes.linewidth": 0.58,
        "xtick.labelsize": TEXT_SIZE,
        "ytick.labelsize": TEXT_SIZE,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.pad": 2,
        "xtick.major.pad": 2.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "savefig.bbox": None,
        "axes.axisbelow": True,
    }
)


def paper_figure(height):
    """Reduce page height, keeping width, point sizes and glyph proportions."""
    return plt.figure(figsize=(width, height * HEIGHT_SCALE))


def header_y(fig, axes_top):
    """Place compact-panel headers a fixed number of points above the axes."""
    return axes_top + HEADER_OFFSET_PT / (72 * fig.get_figheight())


def label(fig, x, y, key, word=""):
    fig.text(
        x, y, f"({key})  {word}".rstrip(),
        weight="bold", fontsize=TITLE_SIZE, ha="left", va="center",
    )


def symbol(m, c, hollow=False, ls="none", lw=1.0, sz=4.6):
    return Line2D(
        [],
        [],
        marker=m,
        ms=sz,
        color=c,
        mec=c,
        mfc="white" if hollow else c,
        mew=0.88,
        ls=ls,
        lw=lw,
    )


def legend(fig, xy, items, labels, ncol=3, handle=1.25, pad=1.0):
    fig.legend(
        items,
        labels,
        bbox_to_anchor=xy,
        bbox_transform=fig.transFigure,
        loc="center",
        frameon=False,
        ncol=ncol,
        handletextpad=0.43,
        handlelength=handle,
        columnspacing=pad,
        borderaxespad=0,
        borderpad=0,
        fontsize=TEXT_SIZE,
    )


def store(fig, dest, title):
    fig.savefig(
        dest,
        format="pdf",
        dpi=650,
        metadata=dict(Title=title, Author="Xiaoliang Chen and Le Chang"),
    )
    plt.close(fig)


def half_density(ax, values, y, height, col):
    """Scott's bandwidth, clipped to observations. Each ridge has the same peak height."""
    v = np.asarray(values, dtype=float)
    sd = v.std(ddof=1)
    if len(v) < 3 or sd < 1e-10:
        return
    xx = np.linspace(v.min(), v.max(), 240)
    bw = sd * len(v) ** (-0.2)
    z = np.exp(-0.5 * ((xx[:, None] - v) / bw) ** 2).sum(axis=1)
    level = y + height * z / z.max()
    ax.fill_between(xx, y, level, color=col, alpha=0.29, lw=0)
    ax.plot(xx, level, color=col, lw=0.83, zorder=2)
    ax.plot([xx[0], xx[-1]], [y, y], color=col, lw=0.48, alpha=0.55, zorder=2)


def spread(x, gap, step, levels):
    """Place nearby observations in different lanes without moving the measured x values."""
    bins = [-np.inf] * levels
    out = np.empty(len(x))
    for i in np.argsort(x, kind="stable"):
        free = [j for j in range(levels) if x[i] - bins[j] > gap]
        j = free[0] if free else int(np.argmin(bins))
        out[i] = step * j
        bins[j] = x[i]
    return out


def figure1(src, dest):
    p = read(src / "split_comparisons.csv")
    fig = paper_figure(4.23)
    label(fig, PANEL_LEFT[0], 0.957, "a", "Scripps")
    label(fig, PANEL_LEFT[1], 0.957, "b", "JASCO–ONC")
    fig.text(0.005, 0.891, "Excess flag rate (percentage points)", va="center", size=TEXT_SIZE)
    legend(
        fig,
        (0.755, 0.891),
        [symbol("o", gray, sz=2.6), symbol("D", ink, sz=4.1)],
        ["Split comparison", "Seed mean"],
        2,
        handle=0.83,
        pad=1.28,
    )
    for j, (left, f) in enumerate(zip([0.151, 0.584], folds)):
        ax = fig.add_axes([left, 0.552, 0.344, 0.297])
        part = p[(p.fold == f) & (p.method == BINARY) & p.alpha.eq(0.01)].copy()
        assert len(part) == 30 and part.groupby("seed").size().eq(10).all()
        part["AB"] = part.test_AB_fpr - part.check_AB_fpr
        part["HW"] = part.test_HW_fpr - part.check_HW_fpr
        limits = [(-1.7, 32.5), (-0.32, 4.65)][j]
        ticks = [np.arange(0, 31, 5), np.arange(0, 5)][j]
        ax.set(xlim=limits, ylim=(-0.5, 2.57), xticks=ticks, yticks=[2, 1, 0])
        ax.set_yticklabels(["All", "Background", "Humpback"] if j == 0 else [""] * 3)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", color=grid, lw=0.50)
        ax.axvline(0, lw=0.75, c=gray)
        if j == 0:
            ax.get_yticklabels()[0].set_weight("bold")
        unit = (limits[1] - limits[0]) / (width * 72 * 0.344)
        for k, (key, color) in enumerate(zip(["difference", "AB", "HW"], [blue, orange, green])):
            v = part[key].to_numpy() * 100
            means = part.groupby("seed")[key].mean().to_numpy() * 100
            y = 2 - k
            half_density(ax, v, y + 0.025, 0.402, color)
            ax.scatter(
                v,
                y - 0.07 - spread(v, 2.10 * unit, 0.090, 5),
                s=5.5,
                fc=color,
                ec="white",
                lw=0.22,
                zorder=3,
                alpha=0.88,
            )
            offsets = spread(means, 5.48 * unit, 0.176, 3)
            ax.scatter(
                means, y + 0.072 + offsets, s=18, marker="D", fc=ink, ec="white", lw=0.55, zorder=5
            )
            ax.text(
                1.026,
                y,
                f"{v.mean():.2f}",
                ha="left",
                va="center",
                size=TEXT_SIZE,
                weight="bold" if k == 0 else "normal",
                transform=ax.get_yaxis_transform(),
            )
    label(fig, PANEL_LEFT[0], 0.432, "c", "Scripps")
    label(fig, PANEL_LEFT[1], 0.432, "d", "JASCO–ONC")
    legend(
        fig,
        (0.510, 0.359),
        [Line2D([], [], ls=(0, (2, 2)), color=ink, lw=1.1)],
        ["Mean of the larger HW or AB check rate in each comparison"],
        1,
        handle=2.5,
    )
    for j, (f, left, top) in enumerate([("fold00", 0.083, 10), ("fold02", 0.565, 4)]):
        part = p[(p.fold == f) & (p.method == BINARY) & p.alpha.eq(0.01)]
        dat = (
            part[["projected", "HW_contribution", "AB_contribution", "test_fpr"]].mean().values
            * 100
        )
        mx = part.maximum.mean() * 100
        ax = fig.add_axes([left, 0.084, 0.412, 0.234])
        ax.set_xlim(-0.57, 3.58)
        ax.set_ylim(0, top)
        ax.set_yticks([0, 5, 10] if j == 0 else [0, 2, 4])
        ax.set_xticks(range(4), ["Projected", "HW", "AB", "Observed"])
        if j == 0:
            ax.set_ylabel("Flag rate (%)", labelpad=3)
        bases = [0, dat[0], dat[0] + dat[1], 0]
        for k, (height, base, col) in enumerate(zip(dat, bases, [blue, green, orange, gray])):
            ax.bar(k, height, 0.64, bottom=base, fc=col, ec="none", zorder=3)
            if k < 3:
                ax.plot([k + 0.32, k + 0.68], [base + height] * 2, c=rule, lw=1, zorder=2)
            y = base + height + top * 0.024
            if k == 0 and abs(y - mx) < top * 0.128:
                y = mx + 0.02 * top
            if k == 1 and abs(y - mx) < top * 0.12:
                y = mx + 0.022 * top
            ax.text(
                k,
                y,
                ("+" if k in [1, 2] else "") + f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=TEXT_SIZE,
                weight="bold",
                zorder=7,
            )
        ax.axhline(mx, lw=0.91, ls=(0, (2, 2)), color=ink, zorder=5)
    store(
        fig,
        dest / "Fig1.pdf",
        "Observed and projected flag rates by test collection and acoustic label",
    )


def figure2(src, dest):
    sites = read(src / "site_contributions.csv")
    whole = binary_rows(read(src / "full_counts.csv"))
    pops = binary_rows(read(src / "population_counts.csv"))
    win = read(src / "acoustic_windows.csv")
    fig = paper_figure(4.52)
    label(fig, PANEL_LEFT[0], 0.962, "a", "Non-target windows flagged (%)")
    label(fig, PANEL_LEFT[1], 0.962, "b", "Change in recall (percentage points)")
    legend(
        fig,
        (0.245, 0.895),
        [symbol("o", blue, sz=4.3), symbol("D", orange, sz=4.0)],
        ["Background", "Humpback"],
        2,
        handle=0.84,
        pad=1.28,
    )
    locs = [
        "Cape Elizabeth",
        "Quinault Canyon",
        "Boundary Pass",
        "Haro Strait North",
        "Haro Strait South",
        "Strait of Georgia",
        "Barkley Canyon",
    ]
    y = np.array([6.4, 5.4, 4, 3, 2, 1, 0])
    ax = fig.add_axes([0.148, 0.593, 0.312, 0.266])
    ax.set(
        xlim=(0, 25), ylim=(-0.53, 6.93), xticks=[0, 5, 10, 15, 20, 25], yticks=y, yticklabels=locs
    )
    ax.tick_params(axis="y", length=0, pad=4.1)
    ax.grid(axis="x", lw=0.52, color=grid)
    ax.axhline(4.7, color=rule, ls=(0, (2.3, 1.7)), lw=0.75, xmin=-0.45, xmax=1, clip_on=False)
    for site, h in zip(locs, y):
        v = sites[sites.site.eq(site)]
        xy = []
        for row in v.itertuples():
            rate = 100 * row.split_flags / (30 * row.n)
            color, marker = (blue, "o") if row.label == "AB" else (orange, "D")
            xy.append(rate)
            ax.scatter(
                rate,
                h,
                s=22.5,
                marker=marker,
                fc=color,
                ec="white",
                lw=0.6,
                zorder=5,
                clip_on=False,
            )
            high = row.label == "AB" and len(v) == 2 and rate > 15
            ax.annotate(
                f"{rate:.1f}",
                xy=(rate, h),
                xytext=(-4.15 if high else 4.15, 0),
                textcoords="offset points",
                ha="right" if high else "left",
                va="center",
                size=TEXT_SIZE,
                color=color,
                weight="bold",
                zorder=6,
                bbox=dict(pad=0.24, fc="white", ec="none", alpha=0.97),
            )
        ax.plot([min(xy) if len(xy) > 1 else 0, max(xy)], [h, h], lw=1.15, c="#adc3cc", zorder=1)
    ax = fig.add_axes([0.681, 0.593, 0.241, 0.313])
    ax.set(xlim=(-50, 28), ylim=(-0.64, 7.55), xticks=[-40, -20, 0, 20], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=grid, lw=0.54)
    ax.axvline(0, color=gray, lw=0.76, zorder=2)
    for j, f in enumerate(folds[:2]):
        y = 7.07 - j * 4.15
        ax.text(
            -0.72,
            y,
            names[j],
            transform=ax.get_yaxis_transform(),
            va="center",
            size=TEXT_SIZE,
            weight="bold",
            color=blue,
        )
        for k, (eco, title) in enumerate(
            [("All", "All"), ("SRKW", "Southern Res."), ("TKW", "Transient")]
        ):
            z = (
                whole[whole.fold == f]
                if eco == "All"
                else pops[(pops.fold == f) & pops.ecotype.eq(eco)]
            )
            raw = z.pivot(index="seed", columns="role", values="target_recall")
            values = 100 * (raw.holdout - raw.calibrate).to_numpy()
            assert len(values) == 3
            m = values.mean()
            h = y - 0.96 - k * 0.985
            col = orange if m < 0 else green
            ax.barh(h, m, height=0.62, fc=col, alpha=0.78, lw=0, zorder=2)
            ax.scatter(
                values,
                h + np.array([0.19, 0, -0.19]),
                s=12.4,
                facecolors="white",
                edgecolors=ink,
                lw=0.72,
                zorder=4,
            )
            ax.text(
                -0.075,
                h,
                title,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                size=TEXT_SIZE,
            )
            ax.text(
                1.275,
                h,
                f"{m:+.1f}".replace("-", "−"),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight="bold" if eco == "SRKW" else "normal",
                size=TEXT_SIZE,
            )
    label(fig, PANEL_LEFT[0], 0.468, "c", "Level of quieter frames")
    label(fig, PANEL_LEFT[1], 0.468, "d", "Scripps detections by unit")
    legend(
        fig,
        (0.243, 0.41),
        [
            symbol("o", blue, True, sz=3.3),
            symbol("D", orange, sz=3.6),
            symbol("s", green, True, sz=3.6),
        ],
        ["No flag", "Flagged", "Calibration"],
        3,
        handle=0.73,
        pad=0.94,
    )
    ax = fig.add_axes([0.107, 0.128, 0.368, 0.228])
    ax.set(
        xlim=(-91, -45),
        ylim=(-1.02, 3.65),
        xticks=[-90, -80, -70, -60, -50],
        yticks=[2.56, 1.72, 0.27, -0.57],
    )
    ax.set_yticklabels(["AB (52)", "Cal. (12)", "HW (100)", "Cal. (12)"])
    ax.tick_params(axis="y", length=0, pad=2.6)
    ax.spines["left"].set_visible(False)
    ax.axhline(1.31, lw=0.5, color=rule)
    ax.grid(axis="x", color=grid, lw=0.53)
    for j, c in enumerate(["AB", "HW"]):
        h = 2.64 - j * 2.29
        sub = win[(win.raw_class == c) & win.role.eq("all_SIO_annotated_negative")]
        v = sub.low_decile_db.to_numpy()
        hit = (sub.full_seeds > 0).to_numpy()
        half_density(ax, v, h + 0.108, 0.77, blue)
        off = spread(v, 0.64, 0.11, 5)
        for group, mk, fc, ec, size in [
            (~hit, "o", "white", blue, 4.9),
            (hit, "D", orange, "white", 12.7),
        ]:
            ax.scatter(
                v[group],
                h + 0.007 - off[group],
                s=size,
                fc=fc,
                ec=ec,
                marker=mk,
                lw=0.43,
                zorder=4 if mk == "o" else 5,
            )
        val = win[
            (win.raw_class == c) & win.role.eq("same_label_source_control")
        ].low_decile_db.to_numpy()
        ax.scatter(
            val,
            h - 0.825 - spread(val, 0.96, 0.148, 3),
            s=10.4,
            fc="white",
            ec=green,
            marker="s",
            lw=0.73,
            zorder=5,
            clip_on=False,
        )
        for row, base in [(v, h + 0.12), (val, h - 0.67)]:
            x = np.median(row)
            ax.plot([x, x], [base, base + 0.37], lw=1.4, c=ink, zorder=6, solid_capstyle="butt")
    ax.set_xlabel("10th percentile (dB re FS)", labelpad=2.6)
    rates = read(src / "full_counts.csv")
    population = read(src / "population_counts.csv")
    days = read(src / "day_summary.csv")
    days = days[(days.method == BINARY) & (days.fold == "fold00")]

    def recalls(frame):
        sub = frame[(frame.fold == "fold00") & (frame.role == "holdout") & (frame.method == BINARY)]
        return sub.groupby("alpha").target_recall.mean().loc[[0.01, 0.05]].to_numpy()

    sr = population.loc[population.ecotype.eq("SRKW")]
    kw_days = days[["days_1", "days_5"]].div(days.target_days, axis=0).mean().to_numpy()
    srfiles = read(src / "srkw_rule_pairs.csv")
    sr_days = srfiles[["hits_1", "hits_5"]].gt(0).mean().to_numpy()
    ratios = np.vstack([recalls(rates), recalls(sr), kw_days, sr_days]) * 100
    legend(
        fig,
        (0.775, 0.41),
        [symbol("s", blue, sz=5), symbol("s", "#75c6b3", sz=5)],
        ["1% rule", "5% rule"],
        2,
        pad=1.5,
        handle=0.8,
    )
    ax = fig.add_axes([0.717, 0.120, 0.264, 0.256])
    ax.set(xlim=(0, 100), ylim=(-0.48, 3.48), xticks=[0, 25, 50, 75, 100], yticks=[3, 2, 1, 0])
    ax.set_yticklabels(["KW windows", "SRKW windows", "KW site-days", "SRKW site-days"])
    ax.tick_params(axis="y", length=0, pad=4.2)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=grid, lw=0.48)
    ax.set_xlabel("Detected (%)", labelpad=2.6)
    for i, row in enumerate(ratios):
        for j, pct in enumerate(row):
            h = 3 - i + 0.2 - 0.4 * j
            col = (blue, "#75c6b3")[j]
            ax.barh(h, pct, height=0.37, color=col, zorder=2)
            ax.text(
                pct - 2.4,
                h - 0.018,
                ("100" if pct == 100 else f"{pct:.1f}"),
                ha="right",
                va="center",
                fontsize=TEXT_SIZE,
                weight="bold",
                color="white" if j == 0 else ink,
            )
    store(
        fig,
        dest / "Fig2.pdf",
        "Flag rates by site and detection of killer whales by population and sampling unit",
    )


spectral = LinearSegmentedColormap.from_list(
    "deepwater",
    [
        (0, "#061725"),
        (0.20, "#0c2638"),
        (0.40, "#1d485f"),
        (0.57, "#53828c"),
        (0.73, "#acbca1"),
        (0.88, "#f4d791"),
        (1, "#fff7d1"),
    ],
    N=256,
)


def spec(cache, n):
    return np.load(cache / ("%03d.npy" % n))[:241]


def plot_spec(ax, cache, n, showx, showy, linear=False):
    v = spec(cache, n)
    hz = (np.arange(242) - 0.5) / 32
    t = 0.011 + np.arange(498) * 0.01
    ax.pcolormesh(
        t,
        hz,
        v,
        shading="flat",
        rasterized=True,
        vmin=-119,
        vmax=-50,
        cmap=spectral,
        antialiased=False,
    )
    ax.set_facecolor("#061725")
    ax.set_xlim(0, 5)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    if linear:
        ax.set_ylim(0, 7.5)
        ax.set_yticks([0, 2, 4, 6])
    else:
        ax.set_yscale("log", base=2)
        ax.set_ylim(0.2, 7.50)
        ax.set_yticks([0.25, 1, 4, 7.5], ["0.25", "1", "4", "7.5"])
        ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelbottom=showx, labelleft=showy, length=2.2, pad=1.6)
    if not showx:
        ax.tick_params(axis="x", length=0)
    if not showy:
        ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def colorbar(fig, x, y, w, h):
    c = fig.add_axes([x, y, w, h])
    bar = mpl.colorbar.ColorbarBase(
        c,
        cmap=spectral,
        norm=mpl.colors.Normalize(-119, -50),
        orientation="horizontal",
        ticks=[-110, -90, -70, -50],
    )
    bar.ax.tick_params(labelsize=TEXT_SIZE, length=2.4, pad=1.2)
    bar.outline.set_visible(False)


def figure3(cache, dest):
    fig = paper_figure(4.57)
    data = [
        [(16, "3/3"), (133, "3/3"), (194, "")],
        [(17, "0/3"), (132, "0/3"), (191, "")],
        [(159, ""), (173, ""), (184, "")],
    ]
    for j, (title, color) in enumerate(
        zip(["Background", "Humpback whale", "Southern Resident"], [orange, green, blue])
    ):
        x = 0.093 + j * 0.306
        fig.text(x, 0.968, title, fontsize=TITLE_SIZE, weight="bold", color=color, va="center")
        for i, items in enumerate(data):
            n, hit = items[j]
            y = 0.762 - i * 0.206
            ax = fig.add_axes([x, y, 0.286, 0.145])
            plot_spec(ax, cache, n, i == 2, j == 0)
            heading = header_y(fig, y + 0.145)
            label(
                fig, x, heading, chr(97 + i * 3 + j),
                ("Scripps" if i < 2 else "DFO") + f"   W{n:03d}",
            )
            if hit:
                fig.text(
                    x + 0.286,
                    heading,
                    hit,
                    fontsize=TEXT_SIZE,
                    va="center",
                    ha="right",
                    color=orange if i == 0 else blue,
                    weight="bold",
                )
    fig.text(0.012, 0.622, "Frequency (kHz)", va="center", rotation=90, fontsize=TEXT_SIZE)
    fig.text(0.24, 0.279, "Time in window (s)", ha="center", va="center", size=TEXT_SIZE)
    fig.text(0.578, 0.284, "Log power (dB re FS)", ha="right", size=TEXT_SIZE, va="center")
    colorbar(fig, 0.60, 0.277, 0.374, 0.0185)
    for j, (n, m) in enumerate([(16, 17), (133, 132)]):
        x = 0.094 + j * 0.493
        # Reserve room for fixed-size ticks and the shared x-axis label.
        ax = fig.add_axes([x, 0.096, 0.391, 0.086])
        ax.set_ylim([-85, -36] if j == 0 else [-84, -52])
        ax.set_yticks([-80, -60, -40] if j == 0 else [-80, -70, -60])
        if j == 0:
            ax.set_ylabel("dB re FS", labelpad=2.4)
        ax.grid(axis="y", color=grid, lw=0.55)
        for num, col in [(m, blue), (n, orange)]:
            d = spec(cache, num)[7:241]
            level = 10 * np.log10((2 / 1.5) * (10.0 ** (d.astype(float) / 10)).sum(axis=0))
            ax.plot(0.016 + np.arange(497) * 0.01, level, c=col, lw=0.74)
        ax.set_xlim(0, 5)
        ax.set_xticks(np.arange(6))
        heading = header_y(fig, 0.096 + 0.086)
        label(fig, PANEL_LEFT[j], heading, "j" if j == 0 else "k")
        legend(
            fig,
            (x + 0.195, heading),
            [Line2D([], [], color=orange, lw=1.25), Line2D([], [], color=blue, lw=1.25)],
            [f"W{n:03d}  flagged", f"W{m:03d}  unflagged"],
            2,
            handle=1.6,
            pad=1.05,
        )
    fig.text(0.533, 0.006, "Time in window (s)", va="bottom", ha="center", size=TEXT_SIZE)
    store(
        fig,
        dest / "Fig3.pdf",
        "Matched windows in the same recording and examples from calibration",
    )


def figure4(src, cache, dest):
    from matplotlib.patches import Rectangle

    win = read(src / "acoustic_windows.csv").set_index("number")
    f = paper_figure(3.13)
    for j, n in enumerate([1, 2, 155]):
        x = 0.081 + j * 0.309
        heading = header_y(f, 0.619 + 0.259)
        label(
            f, x, heading, chr(97 + j),
            ("Scripps" if j < 2 else "DFO") + f"   W{n:03d}",
        )
        if j < 2:
            f.text(
                x + 0.284,
                heading,
                f"{int(win.loc[n, 'full_seeds'])}/3",
                ha="right",
                va="center",
                size=TEXT_SIZE,
                weight="bold",
                color=[blue, orange][j],
            )
        a = f.add_axes([x, 0.619, 0.284, 0.259])
        plot_spec(a, cache, n, True, j == 0)
        if j == 0:
            a.set_ylabel("Frequency (kHz)", labelpad=1.7)
        if j < 2:
            a.add_patch(
                Rectangle(
                    (win.loc[n, "sweep_time_s"] - 0.005, 0.8),
                    1,
                    2.7,
                    fc="none",
                    ec="#fff1bb",
                    lw=1.05,
                )
            )
    f.text(0.217, 0.494, "Time in window (s)", ha="center", va="center", size=TEXT_SIZE)
    f.text(0.596, 0.512, "Log power (dB re FS)", ha="right", size=TEXT_SIZE, va="center")
    colorbar(f, 0.614, 0.504, 0.354, 0.026)
    label(f, PANEL_LEFT[0], 0.381, "d", "Mean spectra")
    label(f, PANEL_LEFT[1], 0.381, "e", "Same-file pairs")
    a = f.add_axes([0.101, 0.147, 0.371, 0.175])
    a.set(xlim=(0.15, 7.5), ylim=(-118, -53), xticks=[1, 2, 3, 4, 5, 6, 7], yticks=[-110, -90, -70])
    a.set_xlabel("Frequency (kHz)", labelpad=1.8)
    a.set_ylabel("dB re FS", labelpad=1.7)
    a.grid(axis="y", color=grid, lw=0.55)
    for n, col, ls in [(155, green, "--"), (1, blue, "-"), (2, orange, "-")]:
        p = 10 ** (spec(cache, n).astype(float)[7:241] / 10)
        a.plot(np.arange(7, 241) / 32, 10 * np.log10(p.mean(1)), c=col, lw=0.85, ls=ls)
    for n, col, x in [(1, blue, 0.244), (2, orange, 0.324), (155, green, 0.404)]:
        f.text(x, 0.381, "W%03d" % n, c=col, va="center", size=TEXT_SIZE, weight="bold")
    z = read(src / "within_recording_pairs.csv").dropna(subset=["nearest"])
    a = f.add_axes([0.622, 0.147, 0.354, 0.175])
    a.set(
        xlim=(-7.4, 7.4),
        ylim=(-0.68, 1.72),
        xticks=[-6, -3, 0, 3, 6],
        yticks=[0, 1],
        yticklabels=["HW", "AB"],
    )
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color=grid, lw=0.55)
    a.set_xlabel("Flagged minus unflagged RMS (dB)", labelpad=1.8)
    a.axvline(0, c=gray, lw=0.92)
    for i, lab in enumerate(["HW", "AB"]):
        sub = z[z.label.eq(lab)]
        values = sub.rms_difference_db.to_numpy()
        a.plot([values.min(), values.max()], [i, i], c=rule, lw=0.76)
        for n, v, y in zip(sub.number, values, i + spread(values, 0.55, 0.277, 2)):
            special = n in (16, 133)
            a.scatter(
                [v],
                [y],
                marker="D" if special else "o",
                s=25 if special else 14.5,
                fc=orange if special else blue,
                ec="white",
                lw=0.45,
                zorder=4,
            )
    legend(
        f,
        (0.88, 0.381),
        [symbol("o", blue, sz=3.5), symbol("D", orange, sz=4.0)],
        ["Other", "Fig. 3"],
        2,
        handle=0.64,
        pad=1.1,
    )
    store(f, dest / "Fig4.pdf", "Repeated sweeps and within-recording level differences")
