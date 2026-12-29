from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats


COLORS = {
    "purple": "#8568B3",
    "violet": "#9B81C6",
    "cyan": "#55AEB8",
    "cyan_light": "#76BEC6",
    "pink": "#C77FA2",
    "pink_light": "#D99AB6",
    "ink": "#35313B",
    "muted": "#67616F",
    "grid": "#DDD6E9",
    "spine": "#756D7A",
    "baseline": "#958D9D",
    "purple_dark": "#563D82",
    "cyan_dark": "#2F7B85",
    "pink_dark": "#94496D",
    "amber": "#C9965B",
    "sage": "#6CA38B",
    "bg_soft": "#F7F5FA",
}

PALETTE_CYCLE = [
    COLORS["purple"],
    COLORS["cyan"],
    COLORS["pink"],
    COLORS["amber"],
    COLORS["sage"],
    COLORS["purple_dark"],
    COLORS["cyan_dark"],
    COLORS["pink_dark"],
]

CMAP_SEQ = LinearSegmentedColormap.from_list(
    "decoy_seq",
    ["#F7F5FA", "#DDD6E9", "#9B81C6", "#55AEB8", "#2F7B85"],
)

CMAP_SEQ_WARM = LinearSegmentedColormap.from_list(
    "decoy_seq_warm",
    ["#FBF7FA", "#EED6E2", "#D99AB6", "#C77FA2", "#8568B3", "#563D82"],
)

CMAP_DIV = LinearSegmentedColormap.from_list(
    "decoy_div",
    ["#94496D", "#D99AB6", "#F7F5FA", "#76BEC6", "#2F7B85"],
)


FONT_FAMILY = "DejaVu Sans"


def setup_plot_style(output_root=".", use_serif=False):
    global FONT_FAMILY

    if use_serif:
        FONT_FAMILY = "STIXGeneral"
        font_rc = {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Computer Modern Roman"],
            "mathtext.fontset": "stix",
        }
    else:
        output_root = Path(output_root)
        static_dir = (output_root / "fonts" / "inter_static").resolve()
        regular = static_dir / "Inter-Regular.ttf"
        FONT_FAMILY = FontProperties(fname=str(regular)).get_name()
        manager = font_manager.fontManager
        manager.ttflist[:] = [font for font in manager.ttflist if font.name != FONT_FAMILY]
        for path in (regular, static_dir / "Inter-Bold.ttf"):
            manager.addfont(str(path))
        for weight, path in [("normal", regular), ("bold", static_dir / "Inter-Bold.ttf")]:
            prop = FontProperties(family=[FONT_FAMILY], weight=weight)
            if Path(manager.findfont(prop, fallback_to_default=False)).resolve() != path:
                raise RuntimeError(f"Expected bundled font {path}")
        font_rc = {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
        }

    rc = {
        "font.size": 9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COLORS["spine"],
        "axes.linewidth": 0.75,
        "axes.labelcolor": COLORS["ink"],
        "axes.titlecolor": COLORS["ink"],
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.labelsize": 9,
        "axes.grid": False,
        "grid.color": COLORS["grid"],
        "grid.linestyle": ":",
        "grid.linewidth": 0.75,
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }
    rc.update(font_rc)
    plt.rcParams.update(rc)


def mean_t_ci(vals, alpha=0.05):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if n == 1:
        return m, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
    ci = t_crit * sd / np.sqrt(n)
    return m, ci, sd


def rounded(value, digits=2, *, signed=False):
    q = Decimal(1).scaleb(-digits)
    number = Decimal(f"{value:.12f}").quantize(q, rounding=ROUND_HALF_UP)
    if number == 0:
        return str(abs(number))
    return f"{number:+}" if signed else str(number)


def budget_tick(value, position):
    value = int(round(value))
    return f"{value/1000:g}k" if value >= 1000 else f"{value:,}"


def style_axis(ax, budgets=None, show_xlabel=True, xlabel="Training budget (episodes)"):
    if budgets is not None:
        ax.set_xscale("log", base=10)
        ax.set_xticks(budgets)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(budget_tick))
        ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", color=COLORS["grid"], linewidth=0.75)
    ax.grid(axis="x", linestyle=":", color=COLORS["grid"], linewidth=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["spine"])
    ax.spines["bottom"].set_color(COLORS["spine"])
    ax.tick_params(axis="both", length=3, width=0.7, direction="out")

    if show_xlabel and xlabel:
        ax.set_xlabel(xlabel)

    ax.margins(x=0.06)


def add_panel_label(ax, label):
    ax.text(
        -0.02,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=COLORS["ink"],
    )


def line_handle(color, label, ls="-", marker="o"):
    return Line2D(
        [0], [0],
        color=color,
        linestyle=ls,
        marker=marker,
        markerfacecolor=color,
        markeredgecolor="none",
        linewidth=1.5,
        markersize=4.5,
        label=label,
    )


def ci_handle(label="95% t-CI (10 seeds)"):
    return Patch(
        facecolor=COLORS["ink"],
        edgecolor="none",
        alpha=0.16,
        label=label,
    )


def save_figure(fig, path, dpi=300):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def save_dual(fig, out_dir, stem, dpi=300):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {stem}.png + .pdf")
    return png_path, pdf_path
