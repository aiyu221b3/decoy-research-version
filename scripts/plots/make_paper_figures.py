#!/usr/bin/env python3
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

warnings.filterwarnings("ignore", message=".*findfont.*")

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "new_runs"
DEEP = ROOT / "results" / "deep_studies"
OUT_ROOT = ROOT / "manuscript" / "figures" / "paper"
OUT_DIR = OUT_ROOT / "inter"
FONTS_DIR = ROOT / "manuscript" / "fonts"
SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]

PAL = {
    "plum":       "#6E4F9E",
    "plum_light": "#A38CC9",
    "teal":       "#1B7A8C",
    "teal_light": "#55AAB8",
    "rose":       "#B53D65",
    "rose_light": "#D9839F",
    "amber":      "#C47B29",
    "slate":      "#6A6475",
    "slate_mid":  "#9A93A6",
    "ink":        "#26232C",
    "muted":      "#5E5869",
    "grid":       "#EAE6F1",
    "rule":       "#D4CEDF",
    "bg_soft":    "#F7F5FA",
}

CMAP_PLUM = LinearSegmentedColormap.from_list(
    "decoy_plum", ["#FAF8FC", "#DFD3F0", "#A689CE", "#6E4F9E", "#3E2861"]
)
CMAP_ROSE = LinearSegmentedColormap.from_list(
    "decoy_rose", ["#FFFDFD", "#F7DCE5", "#E295B0", "#B53D65", "#6E1D39"]
)

FIGURE_META = [
    ("paper_fig01_gap_and_decomposition", "Figure 2: Co-Training Performance Gap & Sequential Error Attribution"),
    ("paper_fig02_crossplay_and_red_queen", "Figure 3: Partner-Specific and Temporal Cross-Play"),
    ("paper_fig03_timeout_mechanism", "Figure 4: Timeout Accusation Concentration & Evaluation Perturbations"),
    ("paper_fig04_causal_mc_rescue", "Figure 5: 2×2 Q vs. MC Learner Crossover & 500k Retention"),
    ("paper_fig05_incentives_and_surrender", "Figure 6: Fraudster Profit Incentives & Signaling Against Fixed Bayes"),
]


def register_and_detect_inter() -> list[str]:
    static_dir = FONTS_DIR / "inter_static"
    ttfs = sorted(static_dir.glob("*.ttf"))
    assert ttfs, f"No static TrueType Inter fonts found in {static_dir}"

    # use static truetype
    fm.fontManager.ttflist = [
        f for f in fm.fontManager.ttflist
        if not (f.name.startswith("Inter") and not f.fname.lower().endswith(".ttf"))
    ]
    for fp in ttfs:
        fm.fontManager.addfont(str(fp))

    fam_name = fm.FontProperties(fname=str(ttfs[0])).get_name()
    return [fam_name, "DejaVu Sans"]


def configure_inter_style():
    mpl.rcdefaults()
    fam = register_and_detect_inter()

    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "path.simplify": False,
        "font.family": "sans-serif",
        "font.sans-serif": fam,
        "mathtext.fontset": "custom",
        "mathtext.rm": fam[0],
        "mathtext.it": f"{fam[0]}:italic",
        "mathtext.bf": f"{fam[0]}:bold",
        "mathtext.cal": f"{fam[0]}:italic",
        "mathtext.default": "regular",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": PAL["ink"],
        "axes.linewidth": 0.72,
        "axes.labelcolor": PAL["ink"],
        "axes.labelsize": 7.8,
        "axes.labelpad": 3.4,
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": PAL["grid"],
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 7.7,
    })

    bold_path = fm.findfont(fm.FontProperties(family=fam, weight="bold"))
    reg_path = fm.findfont(fm.FontProperties(family=fam, weight="regular"))
    assert reg_path.lower().endswith(".ttf") and bold_path.lower().endswith(".ttf"), f"Expected TrueType .ttf fonts, got regular={reg_path}, bold={bold_path}"
    print(f"[font] Active family: {fam[0]} | regular={Path(reg_path).name} | bold={Path(bold_path).name}")


from decimal import Decimal, ROUND_HALF_UP

def fmt_half_up(val: float, dec: int = 1) -> str:
    q = Decimal("1" if dec == 0 else "0." + "0" * (dec - 1) + "1")
    return str(Decimal(f"{abs(val):.12f}").quantize(q, rounding=ROUND_HALF_UP))

def fmt_signed(val: float, dec: int = 1, show_plus: bool = False) -> str:
    s = fmt_half_up(val, dec)
    if val < 0 and Decimal(s) != 0:
        return f"\u2212{s}"
    if show_plus and val > 0 and Decimal(s) != 0:
        return f"+{s}"
    return s


def seed_vec(df, metric):
    return df.set_index("seed").loc[SEEDS, metric].to_numpy(dtype=float)


def mean_ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(np.mean(x))
    if n <= 1:
        return m, 0.0
    sd = float(np.std(x, ddof=1))
    hw = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return m, hw


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["ink"])
    ax.spines["bottom"].set_color(PAL["ink"])
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PAL["grid"], lw=0.55, zorder=0)
    else:
        ax.grid(False)


def panel_header(ax, letter: str, title: str, subtitle: str = ""):
    y_title = 1.135 if subtitle else 1.05
    ax.text(
        0.0, y_title, f"({letter}) {title}",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8.4, fontweight="bold", color=PAL["ink"],
    )
    if subtitle:
        ax.text(
            0.0, 1.035, subtitle,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.8, color=PAL["muted"],
        )


def draw_bottom_legend_strip(fig, groups, rule_y=0.16, legend_y=0.068, colspace=1.10, show_rules=False):
    eff_colspace = max(colspace, 1.12)

    tmp_artists = []
    for g_title, handles, labels, _x_left, ncol in groups:
        t_art = (
            fig.text(0.05, 0.12, g_title, ha="left", va="top", fontsize=7.5, fontweight="bold", color=PAL["ink"])
            if g_title else None
        )
        l_art = fig.legend(
            handles, labels,
            loc="upper left", bbox_to_anchor=(0.05, 0.08),
            ncol=ncol, frameon=False, fontsize=7.3,
            borderpad=0.0, borderaxespad=0.0,
            handlelength=1.85, handletextpad=0.50, columnspacing=eff_colspace, labelspacing=0.40,
        )
        tmp_artists.append((t_art, l_art))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    widths, title_hs, leg_hs = [], [], []
    for t_art, l_art in tmp_artists:
        tb = t_art.get_window_extent(renderer).transformed(inv) if t_art is not None else None
        lb = l_art.get_window_extent(renderer).transformed(inv)
        widths.append(max(tb.width if tb is not None else 0.0, lb.width))
        title_hs.append(tb.height if tb is not None else 0.0)
        leg_hs.append(lb.height)
        if t_art is not None:
            t_art.remove()
        l_art.remove()

    main_axes = [a for a in fig.axes if a.get_position().width > 0.08]
    x_min = min(a.get_position().x0 for a in main_axes) if main_axes else 0.04
    x_max = max(a.get_position().x1 for a in main_axes) if main_axes else 0.96
    span = x_max - x_min
    total_w = sum(widths)
    n = len(groups)

    if n > 1 and (span - total_w) < 0.045 * (n - 1):
        x_min, x_max = 0.032, 0.968
        span = x_max - x_min

    if n == 1:
        xs = [x_min + 0.5 * (span - total_w)]
        gap = 0.0
    else:
        raw_gap = (span - total_w) / (n - 1)
        if n == 2 and raw_gap > 0.18:
            gap = 0.12
            block_w = total_w + gap
            cur = x_min + 0.5 * (span - block_w)
        else:
            gap = max(0.025, raw_gap)
            cur = x_min
        xs = []
        for w in widths:
            xs.append(cur)
            cur += w + gap

    max_th = max(title_hs) if title_hs else 0.0
    max_lh = max(leg_hs) if leg_hs else 0.0
    hdr_gap = 0.014 if max_th > 0 else 0.0
    min_title_y = 0.018 + max_lh + hdr_gap + max_th
    title_y = max(rule_y - 0.026, min_title_y)
    row1_top_y = title_y - max_th - hdr_gap

    if show_rules:
        line = Line2D(
            [x_min, x_max], [rule_y, rule_y],
            transform=fig.transFigure, color=PAL["rule"], lw=0.75, clip_on=False,
        )
        fig.add_artist(line)

    for idx, ((g_title, handles, labels, _x_left, ncol), x_left) in enumerate(zip(groups, xs)):
        if show_rules and idx > 0:
            vx = x_left - 0.5 * gap
            vline = Line2D(
                [vx, vx], [0.018, rule_y - 0.016],
                transform=fig.transFigure, color=PAL["rule"], lw=0.65, clip_on=False,
            )
            fig.add_artist(vline)
        if g_title:
            fig.text(
                x_left, title_y, g_title,
                ha="left", va="top", fontsize=7.5, fontweight="bold", color=PAL["ink"],
            )
            ly = row1_top_y
        else:
            ly = title_y

        leg = fig.legend(
            handles, labels,
            loc="upper left", bbox_to_anchor=(x_left, ly),
            ncol=ncol, frameon=False, fontsize=7.3,
            borderpad=0.0, borderaxespad=0.0,
            handlelength=1.85, handletextpad=0.50, columnspacing=eff_colspace, labelspacing=0.40,
        )
        for txt in leg.get_texts():
            txt.set_color(PAL["ink"])


def format_k_ticks(ax, ckpts, labelsize=7.4):
    ax.set_xscale("log")
    ax.set_xticks(ckpts)
    ax.set_xticklabels([f"{c // 1000}k" for c in ckpts], fontsize=labelsize)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def load_study05_inv500_curves():
    csvs = sorted(DEEP.glob("study_05*.csv"))
    ckpts_expected = [10000, 25000, 50000, 100000, 250000, 500000]
    for p in csvs:
        df = pd.read_csv(p)
        cols = set(df.columns)
        inv_c = next((c for c in ("inv_ckpt", "inv_checkpoint", "inv_cp", "inv_ep", "inv_step") if c in cols), None)
        trd_c = next((c for c in ("trd_ckpt", "trd_checkpoint", "trd_cp", "trd_ep", "trd_step") if c in cols), None)
        if inv_c and trd_c and "fraudster_catch_rate" in cols and "timeout_rate" in cols:
            sub = df[df[inv_c] == 500000].copy()
            ckpts = sorted(sub[trd_c].unique())
            if "seed" in cols:
                base_f = seed_vec(sub[sub[trd_c] == ckpts[0]], "fraudster_catch_rate")
                base_to = seed_vec(sub[sub[trd_c] == ckpts[0]], "timeout_rate")
                df_m, df_ci, dto_m, dto_ci = [], [], [], []
                for c in ckpts:
                    vf = seed_vec(sub[sub[trd_c] == c], "fraudster_catch_rate")
                    vto = seed_vec(sub[sub[trd_c] == c], "timeout_rate")
                    mf, cf = mean_ci95(100.0 * (vf - base_f))
                    mt, ct = mean_ci95(100.0 * (vto - base_to))
                    df_m.append(mf); df_ci.append(cf)
                    dto_m.append(mt); dto_ci.append(ct)
                return ckpts, np.array(df_m), np.array(df_ci), np.array(dto_m), np.array(dto_ci)

    raise FileNotFoundError(f"Could not parse study_05 temporal cross-play CSVs from {[p.name for p in csvs]}")


def load_all_data():
    return {
        "d1": pd.read_csv(RUNS / "new_01_frozen_q/new_01_frozen_q_per_seed.csv"),
        "d2": pd.read_csv(RUNS / "new_02_frozen_mc/new_02_frozen_mc_per_seed.csv"),
        "d3": pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv"),
        "d4": pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv"),
        "d5": pd.read_csv(RUNS / "new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv"),
        "d7": pd.read_csv(RUNS / "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv"),
        "d9": pd.read_csv(RUNS / "new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv"),
        "d10": pd.read_csv(RUNS / "new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv"),
        "d11": pd.read_csv(RUNS / "new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv"),
        "d13": pd.read_csv(RUNS / "new_13_mitigation_fsp_timescale/new_13_mitigation_per_seed.csv"),
        "d14": pd.read_csv(RUNS / "new_14_coadapt_vs_bayes/new_14_coadapt_vs_bayes_per_seed.csv"),
        "d16": pd.read_csv(RUNS / "new_16_joint_mc_const_alpha/new_16_joint_mc_per_seed.csv"),
        "d17": pd.read_csv(RUNS / "new_17_mc_vs_q_crossover/new_17_crossover_per_seed.csv"),
        "d18": pd.read_csv(RUNS / "new_18_final_polish_mc_500k/new_18_final_polish_per_seed.csv"),
        "s4": pd.read_csv(DEEP / "study_04_quantized_bayes_per_seed.csv"),
        "s5_curves": load_study05_inv500_curves(),
        "s6_df": pd.read_csv(DEEP / "study_06_forensics_and_lesions.csv"),
        "t_j_to": pd.read_csv(DEEP / "study_06_trans_joint_self_to.csv", index_col=0),
    }


def build_fig01(data):
    d1, d2, d3, d4, d10, s4 = data["d1"], data["d2"], data["d3"], data["d4"], data["d10"], data["s4"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.30), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.078, right=0.980, top=0.82, bottom=0.295, wspace=0.25)

    ax = axes[0]
    ckpts_all = [10000, 25000, 50000, 100000, 250000, 500000]
    series = [
        ("Frozen MC", d2, PAL["teal"], "--", "s", "white", 1.55, 4.1),
        ("Frozen Q", d1, PAL["slate"], ":", "^", "white", 1.45, 4.2),
        ("Fresh Inv. BR", d4, PAL["plum"], "-", "o", PAL["plum"], 1.95, 4.3),
        ("Joint TD(0) Q", d3, PAL["rose"], "-", "D", PAL["rose"], 1.95, 4.1),
    ]
    h_learn = []
    for lbl, df_s, col, ls, mk, mfc, lw, ms in series:
        cks = [c for c in ckpts_all if c in set(df_s["checkpoint"].unique())]
        ms_arr, ci_arr = [], []
        for c in cks:
            m, ci = mean_ci95(100.0 * seed_vec(df_s[df_s["checkpoint"] == c], "fraudster_catch_rate"))
            ms_arr.append(m); ci_arr.append(ci)
        ms_arr, ci_arr = np.array(ms_arr), np.array(ci_arr)
        ax.plot(cks, ms_arr, color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=mfc, mec=col, mew=1.0, zorder=4)
        ax.fill_between(cks, ms_arr - ci_arr, ms_arr + ci_arr, color=col, alpha=0.13, lw=0, zorder=2)
        h_learn.append(Line2D([0], [0], color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=mfc, mec=col, mew=1.0))

    b_cont = 100.0 * seed_vec(d10[d10["policy"] == "bayes_sequential"], "fraudster_catch_rate").mean()
    r_leg = 100.0 * seed_vec(d10[d10["policy"] == "random_legal"], "fraudster_catch_rate").mean()
    ax.axhline(b_cont, color=PAL["ink"], ls=(0, (4, 2.5)), lw=1.0, alpha=0.75, zorder=1)
    ax.axhline(r_leg, color=PAL["slate_mid"], ls=(0, (1.5, 2)), lw=1.0, alpha=0.9, zorder=1)

    j500_m = 100.0 * seed_vec(d3[d3["checkpoint"] == 500000], "fraudster_catch_rate").mean()
    f500_m = 100.0 * seed_vec(d4[d4["checkpoint"] == 500000], "fraudster_catch_rate").mean()
    ax.annotate(
        "\u221216.2 pp\nco-adaptation", xy=(500000, 0.5 * (f500_m + j500_m)),
        xytext=(120000, 52.0), ha="center", va="center",
        fontsize=7.6, fontweight="bold", color=PAL["rose"],
        arrowprops=dict(arrowstyle="-|>", color=PAL["rose"], lw=0.85, connectionstyle="arc3,rad=0.14"),
    )
    ax.plot([500000, 500000], [j500_m + 1.4, f500_m - 1.4], color=PAL["rose"], lw=1.1, ls=":", zorder=3)

    format_k_ticks(ax, ckpts_all, labelsize=7.4)
    ax.set_xlabel("Training episodes (log scale)")
    ax.set_ylabel("Fraudster catch rate $F$ (%)")
    ax.set_ylim(16, 106)
    ax.set_xlim(7400, 720000)
    clean_ax(ax, "y")
    panel_header(ax, "a", "Learning trajectories", "Stationary vs. joint training (10 seeds)")

    ax2 = axes[1]
    s_cont = 100.0 * seed_vec(s4[s4["policy"] == "bayes_continuous"], "fraudster_catch_rate")
    s_3bin = 100.0 * seed_vec(s4[s4["policy"] == "bayes_3bin_seq"], "fraudster_catch_rate")
    s_15t = 100.0 * seed_vec(s4[s4["policy"] == "bayes_15tuple_markov"], "fraudster_catch_rate")
    s_fbr = 100.0 * seed_vec(d4[d4["checkpoint"] == 500000], "fraudster_catch_rate")
    s_jnt = 100.0 * seed_vec(d3[d3["checkpoint"] == 500000], "fraudster_catch_rate")

    stages = [
        ("Bayes\nCont.", s_cont, PAL["ink"]),
        ("Bayes\n3-Bin", s_3bin, PAL["teal"]),
        ("Bayes\n15-Tuple", s_15t, PAL["teal_light"]),
        ("Fresh\nInv. BR", s_fbr, PAL["plum"]),
        ("Joint\nTD(0) Q", s_jnt, PAL["rose"]),
    ]
    xs = np.arange(len(stages))
    means = [mean_ci95(v)[0] for _, v, _ in stages]
    cis = [mean_ci95(v)[1] for _, v, _ in stages]

    tot_drop = means[0] - means[-1]
    for i in range(len(stages) - 1):
        drop = means[i] - means[i + 1]
        share = 100.0 * drop / tot_drop
        seg_col = PAL["rose"] if i == 3 else PAL["slate_mid"]
        ax2.plot([xs[i], xs[i + 1]], [means[i], means[i + 1]], color=seg_col,
                 ls="--" if i < 3 else "-", lw=1.2 if i < 3 else 1.75, zorder=2)
        if i == 0:
            ax2.text(0.50, 102.4, f"\u2212{fmt_half_up(drop, 2)} pp", ha="center", va="bottom", fontsize=7.4, color=PAL["muted"])
        elif i == 1:
            ax2.text(1.62, 100.6, f"\u2212{fmt_half_up(drop, 1)} pp\n({fmt_half_up(share, 0)}%)", ha="center", va="bottom", fontsize=7.4, color=PAL["muted"])
        elif i == 2:
            ax2.text(2.64, 96.4, f"\u2212{fmt_half_up(drop, 1)} pp\n({fmt_half_up(share, 0)}%)", ha="center", va="bottom", fontsize=7.4, color=PAL["muted"])
        elif i == 3:
            ax2.text(3.56, 87.2, f"\u2212{fmt_half_up(drop, 1)} pp\n({fmt_half_up(share, 1)}%)", ha="left", va="center", fontsize=7.7, fontweight="bold", color=PAL["rose"])

    rng_j = np.linspace(-0.11, 0.11, len(SEEDS))
    y_lbls = [96.0, 95.8, 91.4, 86.0, 68.0]
    for i, (_, vec_s, col) in enumerate(stages):
        ax2.scatter(np.full(len(SEEDS), xs[i]) + rng_j, vec_s, color=col, alpha=0.34, s=11, lw=0, zorder=3)
        ax2.errorbar(xs[i], means[i], yerr=cis[i], fmt="o", color=col, mfc="white" if i < 3 else col,
                     mec=col, mew=1.2, ms=4.8, ecolor=PAL["ink"], elinewidth=1.05, capsize=2.3, zorder=5)
        ax2.text(xs[i], y_lbls[i], f"{fmt_half_up(means[i], 1)}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color=col)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[0] for s in stages], fontsize=7.7)
    ax2.set_xlim(-0.48, 4.78)
    ax2.set_ylim(62.0, 111.0)
    ax2.set_ylabel("Catch rate $F$ at 500k (%)")
    clean_ax(ax2, "y")
    panel_header(ax2, "b", "Sequential error attribution", "Share of 25.3 pp deficit vs. Bayes")

    h_ref = [
        Line2D([0], [0], color=PAL["ink"], ls=(0, (4, 2.5)), lw=1.0),
        Line2D([0], [0], color=PAL["slate_mid"], ls=(0, (1.5, 2)), lw=1.0),
    ]
    draw_bottom_legend_strip(
        fig,
        groups=[
            ("Learners (mean ± 95% t-CI)", h_learn, ["Frozen MC", "Frozen Q", "Fresh Inv. BR", "Joint TD(0) Q"], 0.036, 2),
            ("References", h_ref, ["Continuous Bayes (99.96%)", "Random Legal (23.61%)"], 0.56, 1),
        ],
        rule_y=0.172, legend_y=0.070, colspace=1.1,
    )
    return fig


def build_fig02(data):
    d5 = data["d5"]
    ckpts_rq, rq_df_m, rq_df_ci, rq_dto_m, rq_dto_ci = data["s5_curves"]

    fig = plt.figure(figsize=(7.0, 3.22))
    gs = fig.add_gridspec(
        1, 7,
        width_ratios=[1.10, 0.035, 0.058, 0.56, 0.96, 0.36, 1.24],
        left=0.068, right=0.986, top=0.81, bottom=0.285, wspace=0.0,
    )
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])
    ax3 = fig.add_subplot(gs[0, 6])

    mat = 100.0 * d5.pivot(index="inv_seed", columns="trd_seed", values="fraudster_catch_rate").loc[SEEDS, SEEDS].to_numpy()
    im = ax.pcolormesh(np.arange(11) - 0.5, np.arange(11) - 0.5, mat, cmap=CMAP_PLUM, vmin=68.0, vmax=86.5, shading="flat")
    ax.set_aspect("equal"); ax.invert_yaxis()
    for i in range(10):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=PAL["rose"], lw=0.95, zorder=4))
    ax.set_xticks([0, 4, 9])
    ax.set_xticklabels(["s71", "s104", "s149"], fontsize=7.5)
    ax.set_yticks([0, 4, 9])
    ax.set_yticklabels(["s71", "s104", "s149"], fontsize=7.5)
    ax.set_xlabel("Trader seed")
    ax.set_ylabel("Investigator seed")

    y_edges = np.linspace(68.0, 86.5, 65)
    y_mids = 0.5 * (y_edges[:-1] + y_edges[1:])
    cax.pcolormesh([0.0, 1.0], y_edges, y_mids[:, None], cmap=CMAP_PLUM, vmin=68.0, vmax=86.5, shading="flat", edgecolor="face", lw=0.0)
    cax.set_ylim(68.0, 86.5)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([70, 75, 80, 85])
    cax.tick_params(labelsize=7.4, length=2.2, pad=2.0)
    for sp in cax.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color(PAL["ink"])
    cax.set_title("$F$ (%)", fontsize=7.5, color=PAL["ink"], pad=3.5)
    panel_header(ax, "a", "10×10 cross-play", "Diagonal = training partner")

    diag = d5[d5["is_self_play"]].set_index("inv_seed").loc[SEEDS]
    off = d5[~d5["is_self_play"]].groupby("inv_seed").mean(numeric_only=True).loc[SEEDS]
    metrics_b = [
        ("Catch\n$F$", 100.0 * (diag["fraudster_catch_rate"] - off["fraudster_catch_rate"]).to_numpy(), PAL["plum"]),
        ("Timeout\n$\\mathrm{TO}$", 100.0 * (diag["timeout_rate"] - off["timeout_rate"]).to_numpy(), PAL["rose"]),
        ("Cond.\n$F$", 100.0 * (diag["conditional_fraudster_rate"] - off["conditional_fraudster_rate"]).to_numpy(), PAL["slate"]),
    ]
    xb = np.arange(len(metrics_b))
    rng_j = np.linspace(-0.14, 0.14, len(SEEDS))
    for i, (_, vec_d, col) in enumerate(metrics_b):
        m, ci = mean_ci95(vec_d)
        ax2.bar(i, m, width=0.52, color=col, alpha=0.32, edgecolor=col, lw=1.0, zorder=2)
        ax2.scatter(np.full(len(SEEDS), i) + rng_j, vec_d, color=col, s=11, alpha=0.75, lw=0, zorder=4)
        ax2.errorbar(i, m, yerr=ci, fmt="none", ecolor=PAL["ink"], elinewidth=1.05, capsize=2.4, zorder=5)
        if m >= 0:
            y_t = max(m + ci, float(np.max(vec_d))) + 0.55
            va = "bottom"
        else:
            y_t = min(m - ci, float(np.min(vec_d))) - 0.55
            va = "top"
        ax2.text(i, y_t, fmt_signed(m, 2, show_plus=True), ha="center", va=va, fontsize=7.6, fontweight="bold", color=col)

    ax2.axhline(0.0, color=PAL["ink"], lw=0.75, zorder=3)
    ax2.text(2.0, 2.2, "$C$ equiv.\n(±2 pp)", ha="center", va="bottom", fontsize=7.4, color=PAL["muted"])
    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in metrics_b], fontsize=7.7)
    ax2.set_ylabel("Self \u2212 stranger (pp)")
    ax2.set_ylim(-8.8, 8.8)
    ax2.set_yticks([-8, -4, 0, 4, 8])
    clean_ax(ax2, "y")
    panel_header(ax2, "b", "Partner-specific gap", "Lower self-play catch in 10/10 seeds")

    ax3.axhline(0.0, color=PAL["slate_mid"], ls=":", lw=0.8, zorder=1)
    ax3.plot(ckpts_rq, rq_df_m, color=PAL["plum"], ls="-", lw=1.8, marker="o", ms=4.1, mfc="white", mec=PAL["plum"], mew=1.1, zorder=4)
    if np.any(rq_df_ci > 0):
        ax3.fill_between(ckpts_rq, rq_df_m - rq_df_ci, rq_df_m + rq_df_ci, color=PAL["plum"], alpha=0.14, lw=0, zorder=2)
    ax3.plot(ckpts_rq, rq_dto_m, color=PAL["rose"], ls="--", lw=1.75, marker="s", ms=3.9, mfc=PAL["rose"], mec=PAL["rose"], zorder=4)
    if np.any(rq_dto_ci > 0):
        ax3.fill_between(ckpts_rq, rq_dto_m - rq_dto_ci, rq_dto_m + rq_dto_ci, color=PAL["rose"], alpha=0.13, lw=0, zorder=2)

    ax3.scatter([ckpts_rq[-1]], [rq_df_m[-1]], s=54, facecolors="none", edgecolors=PAL["rose"], lw=1.1, zorder=6)
    ax3.annotate(
        "\u22123.2 pp\nvs. 250k", xy=(ckpts_rq[-1], rq_df_m[-1]), xytext=(100000, -4.7),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["plum"],
        arrowprops=dict(arrowstyle="-|>", color=PAL["plum"], lw=0.75),
    )
    ax3.text(ckpts_rq[-1], rq_dto_m[-1] + 1.55, f"{fmt_signed(rq_dto_m[-1], 1, show_plus=True)} pp",
             ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["rose"])

    format_k_ticks(ax3, ckpts_rq, labelsize=7.4)
    ax3.set_xlabel("Trader checkpoint $t'$")
    ax3.set_ylabel("Shift from $t'=10\\mathrm{k}$ (pp)")
    ax3.set_ylim(-6.4, 6.8)
    ax3.set_xlim(6800, 820000)
    clean_ax(ax3, "y")
    panel_header(ax3, "c", "Temporal cross-play", "500k Inv. vs. Traders ($t'$)")

    h_a = [Patch(facecolor="none", edgecolor=PAL["rose"], lw=1.0)]
    h_c = [
        Line2D([0], [0], color=PAL["plum"], ls="-", lw=1.8, marker="o", ms=4.1, mfc="white", mec=PAL["plum"], mew=1.1),
        Line2D([0], [0], color=PAL["rose"], ls="--", lw=1.75, marker="s", ms=3.9, mfc=PAL["rose"], mec=PAL["rose"]),
    ]
    draw_bottom_legend_strip(
        fig,
        groups=[
            ("Cross-Play Matrix (a)", h_a, ["Boxed diagonal = self-play"], 0.036, 1),
            ("500k Inv. Shift from $t'=10\\mathrm{k}$ (c, mean ± 95% t-CI)", h_c, ["Catch rate $\\Delta F$", "Timeout rate $\\Delta\\mathrm{TO}$"], 0.40, 2),
        ],
        rule_y=0.145, legend_y=0.056, colspace=1.15,
    )
    return fig


def build_fig03(data):
    t_j_to, s6_df = data["t_j_to"], data["s6_df"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.18), gridspec_kw={"width_ratios": [1.04, 0.90, 1.18]})
    fig.subplots_adjust(left=0.072, right=0.985, top=0.81, bottom=0.285, wspace=0.35)

    ax = axes[0]
    pref = ["OBSERVE", "FOCUS", "ACCUSE", "VOTE"]
    rows = [k for k in pref if k in t_j_to.index and t_j_to.loc[k].sum() > 0]
    cols = [k for k in pref if k in t_j_to.columns and t_j_to[k].sum() > 0]
    sub_t = t_j_to.loc[rows, cols].to_numpy(dtype=float)
    if np.nanmax(sub_t) <= 1.05:
        sub_t = 100.0 * sub_t

    short_map = {"OBSERVE": "OBS", "FOCUS": "FOC", "ACCUSE": "ACC", "VOTE": "VOTE"}
    ax.pcolormesh(np.arange(sub_t.shape[1] + 1) - 0.5, np.arange(sub_t.shape[0] + 1) - 0.5, sub_t, cmap=CMAP_ROSE, vmin=0, vmax=100, shading="flat")
    ax.set_aspect("equal"); ax.invert_yaxis()
    for r in range(sub_t.shape[0]):
        for c in range(sub_t.shape[1]):
            v = sub_t[r, c]
            txt_col = "white" if v >= 52 else PAL["ink"]
            ax.text(c, r, f"{fmt_half_up(v, 1)}%", ha="center", va="center",
                    fontsize=7.7, fontweight="bold" if v >= 50 else "normal", color=txt_col)
    if "ACCUSE" in rows and "ACCUSE" in cols:
        ri, ci_idx = rows.index("ACCUSE"), cols.index("ACCUSE")
        ax.add_patch(Rectangle((ci_idx - 0.5, ri - 0.5), 1, 1, fill=False, edgecolor=PAL["ink"], lw=1.25))

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([short_map[c] for c in cols], fontsize=7.8)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([short_map[r] for r in rows], fontsize=7.8)
    ax.set_xlabel("Next action $a_{t+1}$")
    ax.set_ylabel("Current action $a_t$")
    panel_header(ax, "a", "Timeout transitions", "Timeouts at 500k checkpoint")

    ax2 = axes[1]
    intact = s6_df[s6_df["lesion"] == "intact"]
    burn_specs = [
        ("Fresh\nBR", "fresh_br"),
        ("Cross-\nPlay", "joint_xplay_partner"),
        ("Joint\nSelf", "joint_self"),
    ]
    xb = np.arange(len(burn_specs))
    acc_ms, obs_ms = [], []
    for _, tag in burn_specs:
        sub = intact[intact["agent_tag"] == tag]
        acc_ms.append(float(sub["to_mean_acc"].mean()))
        obs_ms.append(float(sub["to_mean_obs"].mean()))

    ax2.bar(xb, acc_ms, width=0.54, color=PAL["rose"], alpha=0.86, edgecolor=PAL["ink"], lw=0.6)
    ax2.bar(xb, obs_ms, width=0.54, bottom=acc_ms, color=PAL["teal"], alpha=0.84, edgecolor=PAL["ink"], lw=0.6)
    for i, (a, o) in enumerate(zip(acc_ms, obs_ms)):
        ax2.text(i, a * 0.50, f"{fmt_half_up(a, 2)}", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
        if o >= 1.2:
            ax2.text(i, a + o * 0.50, f"{fmt_half_up(o, 2)}", ha="center", va="center", fontsize=7.7, fontweight="bold", color="white")
        else:
            ax2.text(i, a + o + 0.25, f"{fmt_half_up(o, 2)}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PAL["teal"])

    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in burn_specs], fontsize=7.8)
    ax2.set_ylabel("Steps / timeout episode")
    ax2.set_ylim(0, 11.4)
    clean_ax(ax2, "y")
    panel_header(ax2, "b", "Timeout budget burn", "10-unit attention allocation")

    ax3 = axes[2]
    les_specs = [
        ("Current\nMarket", "lesion_curr_market"),
        ("Inspect.\nMemory", "lesion_inspections"),
        ("Focus\nBit", "lesion_focus_bit"),
    ]
    xl = np.arange(len(les_specs))
    w = 0.34
    for offset, tag, col, hatch in [(-w / 2, "fresh_br", PAL["plum"], ""), (+w / 2, "joint_self", PAL["rose"], "//")]:
        vals, cis = [], []
        for _, les in les_specs:
            b_df = s6_df[(s6_df["agent_tag"] == tag) & (s6_df["lesion"] == "intact")]
            l_df = s6_df[(s6_df["agent_tag"] == tag) & (s6_df["lesion"] == les)]
            m_d, ci_d = mean_ci95(100.0 * (seed_vec(l_df, "fraudster_catch_rate") - seed_vec(b_df, "fraudster_catch_rate")))
            vals.append(m_d); cis.append(ci_d)
        ax3.bar(xl + offset, vals, width=w, color=col, alpha=0.84, edgecolor=PAL["ink"], lw=0.6, hatch=hatch)
        ax3.errorbar(xl + offset, vals, yerr=cis, fmt="none", ecolor=PAL["ink"], elinewidth=1.0, capsize=2.2)
        for i, (v, ci) in enumerate(zip(vals, cis)):
            ax3.text(xl[i] + offset, v - ci - 1.9, fmt_signed(v, 1), ha="center", va="top",
                     fontsize=7.4, fontweight="bold", color=col)

    ax3.axhline(0.0, color=PAL["ink"], lw=0.75)
    ax3.annotate(
        "small Δ\n($p = 0.30$)", xy=(1.0 + w + 0.04, -2.5), xytext=(1.82, -39.0),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["rose"],
        arrowprops=dict(arrowstyle="-|>", color=PAL["rose"], lw=0.8, connectionstyle="arc3,rad=0.14"),
    )
    ax3.set_xticks(xl)
    ax3.set_xticklabels([s[0] for s in les_specs], fontsize=7.7)
    ax3.set_ylabel("Lesion $\\Delta F$ (pp)")
    ax3.set_ylim(-76.0, 6.0)
    ax3.set_yticks([0, -20, -40, -60])
    clean_ax(ax3, "y")
    panel_header(ax3, "c", "In-dist. lesions", "0.19–7.10% lookup misses")

    h_burn = [
        Patch(facecolor=PAL["rose"], alpha=0.86, edgecolor=PAL["ink"], lw=0.6),
        Patch(facecolor=PAL["teal"], alpha=0.84, edgecolor=PAL["ink"], lw=0.6),
    ]
    h_les = [
        Patch(facecolor=PAL["plum"], alpha=0.84, edgecolor=PAL["ink"], lw=0.6),
        Patch(facecolor=PAL["rose"], alpha=0.84, edgecolor=PAL["ink"], lw=0.6, hatch="//"),
    ]
    draw_bottom_legend_strip(
        fig,
        groups=[
            ("Timeout Actions (b)", h_burn, ["ACCUSE", "OBSERVE"], 0.036, 2),
            ("Evaluated Policy (c, 500k)", h_les, ["Fresh Inv. BR", "Joint Self"], 0.46, 2),
        ],
        rule_y=0.145, legend_y=0.056, colspace=1.2,
    )
    return fig


def build_fig04(data):
    d3, d4, d7, d13, d16, d17, d18 = (
        data["d3"], data["d4"], data["d7"], data["d13"], data["d16"], data["d17"], data["d18"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.45), gridspec_kw={"width_ratios": [1.04, 1.16, 1.08]})
    fig.subplots_adjust(left=0.070, right=0.988, top=0.82, bottom=0.335, wspace=0.31)

    ax = axes[0]
    qq = d18[(d18["condition"] == "q_inv__q_trd_100k") & (d18["checkpoint"] == 100000)]
    qm = d17[(d17["condition"] == "q_inv__mc_trd") & (d17["checkpoint"] == 100000)]
    mq = d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100000)]
    mm = d16[d16["checkpoint"] == 100000]
    fsp = d13[(d13["condition"] == "fsp_pool_50") & (d13["checkpoint"] == 100000)]
    ts = d13[(d13["condition"] == "two_timescale_6to1") & (d13["checkpoint"] == 100000)]

    for metric, ls_m in [("fraudster_catch_rate", "-"), ("timeout_rate", "--")]:
        for dx, df0, df1, col, mk, mfc in [
            (-0.038, qq, mq, PAL["teal"], "o", PAL["teal"]),
            (+0.038, qm, mm, PAL["plum"], "s", "white"),
        ]:
            m0, c0 = mean_ci95(100.0 * seed_vec(df0, metric))
            m1, c1 = mean_ci95(100.0 * seed_vec(df1, metric))
            ax.errorbar([0.0 + dx, 1.0 + dx], [m0, m1], yerr=[c0, c1], fmt=f"{mk}{ls_m}",
                        color=col, mfc=mfc, mec=col, mew=1.0, ecolor=col,
                        lw=1.75 if ls_m == "-" else 1.4, ms=4.2, capsize=2.2, zorder=4)

    for x_off, df_b, col, mk in [(-0.38, fsp, PAL["slate"], "D"), (-0.21, ts, PAL["amber"], "^")]:
        mf, cf = mean_ci95(100.0 * seed_vec(df_b, "fraudster_catch_rate"))
        mt, ct = mean_ci95(100.0 * seed_vec(df_b, "timeout_rate"))
        ax.errorbar([x_off], [mf], yerr=[cf], fmt=mk, color=col, mfc="white", mec=col, mew=1.0, ms=4.0, capsize=1.8, zorder=5)
        ax.errorbar([x_off], [mt], yerr=[ct], fmt=mk, color=col, mfc="white", mec=col, mew=1.0, ms=3.7, capsize=1.8, zorder=5)

    ax.annotate("Main effect:\n+19.9 pp\n($p = 1.0\\times 10^{-6}$)", xy=(0.50, 79.4), xytext=(0.48, 47.0),
                ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["teal"],
                arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.8))
    ax.text(1.00, 94.2, "90.2%", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=PAL["teal"])
    ax.text(0.02, 76.8, "69.0%", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["teal"])
    ax.text(1.00, 9.6, "5.1%", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["teal"])

    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["TD(0) Q\nInv.", "Const-$\\alpha$ MC\nInv."], fontsize=7.7)
    ax.set_xlim(-0.54, 1.24)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Outcome at 100k (%)")
    clean_ax(ax, "y")
    panel_header(ax, "a", "2×2 crossover", "Matched 100k, fixed $\\alpha=0.10$")

    ax2 = axes[1]
    ckpts = [10000, 25000, 50000, 100000, 250000, 500000]
    mc500 = d18[d18["condition"] == "mc_inv__q_trd_500k"]
    fbr_ref = 100.0 * seed_vec(d4[d4["checkpoint"] == 500000], "fraudster_catch_rate").mean()

    traj_specs = [
        (mc500, PAL["teal"], "-", "o", PAL["teal"], 2.0, 4.1),
        (d7, PAL["plum"], "--", "s", "white", 1.55, 3.8),
        (d3, PAL["rose"], ":", "D", PAL["rose"], 1.55, 3.6),
    ]
    for df_t, col, ls, mk, mfc, lw, ms in traj_specs:
        cks = [c for c in ckpts if c in set(df_t["checkpoint"].unique())]
        ms_a, ci_a = [], []
        for c in cks:
            m, ci = mean_ci95(100.0 * seed_vec(df_t[df_t["checkpoint"] == c], "fraudster_catch_rate"))
            ms_a.append(m); ci_a.append(ci)
        ms_a, ci_a = np.array(ms_a), np.array(ci_a)
        ax2.plot(cks, ms_a, color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=mfc, mec=col, mew=1.0, zorder=4)
        ax2.fill_between(cks, ms_a - ci_a, ms_a + ci_a, color=col, alpha=0.13, lw=0, zorder=2)

    ax2.axhline(fbr_ref, color=PAL["slate"], ls=(0, (4, 2.5)), lw=1.0, zorder=1)
    ax2.text(9200, fbr_ref + 1.3, f"Fresh BR 500k ({fmt_half_up(fbr_ref, 1)}%)", fontsize=7.4, color=PAL["slate"])
    mc_end = 100.0 * seed_vec(mc500[mc500["checkpoint"] == 500000], "fraudster_catch_rate").mean()
    q7_end = 100.0 * seed_vec(d7[d7["checkpoint"] == 500000], "fraudster_catch_rate").mean()
    ax2.text(470000, mc_end + 1.8, f"{fmt_half_up(mc_end, 1)}%", ha="right", va="bottom", fontsize=7.7, fontweight="bold", color=PAL["teal"])
    ax2.text(470000, 69.8, f"{fmt_half_up(q7_end, 1)}%", ha="right", va="top", fontsize=7.4, fontweight="bold", color=PAL["plum"])

    format_k_ticks(ax2, ckpts, labelsize=7.4)
    ax2.set_xlabel("Training episodes (log scale)")
    ax2.set_ylabel("Catch rate $F$ (%)")
    ax2.set_ylim(54, 103)
    ax2.set_xlim(6800, 820000)
    clean_ax(ax2, "y")
    panel_header(ax2, "b", "500k durability", "Gain retained at 500k")

    ax3 = axes[2]
    bar_specs = [
        ("FSP\n100k", fsp),
        ("2-TS\n100k", ts),
        ("Q/Q\n500k", d7[d7["checkpoint"] == 500000]),
        ("MC/Q\n100k", mq),
        ("MC/Q\n500k", mc500[mc500["checkpoint"] == 500000]),
    ]
    xb = np.arange(len(bar_specs))
    w = 0.35
    acc_m, acc_c, obs_m, obs_c = [], [], [], []
    for _, df_b in bar_specs:
        ma, ca = mean_ci95(seed_vec(df_b, "mean_accusations"))
        mo, co = mean_ci95(seed_vec(df_b, "mean_observations"))
        acc_m.append(ma); acc_c.append(ca)
        obs_m.append(mo); obs_c.append(co)

    ax3.bar(xb - w / 2, acc_m, width=w, color=PAL["rose"], alpha=0.86, edgecolor=PAL["ink"], lw=0.55)
    ax3.errorbar(xb - w / 2, acc_m, yerr=acc_c, fmt="none", ecolor=PAL["ink"], elinewidth=0.95, capsize=2.0)
    ax3.bar(xb + w / 2, obs_m, width=w, color=PAL["teal"], alpha=0.84, edgecolor=PAL["ink"], lw=0.55)
    ax3.errorbar(xb + w / 2, obs_m, yerr=obs_c, fmt="none", ecolor=PAL["ink"], elinewidth=0.95, capsize=2.0)
    ax3.axvline(2.5, color=PAL["slate_mid"], ls=":", lw=0.95)
    ax3.text(1.0, 6.25, "Q Investigator", ha="center", fontsize=7.4, fontweight="bold", color=PAL["rose"])
    ax3.text(3.55, 6.25, "MC Investigator", ha="center", fontsize=7.4, fontweight="bold", color=PAL["teal"])

    ax3.set_xticks(xb)
    ax3.set_xticklabels([s[0] for s in bar_specs], fontsize=7.4)
    ax3.set_xlim(-0.55, 4.55)
    ax3.set_ylabel("Actions / episode")
    ax3.set_ylim(0, 7.0)
    clean_ax(ax3, "y")
    panel_header(ax3, "c", "Fewer accusations", "ACCUSE vs. OBSERVE")

    h_g1 = [
        Line2D([0], [0], color=PAL["teal"], ls="-", lw=1.7, marker="o", ms=3.9, mfc=PAL["teal"]),
        Line2D([0], [0], color=PAL["plum"], ls="-", lw=1.7, marker="s", ms=3.8, mfc="white", mec=PAL["plum"], mew=1.0),
        Line2D([0], [0], color=PAL["slate"], ls="none", marker="D", ms=3.9, mfc="white", mec=PAL["slate"], mew=1.0),
        Line2D([0], [0], color=PAL["amber"], ls="none", marker="^", ms=4.1, mfc="white", mec=PAL["amber"], mew=1.0),
        Line2D([0], [0], color=PAL["ink"], ls="--", lw=1.3),
    ]
    h_g2 = [
        Line2D([0], [0], color=PAL["teal"], ls="-", lw=1.9, marker="o", ms=3.9, mfc=PAL["teal"]),
        Line2D([0], [0], color=PAL["plum"], ls="--", lw=1.55, marker="s", ms=3.8, mfc="white", mec=PAL["plum"], mew=1.0),
        Line2D([0], [0], color=PAL["rose"], ls=":", lw=1.55, marker="D", ms=3.6, mfc=PAL["rose"]),
    ]
    h_g3 = [
        Patch(facecolor=PAL["rose"], alpha=0.86, edgecolor=PAL["ink"], lw=0.55),
        Patch(facecolor=PAL["teal"], alpha=0.84, edgecolor=PAL["ink"], lw=0.55),
    ]
    draw_bottom_legend_strip(
        fig,
        groups=[
            ("Panel (a): 100k 2×2 & Controls", h_g1, ["Q Traders", "MC Traders", "FSP 50%", "2-TS 6:1", "Timeout (dash)"], 0.032, 3),
            ("Panel (b): 500k Trajectories", h_g2, ["MC Inv. vs. Q Trd.", "Fixed-$\\alpha$ Joint Q", "Canonical Joint Q"], 0.455, 2),
            ("Panel (c): Actions", h_g3, ["ACCUSE", "OBSERVE"], 0.825, 1),
        ],
        rule_y=0.185, legend_y=0.078, colspace=0.78,
    )
    return fig


def build_fig05(data):
    d9, d11, d14 = data["d9"], data["d11"], data["d14"]
    ou100 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)]
    s0 = d11[d11["ablation"] == "fraud_stealth_scale_0"]
    s2 = d11[d11["ablation"] == "fraud_greedy_scale_2"]
    scales = [0, 1, 2]
    dfs_s = [s0, ou100, s2]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.30), gridspec_kw={"width_ratios": [1.0, 1.0, 1.14]})
    fig.subplots_adjust(left=0.070, right=0.988, top=0.81, bottom=0.32, wspace=0.31)

    ax = axes[0]
    act_specs = [
        ("mrk_FRAUDSTER_CONCEAL", PAL["rose"], "-", "o", PAL["rose"]),
        ("mrk_FRAUDSTER_SIGNAL", PAL["teal"], "--", "s", "white"),
        ("mrk_FRAUDSTER_NORMAL", PAL["slate_mid"], ":", "^", "white"),
    ]
    for col_m, col, ls, mk, mfc in act_specs:
        ms_a, ci_a = [], []
        for df_i in dfs_s:
            m, ci = mean_ci95(100.0 * seed_vec(df_i, col_m))
            ms_a.append(m); ci_a.append(ci)
        ax.errorbar(scales, ms_a, yerr=ci_a, fmt=f"{mk}{ls}", color=col, mfc=mfc, mec=col,
                    mew=1.0, ecolor=col, lw=1.75, ms=4.3, capsize=2.4, zorder=4)

    ax.set_xticks(scales)
    ax.set_xticklabels(["0\nStealth", "1\nDefault", "2\nGreedy"], fontsize=7.7)
    ax.set_xlabel("Fraudster profit scale")
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-2, 92)
    ax.set_ylabel("Fraudster action (%)")
    clean_ax(ax, "y")
    panel_header(ax, "a", "Profit vs. stealth", "Market policy at 100k")

    ax2 = axes[1]
    for col_m, col, ls, mk, mfc in [
        ("fraudster_catch_rate", PAL["plum"], "-", "o", PAL["plum"]),
        ("timeout_rate", PAL["rose"], "--", "D", "white"),
    ]:
        ms_a, ci_a = [], []
        for df_i in dfs_s:
            m, ci = mean_ci95(100.0 * seed_vec(df_i, col_m))
            ms_a.append(m); ci_a.append(ci)
        ax2.errorbar(scales, ms_a, yerr=ci_a, fmt=f"{mk}{ls}", color=col, mfc=mfc, mec=col,
                     mew=1.0, ecolor=col, lw=1.8, ms=4.3, capsize=2.4, zorder=4)
        ax2.text(0, ms_a[0] + (ci_a[0] + 2.5 if col == PAL["plum"] else -ci_a[0] - 2.8),
                 f"{fmt_half_up(ms_a[0], 1)}%", ha="center", va="bottom" if col == PAL["plum"] else "top",
                 fontsize=7.4, fontweight="bold", color=col)
        ax2.text(2, ms_a[2] + (ci_a[2] + 2.5 if col == PAL["plum"] else -ci_a[2] - 2.8),
                 f"{fmt_half_up(ms_a[2], 1)}%", ha="center", va="bottom" if col == PAL["plum"] else "top",
                 fontsize=7.4, fontweight="bold", color=col)

    ax2.set_xticks(scales)
    ax2.set_xticklabels(["0\nStealth", "1\nDefault", "2\nGreedy"], fontsize=7.7)
    ax2.set_xlabel("Fraudster profit scale")
    ax2.set_xlim(-0.35, 2.35)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Outcome rate (%)")
    clean_ax(ax2, "y")
    panel_header(ax2, "b", "Detection response", "100k Joint TD(0) Q")

    ax3 = axes[2]
    ckpts14 = [0, 25000, 50000, 100000]
    x14 = np.arange(len(ckpts14))
    for cond, ls, mfc_c, mfc_s in [
        ("vs_bayes_continuous", "-", PAL["rose"], PAL["teal"]),
        ("vs_bayes_3bin_seq", "--", "white", "white"),
    ]:
        sub = d14[d14["condition"] == cond]
        mc_m, sg_m = [], []
        for ck in ckpts14:
            m1, _ = mean_ci95(100.0 * seed_vec(sub[sub["checkpoint"] == ck], "mrk_FRAUDSTER_CONCEAL"))
            m2, _ = mean_ci95(100.0 * seed_vec(sub[sub["checkpoint"] == ck], "mrk_FRAUDSTER_SIGNAL"))
            mc_m.append(m1); sg_m.append(m2)
        ax3.plot(x14, mc_m, color=PAL["rose"], ls=ls, lw=1.65, marker="o", ms=4.0, mfc=mfc_c, mec=PAL["rose"], mew=1.0, zorder=4)
        ax3.plot(x14, sg_m, color=PAL["teal"], ls=ls, lw=1.65, marker="s", ms=4.0, mfc=mfc_s, mec=PAL["teal"], mew=1.0, zorder=4)

    ax3.text(
        0.66, 0.47, "Bayes catch (100k)\nCont.: 99.95%\n3-Bin: 99.65%",
        transform=ax3.transAxes, ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PAL["bg_soft"], edgecolor=PAL["rule"], lw=0.65),
    )
    ax3.set_xticks(x14)
    ax3.set_xticklabels(["0", "25k", "50k", "100k"], fontsize=7.7)
    ax3.set_xlabel("Co-adaptation episodes")
    ax3.set_ylabel("Fraudster action (%)")
    ax3.set_ylim(-5, 105)
    clean_ax(ax3, "y")
    panel_header(ax3, "c", "Increased signaling", "Co-adapting vs. Bayes")

    h_act = [
        Line2D([0], [0], color=PAL["rose"], ls="-", lw=1.7, marker="o", ms=4.0, mfc=PAL["rose"]),
        Line2D([0], [0], color=PAL["teal"], ls="--", lw=1.7, marker="s", ms=3.9, mfc="white", mec=PAL["teal"], mew=1.0),
        Line2D([0], [0], color=PAL["slate_mid"], ls=":", lw=1.6, marker="^", ms=4.0, mfc="white", mec=PAL["slate_mid"], mew=1.0),
    ]
    h_out = [
        Line2D([0], [0], color=PAL["plum"], ls="-", lw=1.75, marker="o", ms=4.0, mfc=PAL["plum"]),
        Line2D([0], [0], color=PAL["rose"], ls="--", lw=1.7, marker="D", ms=3.9, mfc="white", mec=PAL["rose"], mew=1.0),
    ]
    h_trk = [
        Line2D([0], [0], color=PAL["ink"], ls="-", lw=1.4, marker="o", ms=3.6, mfc=PAL["ink"]),
        Line2D([0], [0], color=PAL["ink"], ls="--", lw=1.4, marker="o", ms=3.6, mfc="white", mec=PAL["ink"], mew=0.9),
    ]
    draw_bottom_legend_strip(
        fig,
        groups=[
            ("Fraudster Actions (a, c)", h_act, ["CONCEAL", "SIGNAL", "NORMAL"], 0.032, 2),
            ("Outcomes (b)", h_out, ["Catch rate $F$", "Timeout $\\mathrm{TO}$"], 0.375, 1),
            ("Bayes Tracker (c)", h_trk, ["Continuous (solid, filled)", "3-Bin seq. (dashed, open)"], 0.625, 1),
        ],
        rule_y=0.165, legend_y=0.068, colspace=0.85,
    )
    return fig


def write_markdown_gallery():
    figures = [("paper_fig00_overview", "Figure 1: The game and study design"), *FIGURE_META]
    lines = ["# Decoy paper figures", "", "Select an image for its PDF. The filenames start at 00.", ""]
    for stem, title in figures:
        if (OUT_DIR / f"{stem}.png").is_file() and (OUT_DIR / f"{stem}.pdf").is_file():
            lines.extend([f"## {title.replace(': ', ' · ')}", "",
                          f"[![{title}](inter/{stem}.png)](inter/{stem}.pdf)", ""])
    (OUT_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    configure_inter_style()
    data = load_all_data()
    builders = [
        ("paper_fig01_gap_and_decomposition", build_fig01),
        ("paper_fig02_crossplay_and_red_queen", build_fig02),
        ("paper_fig03_timeout_mechanism", build_fig03),
        ("paper_fig04_causal_mc_rescue", build_fig04),
        ("paper_fig05_incentives_and_surrender", build_fig05),
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_pdf = OUT_ROOT / "paper_figures_5_final.pdf"
    with PdfPages(combined_pdf) as pdf_all:
        for stem, fn in builders:
            fig = fn(data)
            fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
            fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
            pdf_all.savefig(fig)
            plt.close(fig)
            print(f"  [saved] inter / {stem}.pdf + .png")

    write_markdown_gallery()
    print(f"\n[combined] Saved 5-page final vector PDF -> {combined_pdf}")


if __name__ == "__main__":
    main()
