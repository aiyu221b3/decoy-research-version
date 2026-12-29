#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.plots.paper_style import (
    COLORS, CMAP_SEQ, CMAP_SEQ_WARM, CMAP_DIV,
    setup_plot_style, style_axis, add_panel_label,
    mean_t_ci, rounded, save_dual, budget_tick,
)

RUNS = ROOT / "results" / "new_runs"
DEEP = ROOT / "results" / "deep_studies"
OUT_DIR = ROOT / "manuscript" / "figures" / "diagnostics"
SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]


def _curve_stats(df, metric, ckpts):
    means, cis = [], []
    for ck in ckpts:
        vals = df[df["checkpoint"] == ck].set_index("seed").loc[SEEDS, metric].to_numpy(dtype=float)
        m, ci, _ = mean_t_ci(vals)
        means.append(m)
        cis.append(ci)
    return np.array(means), np.array(cis)


def fig01_learning_curves_500k(d1, d2, d3, d4, d10):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ckpts_pos = [10000, 25000, 50000, 100000, 250000, 500000]

    series = [
        (d2, "Frozen MC (new_02)", COLORS["cyan_dark"], "--", "s"),
        (d1, "Frozen Q (new_01)", COLORS["cyan"], "-", "o"),
        (d4, "Fresh BR vs 500k Trd (new_04)", COLORS["purple"], "-", "^"),
        (d3, "Joint Co-Adaptation (new_03)", COLORS["pink"], "-", "D"),
    ]

    ax = axes[0]
    for df, lbl, col, ls, mk in series:
        m, ci = _curve_stats(df, "fraudster_catch_rate", ckpts_pos)
        ax.plot(ckpts_pos, 100 * m, color=col, ls=ls, marker=mk, lw=1.8, ms=4.8, label=lbl)
        ax.fill_between(ckpts_pos, 100 * (m - ci), 100 * (m + ci), color=col, alpha=0.15, lw=0)

    b_m = 100 * d10[d10["policy"] == "bayes_sequential"]["fraudster_catch_rate"].mean()
    r_m = 100 * d10[d10["policy"] == "random_legal"]["fraudster_catch_rate"].mean()
    ax.axhline(b_m, color=COLORS["ink"], ls=":", lw=1.1, label=f"Bayes Sequential ({rounded(b_m)}%)")
    ax.axhline(r_m, color=COLORS["baseline"], ls="-.", lw=1.0, label=f"Random Legal ({rounded(r_m)}%)")
    style_axis(ax, budgets=ckpts_pos, xlabel="Training episodes (log scale)")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(16, 105)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), ncol=1, fontsize=7.5)
    ax.set_title("Learning Trajectories (10k to 500k Episodes)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    for df, lbl, col, ls, mk in series[:2]:
        m, ci = _curve_stats(df, "fraudster_catch_rate", ckpts_pos)
        ax2.plot(ckpts_pos, 100 * m, color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=lbl)
        ax2.fill_between(ckpts_pos, 100 * (m - ci), 100 * (m + ci), color=col, alpha=0.16, lw=0)
    ax2.annotate("10k: MC lags Q\n(-5.01 pp, p=0.023)", xy=(10000, 85.23), xytext=(15000, 86.5),
                 arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=0.8), fontsize=7.5, color=COLORS["ink"])
    ax2.annotate("500k: MC edges Q\n(+0.17 pp, p=0.003)", xy=(500000, 99.83), xytext=(95000, 95.3),
                 arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=0.8), fontsize=7.5, color=COLORS["ink"])
    style_axis(ax2, budgets=ckpts_pos, xlabel="Training episodes (log scale)")
    ax2.set_ylabel("Stationary catch rate (%)")
    ax2.set_ylim(82, 101.2)
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.set_title("Stationary MC vs Q Crossover")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig01_learning_curves_500k")


def fig02_exploitability_staircase_raincloud(d1, d3, d4, d5, d10, s4_df):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})

    m5 = d5.pivot(index="inv_seed", columns="trd_seed", values="fraudster_catch_rate").loc[SEEDS, SEEDS].to_numpy()
    pool_br = 100 * m5.max(axis=0)
    groups = [
        ("Bayes\nCont.", 100 * d10[d10["policy"] == "bayes_sequential"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["ink"]),
        ("Frozen\nQ (500k)", 100 * d1[d1["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["cyan_dark"]),
        ("Bayes\n3-Bin", 100 * s4_df[s4_df["policy"] == "bayes_3bin_seq"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["cyan"]),
        ("Bayes\n15-Tuple", 100 * s4_df[s4_df["policy"] == "bayes_15tuple_markov"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["sage"]),
        ("Fresh BR\n(new_04)", 100 * d4[d4["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["purple"]),
        ("Pool max\n(new_05)", pool_br, COLORS["violet"]),
        ("Joint IQL\n(new_03)", 100 * d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["pink"]),
        ("Random\nLegal", 100 * d10[d10["policy"] == "random_legal"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["baseline"]),
    ]

    ax = axes[0]
    rng = np.random.default_rng(42)
    for i, (lbl, vals, col) in enumerate(groups):
        m, ci, _ = mean_t_ci(vals)
        ax.bar(i, m, width=0.58, color=col, alpha=0.28, edgecolor=col, lw=1.1)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(i + jitter, vals, color=col, s=20, alpha=0.85, zorder=4, edgecolors="white", lw=0.4)
        ax.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.4, capsize=3, zorder=5)
        ax.text(i, max(m + ci, max(vals)) + 2.0, f"{rounded(m)}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=COLORS["ink"])

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Detection Across Policies (10 Seeds)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    j_vals = groups[6][1]
    p_vals = groups[5][1]
    f_vals = groups[4][1]
    xs = [0, 1, 2]
    for s_i, sd in enumerate(SEEDS):
        col = COLORS["amber"] if sd == 137 else COLORS["muted"]
        lw = 1.8 if sd == 137 else 0.9
        alp = 0.95 if sd == 137 else 0.45
        ax2.plot(xs, [j_vals[s_i], p_vals[s_i], f_vals[s_i]], color=col, lw=lw, alpha=alp, marker="o", ms=3.8)
    for x, arr, col in zip(xs, [j_vals, p_vals, f_vals], [COLORS["pink"], COLORS["violet"], COLORS["purple"]]):
        m, ci, _ = mean_t_ci(arr)
        ax2.errorbar(x, m, yerr=ci, fmt="D", color=col, ecolor=COLORS["ink"], ms=6.5, elinewidth=1.6, capsize=3.5, zorder=6)

    ax2.annotate(f"{rounded((p_vals - j_vals).mean(), signed=True)} pp\n(pool maximum)", xy=(0.5, (j_vals.mean() + p_vals.mean()) / 2), xytext=(0.40, 88.8),
                 ha="center", fontsize=7.5, color=COLORS["ink"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=0.8))
    ax2.annotate(f"{rounded((f_vals - p_vals).mean(), signed=True)} pp\n(fresh BR)", xy=(1.5, (f_vals.mean() + p_vals.mean()) / 2), xytext=(1.58, 79.0),
                 ha="center", fontsize=7.5, color=COLORS["ink"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=0.8))
    ax2.text(0.05, j_vals[SEEDS.index(137)] + 0.9, "Seed 137", fontsize=7.2, color=COLORS["amber"], fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Joint Self\n(new_03)", "Pool max\n(new_05)", "Fresh BR\n(new_04)"])
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Fraudster catch rate (%)")
    ax2.set_ylim(67, 96.5)
    ax2.set_title("Detection by Frozen Trader Group")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig02_exploitability_staircase_raincloud")


def fig03_fourway_error_waterfall(s4_df, s4_json, d3, d4):
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    gp = s4_json["gaps_pp"]

    stage_vecs = [
        ("Continuous\nBayes (re-eval)", 100 * s4_df[s4_df["policy"] == "bayes_continuous"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["cyan_dark"]),
        ("3-Bin Seq.\nBayes", 100 * s4_df[s4_df["policy"] == "bayes_3bin_seq"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["cyan"]),
        ("15-Tuple\nMarkov Bayes", 100 * s4_df[s4_df["policy"] == "bayes_15tuple_markov"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["sage"]),
        ("Fresh BR\n(new_04)", 100 * d4[d4["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["purple"]),
        ("Joint IQL\n(new_03)", 100 * d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy(), COLORS["pink_dark"]),
    ]

    drop_meta = [
        ("3-Bin Quant.", gp["1_quantization_loss__cont_minus_3bin"]["mean_pp"], COLORS["cyan"]),
        ("Markov Trunc.", gp["2_markov_truncation__3bin_minus_15tuple"]["mean_pp"], COLORS["sage"]),
        ("Model-Free Gap", -gp["3_freshBR_minus_15tuple_markov"]["mean_pp"], COLORS["purple"]),
        ("Co-Adaptation", gp["4_coadaptation_exploitability__freshBR_minus_joint"]["mean_pp"], COLORS["pink_dark"]),
    ]

    x = np.arange(len(stage_vecs))
    means, cis = [], []
    rng = np.random.default_rng(17)
    for i, (_, vals, col) in enumerate(stage_vecs):
        m, ci, _ = mean_t_ci(vals)
        means.append(m)
        cis.append(ci)
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(i + jitter, vals, color=col, alpha=0.38, s=22, zorder=3, edgecolors="white", lw=0.4)
        ax.errorbar(i, m, yerr=ci, fmt="D", color=col, ecolor=COLORS["ink"], ms=7.0, elinewidth=1.6, capsize=3.5, zorder=6)

    lbl_offsets = [(0, 1.4), (0, 1.4), (0, -2.5), (0, -2.7), (0, -4.3)]
    for i, m in enumerate(means):
        dx, dy = lbl_offsets[i]
        ax.text(i + dx, m + dy, f"{rounded(m)}%", ha="center", va="bottom" if dy > 0 else "top",
                fontsize=8.0, fontweight="bold", color=COLORS["ink"])

    total_drop = means[0] - means[-1]
    for i, (dname, dval, dcol) in enumerate(drop_meta):
        y_hi, y_lo = means[i], means[i + 1]
        ax.plot([x[i] + 0.08, x[i + 1]], [y_hi, y_hi], color=COLORS["muted"], ls=":", lw=1.0, zorder=2)
        if dval > 1.0:
            ax.annotate(
                "", xy=(x[i + 1], y_lo + 0.4), xytext=(x[i + 1], y_hi - 0.15),
                arrowprops=dict(arrowstyle="-|>", color=dcol, lw=1.8, mutation_scale=11),
                zorder=4,
            )
        pct_share = 100.0 * dval / total_drop
        y_mid = 0.5 * (y_hi + y_lo)
        if i == 0:
            ax.text(x[i + 1] - 0.45, y_hi - 1.5, f"{dname}\n-{rounded(dval)} pp ({rounded(pct_share, 0)}%)",
                    ha="center", va="top", fontsize=7.2, fontweight="bold", color=dcol)
        else:
            ax.text(x[i + 1] - 0.14, y_mid, f"{dname}\n-{rounded(dval)} pp ({rounded(pct_share, 0)}%)",
                    ha="right", va="center", fontsize=7.3, fontweight="bold", color=dcol,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stage_vecs], fontsize=8.0)
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(66, 105)
    ax.set_title(f"Sequential Decomposition of the {rounded(total_drop)} pp Detection Gap", pad=14)
    ax.text(0.5, 1.01, "Frozen 500k Traders from run 03. Study 04 uses 2,000 episodes per seed. Run 10 uses 10,000.",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2, color=COLORS["muted"])
    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig03_fourway_error_waterfall")


def fig04_outcome_composition_stacked(d1, d2, d3, d4, d6, d7, d10):
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    specs = [
        ("Bayes Seq\n(new_10)", d10[d10["policy"] == "bayes_sequential"]),
        ("Frozen MC\n(new_02)", d2[d2["checkpoint"] == 500000]),
        ("Frozen Q\n(new_01)", d1[d1["checkpoint"] == 500000]),
        ("Fresh BR\n(new_04)", d4[d4["checkpoint"] == 500000]),
        ("Fixed Alpha\n(new_07)", d7[d7["checkpoint"] == 500000]),
        ("WinReg OFF\n(new_06)", d6[d6["checkpoint"] == 500000]),
        ("Joint Main\n(new_03)", d3[d3["checkpoint"] == 500000]),
        ("Random\n(new_10)", d10[d10["policy"] == "random_legal"]),
    ]

    x = np.arange(len(specs))
    f_m = [100 * s[1]["fraudster_catch_rate"].mean() for s in specs]
    t_m = [100 * s[1]["trickster_catch_rate"].mean() for s in specs]
    i_m = [100 * s[1]["innocent_catch_rate"].mean() for s in specs]
    to_m = [100 * s[1]["timeout_rate"].mean() for s in specs]

    b1 = np.array(f_m)
    b2 = b1 + np.array(t_m)
    b3 = b2 + np.array(i_m)

    ax.bar(x, f_m, width=0.6, color=COLORS["cyan"], label="Fraudster caught (+10)")
    ax.bar(x, t_m, bottom=b1, width=0.6, color=COLORS["purple"], label="Trickster caught (-3)")
    ax.bar(x, i_m, bottom=b2, width=0.6, color=COLORS["pink_dark"], label="Innocent caught (-10)")
    ax.bar(x, to_m, bottom=b3, width=0.6, color=COLORS["grid"], edgecolor=COLORS["spine"], lw=0.6, label="Timeout (-1)")

    for idx in range(len(specs)):
        ax.text(idx, f_m[idx] / 2, f"{rounded(f_m[idx])}%", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
        if to_m[idx] >= 5.0:
            ax.text(idx, b3[idx] + to_m[idx] / 2, f"{rounded(to_m[idx], 1)}%", ha="center", va="center", color=COLORS["ink"], fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=7.8)
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Episode outcome share (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.8)
    ax.set_title("4-Way Terminal Outcome Breakdown Across Regimes (500k)", pad=28)
    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig04_outcome_composition_stacked")


def fig05_crossplay_10x10_heatmaps(d5, resid_df):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    mat_F = 100 * d5.pivot(index="inv_seed", columns="trd_seed", values="fraudster_catch_rate").loc[SEEDS, SEEDS].to_numpy()
    mat_TO = 100 * d5.pivot(index="inv_seed", columns="trd_seed", values="timeout_rate").loc[SEEDS, SEEDS].to_numpy()
    mat_R = 100 * resid_df.to_numpy()

    panels = [
        (axes[0], mat_F, CMAP_SEQ, 65, 88, "a", "10x10 Cross-Play Catch Rate (%)", False),
        (axes[1], mat_TO, CMAP_SEQ_WARM, 10, 26, "b", "10x10 Cross-Play Timeout Rate (%)", False),
        (axes[2], mat_R, CMAP_DIV, -6.5, 6.5, "c", "Interaction Residual Matrix (pp)", True),
    ]

    labels = [str(s) for s in SEEDS]
    for ax, mat, cmap, vmin, vmax, plbl, title, signed in panels:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        for i in range(10):
            for j in range(10):
                val = mat[i, j]
                norm_v = (val - vmin) / (vmax - vmin)
                txt_col = "white" if (norm_v > 0.72 or (cmap is CMAP_DIV and abs(val) > 3.6)) else COLORS["ink"]
                ax.text(j, i, rounded(val, 1, signed=signed), ha="center", va="center", fontsize=6.2, color=txt_col,
                        fontweight="bold" if i == j else "normal")
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=COLORS["ink"], lw=1.35))
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(labels, fontsize=7.2, rotation=45)
        ax.set_yticklabels(labels, fontsize=7.2)
        ax.set_xlabel("Trader seed")
        ax.set_ylabel("Investigator seed")
        ax.set_title(title, fontsize=9.2, pad=8)
        add_panel_label(ax, plbl)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7.2)

    fig.tight_layout(pad=1.1)
    save_dual(fig, OUT_DIR, "fig05_crossplay_10x10_heatmaps")


def fig06_crossplay_diag_vs_offdiag_and_vardecomp(d5, s2_json):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    diag = d5[d5["is_self_play"]].set_index("inv_seed").loc[SEEDS]
    inv_off = d5[~d5["is_self_play"]].groupby("inv_seed").mean(numeric_only=True).loc[SEEDS]

    ax = axes[0]
    metrics = [
        ("Catch Rate\n(F)", 100 * diag["fraudster_catch_rate"].to_numpy(), 100 * inv_off["fraudster_catch_rate"].to_numpy(), COLORS["purple"], -7.05),
        ("Timeout\n(TO)", 100 * diag["timeout_rate"].to_numpy(), 100 * inv_off["timeout_rate"].to_numpy(), COLORS["pink"], +7.05),
        ("Cond. Acc.\n(CondF)", 100 * diag["conditional_fraudster_rate"].to_numpy(), 100 * inv_off["conditional_fraudster_rate"].to_numpy(), COLORS["cyan"], -3.20),
    ]
    for i, (lbl, a, b, col, y_txt) in enumerate(metrics):
        d = a - b
        m, ci, _ = mean_t_ci(d)
        ax.bar(i, m, width=0.52, color=col, alpha=0.35, edgecolor=col, lw=1.2)
        ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d, color=col, s=26, zorder=4, edgecolors="white", lw=0.4)
        ax.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.5, capsize=3.5, zorder=5)
        ax.text(i, y_txt, f"{rounded(m, signed=True)} pp", ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["ink"])
    ax.axhline(0, color=COLORS["ink"], lw=0.9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([m[0] for m in metrics])
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Self-play minus off-diagonal (pp)")
    ax.set_ylim(-8.0, 8.0)
    ax.set_title("Original Pairing Versus Other Trader Groups", pad=10)
    add_panel_label(ax, "a")

    ax2 = axes[1]
    vd = s2_json["variance_decomposition"]
    keys = ["fraudster_catch_rate", "timeout_rate", "mean_reward", "conditional_fraudster_rate"]
    klbls = ["Catch Rate\n(F)", "Timeout\n(TO)", "Inv.\nReward", "Cond. Acc.\n(CondF)"]
    r_inv = [100 * vd[k]["r2_inv_main"] for k in keys]
    r_trd = [100 * vd[k]["r2_trd_main"] for k in keys]
    r_dia = [100 * vd[k]["r2_unique_diag_ambush"] for k in keys]
    r_res = [100 * vd[k]["r2_residual_offdiag_interaction"] for k in keys]

    x = np.arange(len(keys))
    b1 = np.array(r_inv)
    b2 = b1 + np.array(r_trd)
    b3 = b2 + np.array(r_dia)
    ax2.bar(x, r_inv, width=0.58, color=COLORS["purple"], label="Investigator")
    ax2.bar(x, r_trd, bottom=b1, width=0.58, color=COLORS["cyan"], label="Trader group")
    ax2.bar(x, r_dia, bottom=b2, width=0.58, color=COLORS["pink_dark"], label="Original pairing")
    ax2.bar(x, r_res, bottom=b3, width=0.58, color=COLORS["grid"], edgecolor=COLORS["spine"], lw=0.5, label="Residual")

    for i in range(len(keys)):
        if r_dia[i] > 3:
            ax2.text(i, b2[i] + r_dia[i] / 2, f"{rounded(r_dia[i], 1)}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(klbls)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Share of 10x10 matrix variance (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5)
    ax2.set_title("Orthogonal Variance Decomposition", pad=36)
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig06_crossplay_diag_vs_offdiag_and_vardecomp")


def fig07_metagame_alpharank_and_seed_pca(s2_json, clus_df):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    ax = axes[0]
    ar = s2_json["alpharank"]
    alphas = ["zerosum_F_alpha_1", "zerosum_F_alpha_10", "zerosum_F_alpha_50", "zerosum_F_alpha_200"]
    albls = [r"$\alpha$=1", r"$\alpha$=10", r"$\alpha$=50", r"$\alpha$=200"]
    x = np.arange(len(SEEDS))
    w = 0.2
    cols_a = [COLORS["grid"], COLORS["violet"], COLORS["purple"], COLORS["purple_dark"]]
    for k, (ak, al, col) in enumerate(zip(alphas, albls, cols_a)):
        inv_m = [100 * ar[ak]["inv_mass"][str(s)] for s in SEEDS]
        ax.bar(x + (k - 1.5) * w, inv_m, width=w, color=col, edgecolor=COLORS["ink"], lw=0.4, label=f"Inv {al}")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in SEEDS], fontsize=7.6)
    style_axis(ax, xlabel="Seed")
    ax.set_ylabel(r"$\alpha$-Rank stationary mass (%)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4)
    ax.set_title(r"Two-Population $\alpha$-Rank (Investigator Mass)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    var_exp = s2_json["pca_var_explained_top3"]
    sc = ax2.scatter(
        clus_df["pc1"], clus_df["pc2"],
        c=100 * clus_df["frd_conceal"], cmap=CMAP_SEQ_WARM,
        s=100 * (clus_df["self_F"] - 0.62) * 8.0,
        edgecolors=COLORS["ink"], lw=1.0, zorder=4,
    )
    offsets = {
        101: (8, -4),
        104: (8, -10),
        71: (8, 5),
        134: (-44, -14),
        74: (8, -12),
        77: (8, -5),
        131: (8, 4),
        149: (8, 2),
        107: (8, 2),
        137: (-46, 8),
    }
    for _, r in clus_df.iterrows():
        sd = int(r["seed"])
        dx, dy = offsets.get(sd, (6, 4))
        ax2.annotate(
            f"s{sd}\n({rounded(100*r['self_F'], 1)}%)",
            xy=(r["pc1"], r["pc2"]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, color=COLORS["ink"], fontweight="bold" if sd == 137 else "normal",
        )
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Fraudster CONCEAL (%)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    style_axis(ax2, xlabel=f"Behavioral PC1 ({rounded(100*var_exp[0], 1)}% var)")
    ax2.set_ylabel(f"Behavioral PC2 ({rounded(100*var_exp[1], 1)}% var)")
    ax2.set_xlim(-3.2, 8.3)
    ax2.set_ylim(-5.2, 3.9)
    ax2.set_title("10-Seed Behavioral Space (Size = Self-Play Catch)")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig07_metagame_alpharank_and_seed_pca")


def fig08_red_queen_6x6_heatmaps(m5_F, m5_TO, m5_C):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    ck_labels = [budget_tick(c, 0) for c in m5_F.index]
    panels = [
        (axes[0], 100 * m5_F.to_numpy(), CMAP_SEQ, 60, 79, "a", "6x6 Catch Rate: Inv@t vs Trd@t' (%)"),
        (axes[1], 100 * m5_TO.to_numpy(), CMAP_SEQ_WARM, 14.5, 20.0, "b", "6x6 Timeout Rate: Inv@t vs Trd@t' (%)"),
        (axes[2], 100 * m5_C.to_numpy(), CMAP_SEQ, 74, 93.5, "c", "6x6 Cond. Accuracy: Inv@t vs Trd@t' (%)"),
    ]
    for ax, mat, cmap, vmin, vmax, plbl, title in panels:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        n = mat.shape[0]
        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                norm_v = (val - vmin) / (vmax - vmin)
                txt_col = "white" if norm_v > 0.68 else COLORS["ink"]
                ax.text(j, i, f"{rounded(val, 1)}", ha="center", va="center", fontsize=7.6, color=txt_col,
                        fontweight="bold" if i == j else "normal")
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=COLORS["ink"], lw=1.4))
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(ck_labels)
        ax.set_yticklabels(ck_labels)
        ax.set_xlabel("Trader checkpoint t'")
        ax.set_ylabel("Investigator checkpoint t")
        ax.set_title(title, fontsize=9.0)
        add_panel_label(ax, plbl)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7.4)

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig08_red_queen_6x6_heatmaps")


def fig09_red_queen_profiles_and_contrasts(s5_df, s5_json):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ckpts = sorted(s5_df["trd_ckpt"].unique())

    ax = axes[0]
    for inv_t, col, mk in [(100000, COLORS["cyan"], "o"), (250000, COLORS["purple"], "^"), (500000, COLORS["pink"], "D")]:
        means, cis = [], []
        for trd_t in ckpts:
            vals = 100 * s5_df[(s5_df["inv_ckpt"] == inv_t) & (s5_df["trd_ckpt"] == trd_t)].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
            m, ci, _ = mean_t_ci(vals)
            means.append(m)
            cis.append(ci)
        means, cis = np.array(means), np.array(cis)
        ax.plot(ckpts, means, color=col, marker=mk, lw=1.8, ms=5.2, label=f"Inv@{budget_tick(inv_t,0)} vs Trd@t'")
        ax.fill_between(ckpts, means - cis, means + cis, color=col, alpha=0.14, lw=0)
        i_match = ckpts.index(inv_t)
        ax.scatter([inv_t], [means[i_match]], s=90, facecolors="none", edgecolors=COLORS["ink"], lw=1.6, zorder=6)

    style_axis(ax, budgets=ckpts, xlabel="Trader checkpoint t' (log scale)")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(68, 82)
    ax.legend(loc="lower left", fontsize=7.8)
    ax.set_title("Detection by Trader Checkpoint (Matches Circled)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    c_specs = [
        ("Forward skill\n(Inv500-Inv10 vs Trd10)", "forward_inv_skill_vs_10k_trd (Inv500 - Inv10)", COLORS["cyan_dark"]),
        ("Same-step gain\n(Diag 500k - 10k)", "same_step_diag_gain_10k_to_500k", COLORS["cyan"]),
        ("Forward skill\n(Inv500-Inv10 vs Trd500)", "forward_inv_skill_vs_500k_trd (Inv500 - Inv10)", COLORS["purple"]),
        ("Late Inv250\n(Trd500 - Trd250)", "late_red_queen_250k_to_500k_on_Inv250", COLORS["sage"]),
        ("Inv500 TO shift\n(Trd500 - Trd10)", "red_queen_TO_shift_10k_to_500k_on_Inv500", COLORS["amber"]),
        ("Late Red Queen\n(Inv500: Trd500-Trd250)", "late_red_queen_250k_to_500k_on_Inv500", COLORS["pink_dark"]),
    ]
    y = np.arange(len(c_specs))
    for idx, (lbl, key, col) in enumerate(c_specs):
        rec = s5_json[key]
        m, ci = 100 * rec["mean_diff"], 100 * rec["ci95"]
        ax2.errorbar(m, idx, xerr=ci, fmt="o", color=col, ecolor=COLORS["ink"], ms=6, elinewidth=1.4, capsize=3)
        ax2.text(m + (ci + 0.6 if m >= 0 else -ci - 0.6), idx, f"{rounded(m, signed=True)} pp",
                 ha="left" if m >= 0 else "right", va="center", fontsize=7.3, fontweight="bold", color=COLORS["ink"])
    ax2.axvline(0, color=COLORS["ink"], lw=0.9, ls="--")
    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in c_specs], fontsize=7.5)
    style_axis(ax2, xlabel="Paired difference (pp, 95% t-CI)")
    ax2.set_xlim(-12.8, 25.8)
    ax2.set_title("Paired Historical Contrasts")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig09_red_queen_profiles_and_contrasts")


def fig10_timeout_forensics_transitions(s6_df, t_j_to, t_j_dec, t_f_to):
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
    mats = [
        (axes[0], t_j_to, "a", "Joint Self: TIMEOUT\n" + r"$P(a_{t+1} \mid a_t)$"),
        (axes[1], t_j_dec, "b", "Joint Self: DECISIVE\n" + r"$P(a_{t+1} \mid a_t)$"),
        (axes[2], t_f_to, "c", "Fresh BR: TIMEOUT\n" + r"$P(a_{t+1} \mid a_t)$"),
    ]
    row_fams = ["OBS", "FOC", "ACC"]
    col_fams = ["OBS", "FOC", "ACC", "VOTE"]
    for ax, df_m, plbl, title in mats:
        mat = 100 * df_m.to_numpy(dtype=float)[:3, :]
        ax.imshow(mat, cmap=CMAP_SEQ_WARM, vmin=0, vmax=90, aspect="auto")
        for i in range(3):
            for j in range(4):
                val = mat[i, j]
                txt_col = "white" if val > 52 else COLORS["ink"]
                ax.text(j, i, f"{rounded(val, 1)}%", ha="center", va="center", fontsize=7.5, color=txt_col,
                        fontweight="bold" if val > 40 else "normal")
        ax.set_xticks(range(4))
        ax.set_yticks(range(3))
        ax.set_xticklabels(col_fams, fontsize=7.6)
        ax.set_yticklabels(row_fams, fontsize=7.6)
        ax.set_xlabel("Next action")
        ax.set_ylabel("Current action")
        ax.set_title(title, fontsize=8.8)
        add_panel_label(ax, plbl)

    ax4 = axes[3]
    intact = s6_df[s6_df["lesion"] == "intact"]
    tags = ["fresh_br", "joint_xplay_partner", "joint_self"]
    tlbls = ["Fresh BR\n(new_04)", "Joint\nX-Play", "Joint\nSelf-Play"]
    x = np.arange(3)
    acc_m = [intact[intact["agent_tag"] == t]["to_mean_acc"].mean() for t in tags]
    obs_m = [intact[intact["agent_tag"] == t]["to_mean_obs"].mean() for t in tags]
    ax4.bar(x, acc_m, width=0.52, color=COLORS["pink"], label="ACCUSE steps")
    ax4.bar(x, obs_m, bottom=acc_m, width=0.52, color=COLORS["cyan"], label="OBSERVE steps")
    for i in range(3):
        ax4.text(i, acc_m[i] / 2, f"{rounded(acc_m[i])}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax4.text(i, acc_m[i] + obs_m[i] / 2, f"{rounded(obs_m[i])}", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(tlbls, fontsize=7.8)
    style_axis(ax4, show_xlabel=False)
    ax4.set_ylabel("Budget steps in timeout episodes")
    ax4.set_ylim(0, 11.6)
    ax4.legend(loc="upper center", ncol=2, fontsize=7.4)
    ax4.set_title("Paid Actions per Timeout\nAccusations and Observations", fontsize=8.8)
    add_panel_label(ax4, "d")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig10_timeout_forensics_transitions")


def fig11_causal_channel_lesions(s6_deltas):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    lesions = ["lesion_curr_market", "lesion_inspections", "lesion_focus_bit", "lesion_social"]
    llbls = ["Current Market\nBins", "Inspection\nMemory", "Focus\nTarget", "Last Reply\n(Kind, Target)"]
    x = np.arange(len(lesions))
    w = 0.36

    ax = axes[0]
    for offset, tag, lbl, col in [(-w / 2, "fresh_br", "Fresh BR (new_04)", COLORS["purple"]),
                                   (+w / 2, "joint_self", "Joint Self (new_03)", COLORS["pink"])]:
        vals, cis = [], []
        for les in lesions:
            r = s6_deltas[(s6_deltas["agent_tag"] == tag) & (s6_deltas["lesion"] == les) & (s6_deltas["metric"] == "fraudster_catch_rate")].iloc[0]
            vals.append(100 * r["mean_delta"])
            cis.append(100 * 2.262157 * r["sd_delta"] / np.sqrt(10))
        ax.bar(x + offset, vals, width=w, color=col, alpha=0.84, edgecolor=COLORS["ink"], lw=0.6, label=lbl)
        ax.errorbar(x + offset, vals, yerr=cis, fmt="none", ecolor=COLORS["ink"], elinewidth=1.2, capsize=2.8)
        for i, (v, ci) in enumerate(zip(vals, cis)):
            if v < -25.0:
                ax.text(x[i] + offset, v * 0.45, f"{rounded(v, 1, signed=True)}", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white")
            else:
                ax.text(x[i] + offset, v - ci - 1.6, f"{rounded(v, 1, signed=True)}", ha="center", va="top", fontsize=7.2, fontweight="bold", color=COLORS["ink"])

    ax.axhline(0, color=COLORS["ink"], lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(llbls, fontsize=7.7)
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Delta Fraudster catch rate (pp)")
    ax.set_ylim(-70, 6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 0.05), fontsize=7.8)
    ax.set_title("Detection After Removing Features (500k)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    for offset, tag, lbl, col in [(-w / 2, "fresh_br", "Fresh BR", COLORS["purple"]),
                                   (+w / 2, "joint_self", "Joint Self", COLORS["pink"])]:
        vals = []
        for les in lesions:
            r = s6_deltas[(s6_deltas["agent_tag"] == tag) & (s6_deltas["lesion"] == les) & (s6_deltas["metric"] == "unseen_step_rate_all")].iloc[0]
            vals.append(100 * r["mean_delta"])
        ax2.bar(x + offset, vals, width=w, color=col, alpha=0.78, edgecolor=COLORS["ink"], lw=0.6, label=lbl)
        for i, v in enumerate(vals):
            ax2.text(x[i] + offset, max(v, 0) + 1.8, rounded(v, 2, signed=True), ha="center", va="bottom", fontsize=7.0, color=COLORS["ink"])

    ax2.axhline(0, color=COLORS["ink"], lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Current\nMarket", "Inspection\nMemory", "Focus\nTarget", "Last\nReply"], fontsize=7.7)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Change in lookup miss rate (pp)")
    ax2.set_ylim(-5, 98)
    ax2.set_title("Lookup Misses After Removing Features")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig11_causal_channel_lesions")


def fig12_coadaptive_ambush_and_new12(d3, d4, d12):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    j500 = d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS]
    f500 = d4[d4["checkpoint"] == 500000].set_index("seed").loc[SEEDS]
    d12_s = d12.set_index("seed").loc[SEEDS]

    ax = axes[0]
    shift_specs = [
        ("Accusations\n(count)", "mean_accusations", 1.0, COLORS["pink_dark"]),
        ("Observations\n(count)", "mean_observations", 1.0, COLORS["cyan_dark"]),
        ("Focuses\n(count)", "mean_focuses", 1.0, COLORS["purple"]),
        ("CONCEAL\n(10 pp units)", "mrk_FRAUDSTER_CONCEAL", 10.0, COLORS["amber"]),
        ("Market MI\n(0.01 bit units)", "mi_role_market_bin_bits", 100.0, COLORS["sage"]),
    ]
    y = np.arange(len(shift_specs))
    for i, (lbl, col_name, scale, col) in enumerate(shift_specs):
        diff = scale * (f500[col_name].to_numpy() - j500[col_name].to_numpy())
        m, ci, _ = mean_t_ci(diff)
        ax.barh(i, m, height=0.55, color=col, alpha=0.45, edgecolor=col, lw=1.1)
        ax.errorbar(m, i, xerr=ci, fmt="o", color=col, ecolor=COLORS["ink"], ms=4.5, elinewidth=1.2, capsize=3)
        ax.text(m + (ci + 0.18 if m >= 0 else -ci - 0.18), i, f"{rounded(m, signed=True)}",
                ha="left" if m >= 0 else "right", va="center", fontsize=7.5, fontweight="bold", color=COLORS["ink"])
    ax.axvline(0, color=COLORS["ink"], lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in shift_specs], fontsize=7.6)
    style_axis(ax, xlabel="Paired shift: Fresh BR minus Joint (scaled)")
    ax.set_xlim(-5.2, 7.3)
    ax.set_title("Behavioural Differences at 500k")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    on_f = 100 * d12_s["foc_on_F"].to_numpy()
    off_f = 100 * d12_s["foc_off_F"].to_numpy()
    for i in range(len(SEEDS)):
        ax2.plot([0, 1], [off_f[i], on_f[i]], color=COLORS["purple"], alpha=0.55, lw=1.1, marker="o", ms=4)
    m0, c0, _ = mean_t_ci(off_f)
    m1, c1, _ = mean_t_ci(on_f)
    ax2.errorbar([0, 1], [m0, m1], yerr=[c0, c1], fmt="D-", color=COLORS["pink_dark"], ecolor=COLORS["ink"], lw=2.0, ms=6.5, capsize=3.5, zorder=6)
    ax2.text(0.05, 0.94, "+4.86 pp (10/10 seeds, p=9.3e-5)", transform=ax2.transAxes,
             ha="left", va="top", fontsize=7.6, fontweight="bold", color=COLORS["ink"],
             bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["bg_soft"], edgecolor=COLORS["grid"]))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["FOCUS Disabled\n(Counterfactual)", "FOCUS Enabled\n(Intact)"])
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Fraudster catch rate (%)")
    ax2.set_ylim(60, 87.5)
    ax2.set_title("Counterfactual Value of FOCUS (new_12)")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    sx = 100 * d12_s["frd_stealth_shift_CONCEAL"].to_numpy()
    sy = d12_s["frd_js_acc_vs_unacc_mrk"].to_numpy()
    ax3.axvline(0, color=COLORS["baseline"], ls="--", lw=1.0)
    ax3.scatter(sx, sy, color=COLORS["cyan_dark"], s=52, edgecolors="white", lw=0.6, zorder=4)
    c_offsets = {
        149: (6, -3),
        71: (-18, 5),
        104: (-17, -9),
        74: (-22, -6),
        134: (6, 3),
        107: (6, 2),
        131: (6, 3),
        101: (6, 1),
        137: (-28, 5),
        77: (-22, 6),
    }
    for sd, xv, yv in zip(SEEDS, sx, sy):
        dx, dy = c_offsets.get(sd, (5, 3))
        ax3.annotate(f"s{sd}", xy=(xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=COLORS["ink"])
    style_axis(ax3, xlabel="Signed CONCEAL shift when accused (pp)")
    ax3.set_ylabel("Unsigned market JS(accused || unaccused) (bits)")
    ax3.set_xlim(min(-4.0, float(np.min(sx)) - 5.0), float(np.max(sx)) + 8.0)
    ax3.set_ylim(-0.012, max(0.22, float(np.max(sy)) * 1.15))
    ax3.set_title("Fraudster Stealth Shift Under Accusation")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig12_coadaptive_ambush_and_new12")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serif", action="store_true", help="Use STIX/CM academic serif fonts instead of Inter")
    args = parser.parse_args()

    setup_plot_style(output_root=ROOT / "manuscript", use_serif=args.serif)
    print(f"Generating Figures 01-12 into {OUT_DIR} (serif={args.serif})...")

    d1 = pd.read_csv(RUNS / "new_01_frozen_q/new_01_frozen_q_per_seed.csv")
    d2 = pd.read_csv(RUNS / "new_02_frozen_mc/new_02_frozen_mc_per_seed.csv")
    d3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    d4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    d5 = pd.read_csv(RUNS / "new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv")
    d6 = pd.read_csv(RUNS / "new_06_win_register_off/new_06_win_register_off_per_seed.csv")
    d7 = pd.read_csv(RUNS / "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv")
    d10 = pd.read_csv(RUNS / "new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv")
    d12 = pd.read_csv(RUNS / "new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv")

    s2_json = json.loads((DEEP / "study_02_metagame_crossplay.json").read_text())
    resid_df = pd.read_csv(DEEP / "study_02_residual_matrix_F.csv", index_col=0)
    clus_df = pd.read_csv(DEEP / "study_02_seed_clusters.csv")

    s4_df = pd.read_csv(DEEP / "study_04_quantized_bayes_per_seed.csv")
    s4_json = json.loads((DEEP / "study_04_error_decomposition.json").read_text())

    s5_df = pd.read_csv(DEEP / "study_05_red_queen_pairs.csv")
    s5_json = json.loads((DEEP / "study_05_red_queen_summary.json").read_text())
    m5_F = pd.read_csv(DEEP / "study_05_matrix_F.csv", index_col=0)
    m5_TO = pd.read_csv(DEEP / "study_05_matrix_TO.csv", index_col=0)
    m5_C = pd.read_csv(DEEP / "study_05_matrix_CondF.csv", index_col=0)

    s6_df = pd.read_csv(DEEP / "study_06_forensics_and_lesions.csv")
    s6_deltas = pd.read_csv(DEEP / "study_06_lesion_deltas.csv")
    t_j_to = pd.read_csv(DEEP / "study_06_trans_joint_self_to.csv", index_col=0)
    t_j_dec = pd.read_csv(DEEP / "study_06_trans_joint_self_dec.csv", index_col=0)
    t_f_to = pd.read_csv(DEEP / "study_06_trans_fresh_br_to.csv", index_col=0)

    fig01_learning_curves_500k(d1, d2, d3, d4, d10)
    fig02_exploitability_staircase_raincloud(d1, d3, d4, d5, d10, s4_df)
    fig03_fourway_error_waterfall(s4_df, s4_json, d3, d4)
    fig04_outcome_composition_stacked(d1, d2, d3, d4, d6, d7, d10)
    fig05_crossplay_10x10_heatmaps(d5, resid_df)
    fig06_crossplay_diag_vs_offdiag_and_vardecomp(d5, s2_json)
    fig07_metagame_alpharank_and_seed_pca(s2_json, clus_df)
    fig08_red_queen_6x6_heatmaps(m5_F, m5_TO, m5_C)
    fig09_red_queen_profiles_and_contrasts(s5_df, s5_json)
    fig10_timeout_forensics_transitions(s6_df, t_j_to, t_j_dec, t_f_to)
    fig11_causal_channel_lesions(s6_deltas)
    fig12_coadaptive_ambush_and_new12(d3, d4, d12)
    print("Part 1 complete (12/12 figures).")


if __name__ == "__main__":
    main()
