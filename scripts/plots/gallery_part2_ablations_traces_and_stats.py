#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.plots.paper_style import (
    COLORS, CMAP_SEQ, CMAP_SEQ_WARM,
    setup_plot_style, style_axis, add_panel_label,
    mean_t_ci, rounded, save_dual,
)

RUNS = ROOT / "results" / "new_runs"
DEEP = ROOT / "results" / "deep_studies"
OUT_DIR = ROOT / "manuscript" / "figures" / "diagnostics"
SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]


def fig13_ablations_forest_7x4(d11, d9, s1_df):
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.6), sharey=True)
    ou100 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS]

    abls = [
        ("fraud_greedy_scale_2", "Fraud Greedy (scale=2)"),
        ("inv_rew_step_cost_020", "Step Cost (-0.20/tick)"),
        ("inv_rew_aggressive_low_pen", "Aggressive Low Pen."),
        ("oracle_targets_true", "Oracle Trickster Targets"),
        ("focus_cost_1", "Focus Cost = 1"),
        ("inv_rew_asymmetric_high_risk", "Asymmetric High Risk"),
        ("fraud_stealth_scale_0", "Fraud Stealth (scale=0)"),
    ]
    metrics = [
        ("fraudster_catch_rate", "F", "Delta Catch Rate (pp)", 100.0, COLORS["purple"]),
        ("timeout_rate", "TO", "Delta Timeout Rate (pp)", 100.0, COLORS["pink"]),
        ("mean_focuses", "Focuses", "Delta Mean Focuses", 1.0, COLORS["cyan_dark"]),
        ("mi_role_market_bin_bits", "MI_Mrk", "Delta Market MI (bits)", 1.0, COLORS["sage"]),
    ]

    y = np.arange(len(abls))
    for ax, (col, short, xlabel, scale, col_c), plbl in zip(axes, metrics, ["a", "b", "c", "d"]):
        ax.axvline(0, color=COLORS["ink"], lw=0.9, ls="--")
        for i, (akey, _) in enumerate(abls):
            sub = d11[d11["ablation"] == akey].set_index("seed").loc[SEEDS]
            diff = scale * (sub[col].to_numpy() - ou100[col].to_numpy())
            m, ci, _ = mean_t_ci(diff)
            c_row = s1_df[s1_df["contrast"] == f"{akey}__vs_OU100k__{short}"]
            sig56 = bool(len(c_row) and c_row["p_holm_global_new11"].iloc[0] < 0.05)
            mk = "D" if sig56 else "o"
            m_col = col_c if sig56 else COLORS["baseline"]
            ax.scatter(diff, np.full(len(diff), i), color=m_col, alpha=0.35, s=16, zorder=2)
            ax.errorbar(m, i, xerr=ci, fmt=mk, color=m_col, ecolor=COLORS["ink"], ms=6, elinewidth=1.4, capsize=2.8, zorder=5)
            if sig56:
                ax.text(m, i + 0.28, "*", ha="center", va="bottom", fontsize=10, fontweight="bold", color=COLORS["ink"])
        style_axis(ax, xlabel=xlabel)
        ax.set_yticks(y)
        ax.set_yticklabels([a[1] for a in abls], fontsize=8.0)
        add_panel_label(ax, plbl)

    fig.suptitle("7 Mechanics & Reward Ablations Paired vs OU@100k (Diamond/* = Survives 56-Way Holm p<0.05)",
                 fontsize=9.8, fontweight="bold", color=COLORS["ink"], y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_dual(fig, OUT_DIR, "fig13_ablations_forest_7x4")


def fig14_profit_vs_stealth_phase_curve(d11, d9):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    s0 = d11[d11["ablation"] == "fraud_stealth_scale_0"].set_index("seed").loc[SEEDS]
    s1 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS]
    s2 = d11[d11["ablation"] == "fraud_greedy_scale_2"].set_index("seed").loc[SEEDS]
    xs = [0, 1, 2]
    dfs = [s0, s1, s2]

    def plot_metric(ax, col, scale, color, label, mk="o"):
        ms, cis = [], []
        for df in dfs:
            m, ci, _ = mean_t_ci(scale * df[col].to_numpy())
            ms.append(m)
            cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax.plot(xs, ms, color=color, marker=mk, lw=2.0, ms=6, label=label)
        ax.fill_between(xs, ms - cis, ms + cis, color=color, alpha=0.16, lw=0)

    ax = axes[0]
    plot_metric(ax, "mrk_FRAUDSTER_CONCEAL", 100.0, COLORS["pink_dark"], "Fraudster CONCEAL (%)", "o")
    plot_metric(ax, "mrk_FRAUDSTER_SIGNAL", 100.0, COLORS["cyan_dark"], "Fraudster SIGNAL (%)", "s")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0 (Stealth)", "1 (Canonical)", "2 (Greedy)"])
    style_axis(ax, xlabel="Fraudster profit scale")
    ax.set_ylabel("Fraudster market action (%)")
    ax.legend(loc="best", fontsize=7.8)
    ax.set_title("Fraudster Market Actions")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    plot_metric(ax2, "mi_role_market_bin_bits", 1.0, COLORS["purple"], "Market MI I(Role; Bin)", "D")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0 (Stealth)", "1 (Canonical)", "2 (Greedy)"])
    style_axis(ax2, xlabel="Fraudster profit scale")
    ax2.set_ylabel("Mutual information (bits)")
    ax2.set_title("Role Information in Market Bins")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    plot_metric(ax3, "fraudster_catch_rate", 100.0, COLORS["cyan"], "Catch Rate F (%)", "o")
    plot_metric(ax3, "conditional_fraudster_rate", 100.0, COLORS["purple"], "Cond. Acc. CondF (%)", "^")
    plot_metric(ax3, "timeout_rate", 100.0, COLORS["pink"], "Timeout Rate TO (%)", "s")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["0 (Stealth)", "1 (Canonical)", "2 (Greedy)"])
    style_axis(ax3, xlabel="Fraudster profit scale")
    ax3.set_ylabel("Outcome rate (%)")
    ax3.legend(loc="center right", fontsize=7.6)
    ax3.set_title("Monotone Detection & Timeout Response")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig14_profit_vs_stealth_phase_curve")


def fig15_reward_shaping_pareto(d11, d9):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ou100 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS]
    regimes = [
        ("Canonical OU@100k", ou100, COLORS["ink"], "o"),
        ("Asymmetric High Risk", d11[d11["ablation"] == "inv_rew_asymmetric_high_risk"].set_index("seed").loc[SEEDS], COLORS["purple"], "s"),
        ("Aggressive Low Pen.", d11[d11["ablation"] == "inv_rew_aggressive_low_pen"].set_index("seed").loc[SEEDS], COLORS["cyan"], "^"),
        ("Step Cost (-0.20)", d11[d11["ablation"] == "inv_rew_step_cost_020"].set_index("seed").loc[SEEDS], COLORS["pink"], "D"),
        ("Focus Cost = 1", d11[d11["ablation"] == "focus_cost_1"].set_index("seed").loc[SEEDS], COLORS["amber"], "P"),
    ]

    for ax, xcol, ycol, xscl, yscl, xlbl, ylbl, plbl, title in [
        (axes[0], "timeout_rate", "conditional_fraudster_rate", 100.0, 100.0,
         "Timeout rate (%)", "Conditional accuracy CondF (%)", "a", "Timeouts and Accuracy Among Votes"),
        (axes[1], "mean_focuses", "fraudster_catch_rate", 1.0, 100.0,
         "Mean FOCUS actions per episode", "Fraudster catch rate (%)", "b", "FOCUS Use and Detection"),
    ]:
        for name, df, col, mk in regimes:
            xv = xscl * df[xcol].to_numpy()
            yv = yscl * df[ycol].to_numpy()
            xm, xci, _ = mean_t_ci(xv)
            ym, yci, _ = mean_t_ci(yv)
            ax.scatter(xv, yv, color=col, alpha=0.28, s=20, marker=mk)
            ax.errorbar(xm, ym, xerr=xci, yerr=yci, fmt=mk, color=col, ecolor=col, ms=7.5, elinewidth=1.5, capsize=3, label=name, zorder=5)
        style_axis(ax, xlabel=xlbl)
        ax.set_ylabel(ylbl)
        ax.legend(loc="best", fontsize=7.5)
        ax.set_title(title)
        add_panel_label(ax, plbl)

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig15_reward_shaping_pareto")


def fig16_winregister_and_fixed_alpha_controls(d3, d6, d7):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    ckpts = [10000, 25000, 50000, 100000, 250000, 500000]

    ax = axes[0]
    for df, lbl, col, ls, mk in [
        (d3, "Register on, adaptive step (new_03)", COLORS["purple"], "-", "o"),
        (d6, "Register off, base rewards (new_06)", COLORS["cyan"], "--", "s"),
        (d7, "Fixed alpha=0.10 (new_07)", COLORS["pink"], "-.", "^"),
    ]:
        ms, cis = [], []
        for ck in ckpts:
            m, ci, _ = mean_t_ci(100 * df[df["checkpoint"] == ck].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy())
            ms.append(m)
            cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax.plot(ckpts, ms, color=col, ls=ls, marker=mk, lw=1.8, ms=4.8, label=lbl)
        ax.fill_between(ckpts, ms - cis, ms + cis, color=col, alpha=0.13, lw=0)
    style_axis(ax, budgets=ckpts, xlabel="Training episodes (log scale)")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(54, 82)
    ax.legend(loc="lower right", fontsize=7.4)
    ax.set_title("Structural Controls Over 500k Episodes")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    j25 = 100 * d3[d3["checkpoint"] == 25000].set_index("seed").loc[SEEDS, "conditional_fraudster_rate"].to_numpy()
    o25 = 100 * d6[d6["checkpoint"] == 25000].set_index("seed").loc[SEEDS, "conditional_fraudster_rate"].to_numpy()
    j500 = 100 * d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "conditional_fraudster_rate"].to_numpy()
    o500 = 100 * d6[d6["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "conditional_fraudster_rate"].to_numpy()
    for i, (lbl, diff, col) in enumerate([
        ("25k CondF\n(OFF - ON)", o25 - j25, COLORS["pink"]),
        ("500k CondF\n(OFF - ON)", o500 - j500, COLORS["cyan"]),
    ]):
        m, ci, _ = mean_t_ci(diff)
        ax2.bar(i, m, width=0.48, color=col, alpha=0.35, edgecolor=col, lw=1.2)
        ax2.scatter(np.full(10, i) + np.linspace(-0.1, 0.1, 10), diff, color=col, s=24, zorder=4, edgecolors="white", lw=0.4)
        ax2.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.4, capsize=3)
        ax2.text(i, m - ci - 0.9 if m < 0 else m + ci + 0.6, f"{rounded(m, signed=True)} pp", ha="center", fontsize=8, fontweight="bold", color=COLORS["ink"])
    ax2.axhline(0, color=COLORS["ink"], lw=0.9)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["25k CondF\n(OFF - ON)", "500k CondF\n(OFF - ON)"])
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Paired difference (pp)")
    ax2.set_ylim(-12, 5)
    ax2.set_title("Accuracy Among Votes at 25k and 500k")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    tr_on = d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "trick_rew"].to_numpy()
    tr_off = d6[d6["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "trick_rew"].to_numpy()
    for i, (values, color) in enumerate([(tr_on, COLORS["purple"]), (tr_off, COLORS["cyan_dark"])]):
        m, ci, _ = mean_t_ci(values)
        ax3.scatter(i + np.linspace(-0.13, 0.13, len(values)), values, color=color, s=23, alpha=0.8)
        ax3.errorbar(i, m, yerr=ci, fmt="D", color=COLORS["ink"], ms=5, capsize=3)
        ax3.text(i, max(values) + 0.19, rounded(m, 3, signed=True), ha="center", fontsize=8, fontweight="bold")
    ax3.axhline(0, color=COLORS["baseline"], ls="--", lw=0.9)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Register on\nCommitment payoffs", "Register off\nBase payoffs"])
    ax3.set_xlim(-0.45, 1.45)
    ax3.set_ylim(-2.8, 2.05)
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Trickster mean episode reward")
    ax3.set_title("Trickster Rewards Under Different Payoff Rules")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig16_winregister_and_fixed_alpha_controls")


def fig17_alpha_and_winregister_traces(register, first_commits):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))

    ax = axes[0]
    smoothed_all = []
    eps_ref = None
    win = 25
    for sd in SEEDS:
        df_tr = register[register["seed"] == sd]
        ep_k = df_tr["episode"].to_numpy(dtype=float) / 1000.0
        sm = df_tr["inv_alpha"].rolling(win, min_periods=1, center=True).mean().to_numpy(dtype=float)
        ax.plot(ep_k, sm, color=COLORS["purple"], alpha=0.22, lw=0.8)
        if eps_ref is None or len(sm) == len(eps_ref):
            eps_ref = ep_k
            smoothed_all.append(sm)
    mat_sm = np.vstack(smoothed_all)
    mean_sm = mat_sm.mean(axis=0)
    q25_sm = np.percentile(mat_sm, 25, axis=0)
    q75_sm = np.percentile(mat_sm, 75, axis=0)
    ax.fill_between(eps_ref, q25_sm, q75_sm, color=COLORS["purple"], alpha=0.22, lw=0, label="10-seed IQR (rolling)")
    ax.plot(eps_ref, mean_sm, color=COLORS["purple_dark"], lw=1.8, label="10-seed rolling mean")
    at_min = np.isclose(register["inv_alpha"], 0.03).mean()
    at_max = np.isclose(register["inv_alpha"], 0.12).mean()
    ax.axhline(0.03, color=COLORS["cyan_dark"], ls="--", lw=1.0, label=f"Floor 0.03 ({at_min:.1%} of samples)")
    ax.axhline(0.12, color=COLORS["pink_dark"], ls="--", lw=1.0, label=f"Ceiling 0.12 ({at_max:.1%} of samples)")

    ex = register[register["seed"] == 71]
    tail = ex.iloc[-30:]
    axins = ax.inset_axes([0.50, 0.56, 0.47, 0.34])
    axins.step(tail["episode"] / 1000.0, tail["inv_alpha"], where="mid", color=COLORS["pink_dark"], lw=1.0)
    axins.axhline(0.03, color=COLORS["cyan_dark"], ls=":", lw=0.7)
    axins.axhline(0.12, color=COLORS["pink_dark"], ls=":", lw=0.7)
    axins.set_ylim(0.02, 0.13)
    axins.set_title("Raw s71 (last 30 pts)", fontsize=6.6, pad=2, color=COLORS["ink"])
    axins.tick_params(labelsize=6.2, length=2)
    axins.spines["top"].set_visible(False)
    axins.spines["right"].set_visible(False)

    style_axis(ax, xlabel="Training episodes (thousands)")
    ax.set_ylabel(r"Investigator learning rate $\alpha$")
    ax.set_ylim(0.018, 0.145)
    ax.legend(loc="lower left", fontsize=6.9, ncol=1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    ax.set_title("Adaptive Investigator Step Size (new_03)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    all_probs = []
    eps_ref2 = None
    for sd in SEEDS:
        df_tr = register[register["seed"] == sd]
        ep_k = df_tr["episode"].to_numpy(dtype=float) / 1000.0
        pr = df_tr["wr_pred_prob"].to_numpy(dtype=float)
        ax2.plot(ep_k, pr, color=COLORS["cyan"], alpha=0.28, lw=0.9)
        if eps_ref2 is None or len(pr) == len(eps_ref2):
            eps_ref2 = ep_k
            all_probs.append(pr)
    if all_probs:
        mat_p = np.vstack(all_probs)
        ax2.plot(eps_ref2, mat_p.mean(axis=0), color=COLORS["purple_dark"], lw=2.0, label="10-seed mean confidence")
    ax2.axhline(0.60, color=COLORS["pink_dark"], ls="--", lw=1.0, label="Commit threshold (0.60)")
    style_axis(ax2, xlabel="Training episodes (thousands)")
    ax2.set_ylabel("Predicted win share of leading side")
    ax2.set_ylim(0.48, 1.01)
    ax2.legend(loc="lower right", fontsize=7.5)
    ax2.set_title("Register Confidence Every 1,000 Episodes")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    fc_eps = [first_commits[str(sd)]["episode"] for sd in SEEDS]
    fc_probs = [first_commits[str(sd)]["pred_prob"] for sd in SEEDS]
    y = np.arange(len(SEEDS))
    ax3.scatter(fc_eps, y, color=COLORS["purple"], s=28, edgecolors=COLORS["ink"], lw=0.6, zorder=3)
    ax3.axvline(2000, color=COLORS["pink_dark"], ls="--", lw=1.1, label="Minimum history (2,000)")
    for i, (ep, pr) in enumerate(zip(fc_eps, fc_probs)):
        ax3.text(ep + 18, i, f"ep {ep} (p={rounded(pr)})", va="center", ha="left", fontsize=7.0, color=COLORS["ink"])
    ax3.set_yticks(y)
    ax3.set_yticklabels([f"s{sd}" for sd in SEEDS], fontsize=7.5)
    style_axis(ax3, xlabel="Completed episodes at first eligible check")
    ax3.set_xlim(1950, 2480)
    ax3.legend(loc="lower right", fontsize=7.2)
    backed = sum(first_commits[str(sd)]["side"] == "investigator" for sd in SEEDS)
    ax3.set_title(f"First Eligible Advice ({backed}/{len(SEEDS)} for Investigator)")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig17_alpha_and_winregister_traces")


def fig18_reward_x_epsilon_grid(d8, s1_anova):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))
    pens = [0.0, -1.0, -2.0, -3.0]
    pen_lbls = ["0", "-1", "-2", "-3"]
    modes = ["fixed", "scheduled"]
    mode_lbls = ["Fixed eps", "Scheduled eps"]

    for ax, col, cmap, vmin, vmax, plbl, title in [
        (axes[0], "fraudster_catch_rate", CMAP_SEQ, 66, 75, "a", "Catch Rate F (%) [Pen x Eps]"),
        (axes[1], "timeout_rate", CMAP_SEQ_WARM, 14.5, 24.0, "b", "Timeout Rate TO (%) [Pen x Eps]"),
    ]:
        mat = np.zeros((len(pens), len(modes)))
        mat_ci = np.zeros((len(pens), len(modes)))
        for i, pen in enumerate(pens):
            for j, em in enumerate(modes):
                vals = 100 * d8[(d8["timeout_reward"] == pen) & (d8["epsilon_mode"] == em)].set_index("seed").loc[SEEDS, col].to_numpy()
                m, ci, _ = mean_t_ci(vals)
                mat[i, j] = m
                mat_ci[i, j] = ci
        if col == "timeout_rate":
            timeout_grid = mat
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(pens)):
            for j in range(len(modes)):
                val = mat[i, j]
                norm_v = (val - vmin) / (vmax - vmin)
                txt_col = "white" if norm_v > 0.68 else COLORS["ink"]
                ax.text(j, i, f"{rounded(val)}%\n+/-{rounded(mat_ci[i, j])}", ha="center", va="center",
                        fontsize=7.6, color=txt_col, fontweight="bold")
        ax.set_xticks(range(len(modes)))
        ax.set_yticks(range(len(pens)))
        ax.set_xticklabels(mode_lbls, fontsize=8.0)
        ax.set_yticklabels([f"TO = {p}" for p in pen_lbls], fontsize=8.0)
        ax.set_title(title, fontsize=9.0)
        add_panel_label(ax, plbl)
        cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.04)
        cbar.ax.tick_params(labelsize=7.2)

    ax3 = axes[2]
    x = np.arange(len(pens))
    for em, col, mk, lbl in [("fixed", COLORS["cyan_dark"], "o", "Fixed eps (TO%)"),
                             ("scheduled", COLORS["pink_dark"], "s", "Scheduled eps (TO%)")]:
        ms, cis = [], []
        for pen in pens:
            vals = 100 * d8[(d8["timeout_reward"] == pen) & (d8["epsilon_mode"] == em)].set_index("seed").loc[SEEDS, "timeout_rate"].to_numpy()
            m, ci, _ = mean_t_ci(vals)
            ms.append(m)
            cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax3.plot(x, ms, color=col, marker=mk, lw=1.8, ms=5.5, label=lbl)
        ax3.fill_between(x, ms - cis, ms + cis, color=col, alpha=0.15, lw=0)

    an_to = s1_anova["timeout_rate"]
    ax3.text(
        0.04, 0.06,
        f"RM-ANOVA (TO%):\nPen F={rounded(an_to['main_timeout_penalty']['F'])}, p={an_to['main_timeout_penalty']['p']:.3g}\n"
        f"Eps F={rounded(an_to['main_epsilon_mode']['F'])}, p={an_to['main_epsilon_mode']['p']:.3g}\n"
        f"Int F={rounded(an_to['interaction_pen_x_eps']['F'])}, p={rounded(an_to['interaction_pen_x_eps']['p'])}",
        transform=ax3.transAxes, fontsize=7.2, color=COLORS["ink"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=COLORS["bg_soft"], edgecolor=COLORS["grid"]),
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"TO={p}" for p in pen_lbls])
    style_axis(ax3, xlabel="Timeout penalty reward")
    ax3.set_ylabel("Timeout rate (%)")
    ax3.set_ylim(10, 27)
    ax3.legend(loc="upper right", fontsize=7.6)
    ax3.set_title(f"Timeouts Across All Cells ({rounded(timeout_grid.min())}–{rounded(timeout_grid.max())}%)")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig18_reward_x_epsilon_grid")


def fig19_dynamics_ablation(d9):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    ckpts = [25000, 50000, 100000]
    dyns = [("OU", COLORS["purple"], "-", "o"), ("IID", COLORS["cyan"], "--", "s"), ("STATIC", COLORS["pink"], "-.", "^")]

    ax = axes[0]
    for dyn, col, ls, mk in dyns:
        sub = d9[d9["dynamics"] == dyn]
        ms, cis = [], []
        for ck in ckpts:
            m, ci, _ = mean_t_ci(100 * sub[sub["checkpoint"] == ck].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy())
            ms.append(m)
            cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax.plot(ckpts, ms, color=col, ls=ls, marker=mk, lw=1.8, ms=5.5, label=dyn)
        ax.fill_between(ckpts, ms - cis, ms + cis, color=col, alpha=0.14, lw=0)
    style_axis(ax, budgets=ckpts, xlabel="Training episodes (log scale)")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(58, 78)
    ax.legend(loc="lower right", fontsize=8.0)
    ax.set_title("Detection Across Market Dynamics")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    for i, (dyn, col, _, _) in enumerate(dyns):
        vals = d9[(d9["dynamics"] == dyn) & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS, "mean_focuses"].to_numpy()
        m, ci, _ = mean_t_ci(vals)
        ax2.bar(i, m, width=0.52, color=col, alpha=0.35, edgecolor=col, lw=1.2)
        ax2.scatter(np.full(10, i) + np.linspace(-0.1, 0.1, 10), vals, color=col, s=24, zorder=4, edgecolors="white", lw=0.4)
        ax2.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.4, capsize=3)
        ax2.text(i, max(m + ci, max(vals)) + 0.05, f"Mean {rounded(m)}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLORS["ink"])
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["OU", "IID", "STATIC"])
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Mean FOCUS actions per episode (100k)")
    ax2.set_ylim(0, 2.0)
    ax2.set_title("FOCUS Use at 100k")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    x = np.arange(3)
    w = 0.34
    for offset, col_name, scale, lbl, col in [
        (-w / 2, "timeout_rate", 100.0, "Timeout Rate (%)", COLORS["pink"]),
        (+w / 2, "mi_role_market_bin_bits", 100.0, "Market MI (0.01 bit units)", COLORS["cyan_dark"]),
    ]:
        ms, cis = [], []
        for dyn, _, _, _ in dyns:
            vals = scale * d9[(d9["dynamics"] == dyn) & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS, col_name].to_numpy()
            m, ci, _ = mean_t_ci(vals)
            ms.append(m)
            cis.append(ci)
        ax3.bar(x + offset, ms, width=w, color=col, alpha=0.80, edgecolor=COLORS["ink"], lw=0.6, label=lbl)
        ax3.errorbar(x + offset, ms, yerr=cis, fmt="none", ecolor=COLORS["ink"], elinewidth=1.2, capsize=2.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["OU", "IID", "STATIC"])
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Rate (%) or MI (0.01 bit units)")
    ax3.set_ylim(0, 35)
    ax3.legend(loc="upper right", fontsize=7.6)
    ax3.set_title("Timeouts and Market Information at 100k")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig19_dynamics_ablation")


def fig20_dual_channel_policy_anatomy(d3, d4, d6, d11):
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    regimes = [
        ("Joint 500k", d3[d3["checkpoint"] == 500000]),
        ("Fresh BR", d4[d4["checkpoint"] == 500000]),
        ("WR OFF", d6[d6["checkpoint"] == 500000]),
        ("Stealth=0", d11[d11["ablation"] == "fraud_stealth_scale_0"]),
        ("Greedy=2", d11[d11["ablation"] == "fraud_greedy_scale_2"]),
        ("Oracle Trk", d11[d11["ablation"] == "oracle_targets_true"]),
    ]
    x = np.arange(len(regimes))
    rlbls = [r[0] for r in regimes]
    roles = ["FRAUDSTER", "INNOCENT", "TRICKSTER"]

    mrk_acts = [("CONCEAL", COLORS["pink_dark"]), ("NORMAL", COLORS["purple"]), ("SIGNAL", COLORS["cyan"])]
    for col_i, role in enumerate(roles):
        ax = axes[0, col_i]
        bottom = np.zeros(len(regimes))
        for act, col in mrk_acts:
            vals = np.array([100 * r[1][f"mrk_{role}_{act}"].mean() for r in regimes])
            ax.bar(x, vals, bottom=bottom, width=0.58, color=col, alpha=0.88, edgecolor="white", lw=0.5, label=act)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(rlbls, rotation=28, ha="right", fontsize=7.5)
        style_axis(ax, show_xlabel=False)
        ax.set_ylim(0, 104)
        if col_i == 0:
            ax.set_ylabel("Market action share (%)")
        ax.set_title(f"{role.title()}: Market Channel", pad=8)
        add_panel_label(ax, chr(ord("a") + col_i))

    axes[0, 1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=8.0)

    soc_acts = [
        ("NEUTRAL", "NEUTRAL", COLORS["grid"]),
        ("DEFEND_OTHER", "DEFEND (other)", COLORS["cyan_light"]),
        ("SELF_DEFEND", "SELF_DEFEND", COLORS["cyan_dark"]),
        ("SUPPORT", "SUPPORT", COLORS["purple"]),
        ("ACCUSE", "ACCUSE", COLORS["pink_dark"]),
    ]
    for col_i, role in enumerate(roles):
        ax = axes[1, col_i]
        bottom = np.zeros(len(regimes))
        for act_key, act_lbl, col in soc_acts:
            if act_key == "DEFEND_OTHER":
                vals = np.array([
                    100 * max(0.0, r[1][f"soc_{role}_DEFEND"].mean() - r[1][f"soc_{role}_SELF_DEFEND"].mean())
                    for r in regimes
                ])
            else:
                vals = np.array([100 * r[1][f"soc_{role}_{act_key}"].mean() for r in regimes])
            ax.bar(x, vals, bottom=bottom, width=0.58, color=col, alpha=0.90, edgecolor="white", lw=0.4, label=act_lbl)
            bottom += vals
        assert np.allclose(bottom, 100.0, atol=0.5), f"{role} social shares did not sum to 100%: {bottom}"
        ax.set_xticks(x)
        ax.set_xticklabels(rlbls, rotation=28, ha="right", fontsize=7.5)
        style_axis(ax, show_xlabel=False)
        ax.set_ylim(0, 104)
        if col_i == 0:
            ax.set_ylabel("Social action share (%)")
        ax.set_title(f"{role.title()}: Social Channel", pad=8)
        add_panel_label(ax, chr(ord("d") + col_i))

    axes[1, 1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=5, fontsize=7.6)

    fig.tight_layout(h_pad=2.4)
    save_dual(fig, OUT_DIR, "fig20_dual_channel_policy_anatomy")


def fig21_information_theoretic_anatomy(d3, d4, d6, d9, d11):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    regimes = [
        ("Joint 500k (new_03)", d3[d3["checkpoint"] == 500000]),
        ("Fresh BR (new_04)", d4[d4["checkpoint"] == 500000]),
        ("WR OFF (new_06)", d6[d6["checkpoint"] == 500000]),
        ("OU 100k (new_09)", d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)]),
        ("Stealth=0 (new_11)", d11[d11["ablation"] == "fraud_stealth_scale_0"]),
        ("Greedy=2 (new_11)", d11[d11["ablation"] == "fraud_greedy_scale_2"]),
        ("Oracle Trk (new_11)", d11[d11["ablation"] == "oracle_targets_true"]),
    ]
    info_cols = [
        ("mi_role_market_bin_bits", "MI(Role; MrkBin)"),
        ("mi_role_market_act_bits", "MI(Role; MrkAct)"),
        ("mi_role_soc_kind_bits", "MI(Role; SocKind)"),
        ("mi_role_soc_rel_bits", "MI(Role; SocRel)"),
        ("js_frd_vs_inn_mrk_bits", "JS(F||I Mrk)"),
        ("js_frd_vs_inn_soc_rel_bits", "JS(F||I SocRel)"),
        ("js_trk_vs_inn_soc_rel_bits", "JS(T||I SocRel)"),
    ]

    mat = np.zeros((len(regimes), len(info_cols)))
    for i, (_, df) in enumerate(regimes):
        for j, (col, _) in enumerate(info_cols):
            mat[i, j] = df[col].mean()

    ax = axes[0]
    im = ax.imshow(mat, cmap=CMAP_SEQ, vmin=0.0, vmax=0.36, aspect="auto")
    for i in range(len(regimes)):
        for j in range(len(info_cols)):
            v = mat[i, j]
            ax.text(j, i, f"{rounded(v, 3)}", ha="center", va="center", fontsize=7.4,
                    color="white" if v > 0.22 else COLORS["ink"], fontweight="bold" if v > 0.25 else "normal")
    ax.set_xticks(range(len(info_cols)))
    ax.set_yticks(range(len(regimes)))
    ax.set_xticklabels([c[1] for c in info_cols], rotation=28, ha="right", fontsize=7.6)
    ax.set_yticklabels([r[0] for r in regimes], fontsize=7.8)
    ax.set_title("Channel Mutual Information & JS Divergence Matrix (bits)")
    add_panel_label(ax, "a")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Bits", fontsize=7.8)

    ax2 = axes[1]
    ou100 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)].set_index("seed").loc[SEEDS, "mi_role_soc_rel_bits"].to_numpy()
    ora = d11[d11["ablation"] == "oracle_targets_true"].set_index("seed").loc[SEEDS, "mi_role_soc_rel_bits"].to_numpy()
    j500 = d3[d3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "mi_role_soc_rel_bits"].to_numpy()

    for i in range(10):
        ax2.plot([0, 1], [ou100[i], ora[i]], color=COLORS["pink_dark"], alpha=0.55, lw=1.2, marker="o", ms=4.2)
    m0, c0, _ = mean_t_ci(ou100)
    m1, c1, _ = mean_t_ci(ora)
    m2, c2, _ = mean_t_ci(j500)
    ax2.errorbar([0, 1], [m0, m1], yerr=[c0, c1], fmt="D-", color=COLORS["purple_dark"], ecolor=COLORS["ink"], lw=2.0, ms=6.5, capsize=3.5, zorder=6)
    ax2.errorbar([2], [m2], yerr=[c2], fmt="s", color=COLORS["cyan_dark"], ecolor=COLORS["ink"], ms=6.5, capsize=3.5, zorder=6)
    ax2.scatter(np.full(10, 2) + np.linspace(-0.08, 0.08, 10), j500, color=COLORS["cyan"], s=20, alpha=0.7)
    ax2.text(0.46, 0.106, "+0.0453 bits\n(10/10 seeds, p=2.4e-5)", ha="center", va="center",
             fontsize=7.5, fontweight="bold", color=COLORS["ink"],
             bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["bg_soft"], edgecolor=COLORS["grid"]))
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Default OU@100k\n(Role-Blind)", "Oracle Targets\n(Role-Informed)", "Main Joint\n(500k Default)"])
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Social relation MI I(Role; SocRel) (bits)")
    ax2.set_ylim(0, 0.125)
    ax2.set_title("Social-Channel Check: Role-Blind vs. Oracle Targets")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig21_information_theoretic_anatomy")


def fig22_qtable_geometry_and_churn(s3_m, s3_c, s3_x):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))

    ax = axes[0]
    exp_specs = [
        ("new_01_frozen_q", "Frozen Q", COLORS["cyan_dark"], "o"),
        ("new_04_fresh_inv_500k", "Fresh BR", COLORS["purple"], "^"),
        ("new_07_fixed_alpha_joint", "Fixed Alpha", COLORS["sage"], "s"),
        ("new_06_win_register_off", "WR OFF", COLORS["amber"], "P"),
        ("new_03_main_joint", "Joint Main", COLORS["pink_dark"], "D"),
    ]
    for ekey, lbl, col, mk in exp_specs:
        sub = s3_m[s3_m["experiment"] == ekey]
        xv = sub["n_states"].to_numpy() / 1000.0
        yv = sub["median_margin_updated"].to_numpy()
        xm, xci, _ = mean_t_ci(xv)
        ym, yci, _ = mean_t_ci(yv)
        ax.scatter(xv, yv, color=col, alpha=0.30, s=22, marker=mk)
        ax.errorbar(xm, ym, xerr=xci, yerr=yci, fmt=mk, color=col, ecolor=col, ms=7.2, elinewidth=1.5, capsize=3, label=lbl, zorder=5)
    style_axis(ax, xlabel="Visited Investigator states (thousands)")
    ax.set_ylabel("Median legal Q-margin (updated states)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.set_title("Visited Keys and Legal Action Margins (500k)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    late = s3_c[(s3_c["ckpt_from"] == 250000) & (s3_c["ckpt_to"] == 500000)]
    ch_exps = [
        ("new_04_fresh_inv_500k", "Fresh BR\n(new_04)", COLORS["purple"]),
        ("new_07_fixed_alpha_joint", "Fixed Alpha\n(new_07)", COLORS["sage"]),
        ("new_06_win_register_off", "WR OFF\n(new_06)", COLORS["amber"]),
        ("new_03_main_joint", "Joint Main\n(new_03)", COLORS["pink_dark"]),
    ]
    x = np.arange(len(ch_exps))
    w = 0.35
    for offset, col_name, alpha_b in [(-w / 2, "masked_flip_updated", 0.85),
                                       (+w / 2, "masked_fam_flip_updated", 0.40)]:
        ms, cis = [], []
        for ekey, _, _ in ch_exps:
            vals = 100 * late[late["experiment"] == ekey][col_name].to_numpy()
            m, ci, _ = mean_t_ci(vals)
            ms.append(m)
            cis.append(ci)
        bar_cols = [c[2] for c in ch_exps]
        ax2.bar(x + offset, ms, width=w, color=bar_cols, alpha=alpha_b, edgecolor=COLORS["ink"], lw=0.6)
        ax2.errorbar(x + offset, ms, yerr=cis, fmt="none", ecolor=COLORS["ink"], elinewidth=1.2, capsize=2.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[1] for c in ch_exps], fontsize=7.6)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Greedy action churn 250k to 500k (%)")
    ax2.set_ylim(0, 28)
    neutral_handles = [
        Patch(facecolor=COLORS["muted"], alpha=0.85, edgecolor=COLORS["ink"], lw=0.6, label="Exact action flip (%)"),
        Patch(facecolor=COLORS["muted"], alpha=0.38, edgecolor=COLORS["ink"], lw=0.6, label="Action family flip (%)"),
    ]
    ax2.legend(handles=neutral_handles, loc="upper left", fontsize=7.4)
    ax2.set_title("Late-Training Policy Churn (250k -> 500k)")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    jf = s3_x[s3_x["comparison"] == "new_03_Joint_vs_new_04_FreshBR_500k"]
    fams = ["OBSERVE", "ACCUSE", "FOCUS", "VOTE"]
    xf = np.arange(len(fams))
    w = 0.35
    a_m = [100 * jf[f"upd_frac_a_{f}"].mean() for f in fams]
    b_m = [100 * jf[f"upd_frac_b_{f}"].mean() for f in fams]
    ax3.bar(xf - w / 2, a_m, width=w, color=COLORS["pink"], edgecolor=COLORS["ink"], lw=0.6, label="Joint (new_03)")
    ax3.bar(xf + w / 2, b_m, width=w, color=COLORS["purple"], edgecolor=COLORS["ink"], lw=0.6, label="Fresh BR (new_04)")
    for i in range(len(fams)):
        ax3.text(xf[i] - w / 2, a_m[i] + 1.0, f"{rounded(a_m[i], 1)}", ha="center", va="bottom", fontsize=7.0, color=COLORS["ink"])
        ax3.text(xf[i] + w / 2, b_m[i] + 1.0, f"{rounded(b_m[i], 1)}", ha="center", va="bottom", fontsize=7.0, color=COLORS["ink"])
    ax3.set_xticks(xf)
    ax3.set_xticklabels(fams, fontsize=7.8)
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Greedy action share on shared states (%)")
    ax3.set_ylim(0, 56)
    ax3.legend(loc="upper right", fontsize=7.6)
    ax3.set_title("Identical-State Policy Shift (74.5% Action Flip)")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig22_qtable_geometry_and_churn")


def fig23_plateau_oscillations_and_training_bins(s3_osc, bins):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

    ax = axes[0]
    for exp_name, lbl, col in [
        ("new_01_frozen_q", "Frozen Q (new_01)", COLORS["cyan_dark"]),
        ("new_04_fresh_inv_500k", "Fresh BR (new_04)", COLORS["purple"]),
        ("new_03_main_joint", "Joint Main (new_03)", COLORS["pink_dark"]),
    ]:
        late = bins[(bins["experiment"] == exp_name) & (bins["bin_end"] > 400000)]
        traces = late.pivot(index="seed", columns="bin_end", values="fraudster_catch_rate").loc[SEEDS]
        xs = traces.columns.to_numpy(dtype=float) / 1000
        mat = 100 * traces.to_numpy(dtype=float)
        for k_s in range(3):
            ax.plot(xs, mat[k_s], color=col, alpha=0.22, lw=0.8)
        ax.plot(xs, mat.mean(axis=0), color=col, lw=2.0, label=lbl)
    style_axis(ax, xlabel="Bin end (thousands of training episodes)")
    ax.set_ylabel("Catch rate per 1,000-episode bin (%)")
    ax.set_xlim(400, 500)
    ax.set_ylim(62, 102)
    ax.legend(loc="center left", fontsize=7.6)
    ax.set_title("Final 100 Training Bins (epsilon = 0.02)")
    add_panel_label(ax, "a")

    reg_order = [
        ("new_02_frozen_mc", "Frozen\nMC", COLORS["cyan"]),
        ("new_01_frozen_q", "Frozen\nQ", COLORS["cyan_dark"]),
        ("new_04_fresh_inv_500k", "Fresh\nBR", COLORS["purple"]),
        ("new_06_win_register_off", "WR\nOFF", COLORS["amber"]),
        ("new_07_fixed_alpha_joint", "Fixed\nAlpha", COLORS["sage"]),
        ("new_03_main_joint", "Joint\nMain", COLORS["pink_dark"]),
    ]
    x = np.arange(len(reg_order))

    for ax_p, col_name, scale, ylbl, plbl, title in [
        (axes[1], "plateau_detrended_sd", 100.0, "Detrended bin SD (pp)", "b", "Plateau Volatility (Detrended SD)"),
        (axes[2], "detrended_lag1_ac", 1.0, "Detrended lag-1 autocorrelation", "c", "Temporal Drift Persistence (Lag-1 AC)"),
    ]:
        for i, (ekey, _, col) in enumerate(reg_order):
            vals = scale * s3_osc[s3_osc["experiment"] == ekey][col_name].to_numpy()
            m, ci, _ = mean_t_ci(vals)
            ax_p.bar(i, m, width=0.56, color=col, alpha=0.40, edgecolor=col, lw=1.1)
            ax_p.scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, color=col, s=20, zorder=4, edgecolors="white", lw=0.4)
            ax_p.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.4, capsize=3)
        if col_name == "detrended_lag1_ac":
            ax_p.axhline(0, color=COLORS["ink"], lw=0.9, ls="--")
        ax_p.set_xticks(x)
        ax_p.set_xticklabels([r[1] for r in reg_order], fontsize=7.5)
        style_axis(ax_p, show_xlabel=False)
        ax_p.set_ylabel(ylbl)
        ax_p.set_title(title)
        add_panel_label(ax_p, plbl)

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig23_plateau_oscillations_and_training_bins")


def fig24_equivalence_tost_and_volcano(s1_eq, s1_con):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    t95 = float(stats.t.ppf(0.95, 9))
    y = np.arange(len(s1_eq))
    ax.axvspan(-5.0, 5.0, color=COLORS["grid"], alpha=0.28, label="+/- 5 pp zone")
    ax.axvspan(-2.0, 2.0, color=COLORS["cyan_light"], alpha=0.22, label="+/- 2 pp zone")
    ax.axvline(0, color=COLORS["ink"], lw=0.9, ls="--")

    for i, r in s1_eq.iterrows():
        m = r["mean_diff_pp"]
        hw90 = t95 * r["sd_diff_pp"] / np.sqrt(10.0)
        col = COLORS["cyan_dark"] if r["tost_p_2pp"] < 0.05 else COLORS["purple"]
        ax.errorbar(m, i, xerr=hw90, fmt="o", color=col, ecolor=col, ms=6.2, elinewidth=1.8, capsize=3.2, zorder=5)
        ax.text(5.25, i, f"BF01={rounded(r['jzs_bf01'])}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=COLORS["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(s1_eq["invariance_claim"].tolist(), fontsize=7.6)
    style_axis(ax, xlabel="Mean difference with 90% CI (TOST equivalence interval, pp)")
    ax.set_xlim(-5.8, 7.8)
    ax.legend(loc="lower left", fontsize=7.4)
    ax.set_title("TOST Equivalence & JZS Bayes Factors")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    df_v = s1_con.dropna(subset=["hedges_gz", "p_paired_t"]).copy()
    df_v["neg_log10_p"] = -np.log10(np.clip(df_v["p_paired_t"].to_numpy(), 1e-16, 1.0))

    fam_colors = {
        "A_staircase": COLORS["purple_dark"],
        "B_crossplay": COLORS["pink_dark"],
        "C_controls": COLORS["amber"],
        "F_diagnostics": COLORS["cyan_dark"],
    }
    trick_key = "WinReg_OFF_minus_ON_500k_TrickRew"
    for _, r in df_v[df_v["contrast"] != trick_key].iterrows():
        fam = r["family"]
        col = fam_colors.get(fam, COLORS["cyan"] if fam.startswith("E_ablation") else COLORS["muted"])
        sig = (r["p_holm"] < 0.05)
        ax2.scatter(r["hedges_gz"], r["neg_log10_p"], color=col, s=34 if sig else 18,
                    alpha=0.88 if sig else 0.38, edgecolors=COLORS["ink"] if sig else "none", lw=0.5, zorder=4)

    ax2.axhline(-np.log10(0.05), color=COLORS["baseline"], ls="--", lw=0.9, label="p = 0.05")
    ax2.axhline(-np.log10(0.05 / 56.0), color=COLORS["pink_dark"], ls=":", lw=1.0, label="Bonferroni 56-way")
    ax2.axvline(0, color=COLORS["ink"], lw=0.8)

    ax2.set_xlim(-6.5, 6.5)
    ax2.set_ylim(-0.3, 8.6)
    landmarks = [
        ("Fresh_minus_Joint_500k_F", "Fresh-Joint F", (-68, 4)),
        ("Diag_minus_InvOff_F", "Diag-Off F", (6, 3)),
        ("fraud_stealth_scale_0__vs_OU100k__F", "Stealth=0 F", (6, 4)),
        ("fraud_greedy_scale_2__vs_OU100k__F", "Greedy=2 F", (7, -9)),
        ("oracle_targets_true__vs_OU100k__MI_SocRel", "Oracle SocMI", (6, 5)),
        ("delta_foc_F", "FOCUS CF", (-54, 6)),
    ]
    for key, short_lbl, (dx, dy) in landmarks:
        hit = df_v[df_v["contrast"] == key]
        if len(hit):
            gx = float(hit["hedges_gz"].iloc[0])
            py = float(hit["neg_log10_p"].iloc[0])
            if abs(gx) <= 6.2:
                ax2.annotate(short_lbl, xy=(gx, py), xytext=(dx, dy), textcoords="offset points",
                             fontsize=7.0, fontweight="bold", color=COLORS["ink"],
                             arrowprops=dict(arrowstyle="-", color=COLORS["muted"], lw=0.6) if abs(dx) > 20 else None)

    trick = df_v.set_index("contrast").loc[trick_key]
    ax2.text(0.03, 0.95, f"Different Trickster payoffs (g_z={rounded(trick.hedges_gz, 1)}, p={trick.p_paired_t:.2g})",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.9, color=COLORS["muted"])
    style_axis(ax2, xlabel="Standardized paired effect size (Hedges' g_z)")
    ax2.set_ylabel("-log10(paired t p-value)")
    ax2.legend(loc="lower right", fontsize=7.4)
    ax2.set_title(f"Paired Contrasts ({len(df_v) - 1} Shown, One Off Scale)")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig24_equivalence_tost_and_volcano")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serif", action="store_true", help="Use STIX/CM academic serif fonts instead of Inter")
    args = parser.parse_args()

    setup_plot_style(output_root=ROOT / "manuscript", use_serif=args.serif)
    print(f"Generating Figures 13-24 into {OUT_DIR} (serif={args.serif})...")

    d3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    d4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    d6 = pd.read_csv(RUNS / "new_06_win_register_off/new_06_win_register_off_per_seed.csv")
    d7 = pd.read_csv(RUNS / "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv")
    d8 = pd.read_csv(RUNS / "new_08_reward_x_epsilon/new_08_reward_x_epsilon_per_seed.csv")
    d9 = pd.read_csv(RUNS / "new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv")
    d11 = pd.read_csv(RUNS / "new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv")

    s1_con = pd.read_csv(DEEP / "study_01_contrasts_table.csv")
    s1_eq = pd.read_csv(DEEP / "study_01_equivalence_tost.csv")
    s1_anova = json.loads((DEEP / "study_01_anova_new08.json").read_text())

    s3_m = pd.read_csv(DEEP / "study_03_q_margins_masked.csv")
    s3_c = pd.read_csv(DEEP / "study_03_policy_churn_masked.csv")
    s3_x = pd.read_csv(DEEP / "study_03_identical_state_masked.csv")
    s3_osc = pd.read_csv(DEEP / "study_03_plateau_oscillations_detrended.csv")
    first_commits = json.loads((RUNS / "new_03_main_joint/new_03_summary.json").read_text())["first_commits"]
    register = pd.read_csv(ROOT / "results/figure_data/register.csv")
    bins = pd.read_csv(ROOT / "results/figure_data/catch_rates.csv")
    for table, time, expected in ((register, "episode", ["new_03_main_joint"]),
                                  (bins, "bin_end", ["new_01_frozen_q", "new_03_main_joint", "new_04_fresh_inv_500k"])):
        keys = table.groupby(["experiment", "seed"])[time].agg(list).to_dict()
        episodes = list(range(1000, 500001, 1000))
        if keys != {(exp, seed): episodes for exp in expected for seed in SEEDS}:
            raise ValueError(f"Incomplete or unordered gallery series for {time}")

    fig13_ablations_forest_7x4(d11, d9, s1_con)
    fig14_profit_vs_stealth_phase_curve(d11, d9)
    fig15_reward_shaping_pareto(d11, d9)
    fig16_winregister_and_fixed_alpha_controls(d3, d6, d7)
    fig17_alpha_and_winregister_traces(register, first_commits)
    fig18_reward_x_epsilon_grid(d8, s1_anova)
    fig19_dynamics_ablation(d9)
    fig20_dual_channel_policy_anatomy(d3, d4, d6, d11)
    fig21_information_theoretic_anatomy(d3, d4, d6, d9, d11)
    fig22_qtable_geometry_and_churn(s3_m, s3_c, s3_x)
    fig23_plateau_oscillations_and_training_bins(s3_osc, bins)
    fig24_equivalence_tost_and_volcano(s1_eq, s1_con)

    print("Part 2 complete (12/12 figures).")


if __name__ == "__main__":
    main()
