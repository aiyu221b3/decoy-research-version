#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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


def _seed_vec(df, metric):
    return df.set_index("seed").loc[SEEDS, metric].to_numpy(dtype=float)


def fig25_mitigation_and_mc_q_crossover(qq, d9, d13, d16, d17):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})
    ckpts = [25000, 50000, 100000]

    ax = axes[0]
    curves = [
        ("MC_Inv vs Q_Trd (new_17)", d17[d17["condition"] == "mc_inv__q_trd"], COLORS["cyan_dark"], "-", "o"),
        ("MC_Inv vs MC_Trd (new_16)", d16, COLORS["cyan"], "--", "s"),
        ("Matched Q/Q (new_18)", qq, COLORS["purple"], ":", "^"),
        ("Fixed steps 6:1 (new_13)", d13[d13["condition"] == "two_timescale_6to1"], COLORS["amber"], "-.", "P"),
        ("Q_Inv vs MC_Trd (new_17)", d17[d17["condition"] == "q_inv__mc_trd"], COLORS["pink"], "--", "v"),
        ("Snapshot pool 50% (new_13)", d13[d13["condition"] == "fsp_pool_50"], COLORS["pink_dark"], "-", "D"),
    ]
    for lbl, df_c, col, ls, mk in curves:
        ms, cis = [], []
        for ck in ckpts:
            m, ci, _ = mean_t_ci(100 * _seed_vec(df_c[df_c["checkpoint"] == ck], "fraudster_catch_rate"))
            ms.append(m)
            cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax.plot(ckpts, ms, color=col, ls=ls, marker=mk, lw=1.7, ms=5.0, label=lbl)
        ax.fill_between(ckpts, ms - cis, ms + cis, color=col, alpha=0.12, lw=0)

    style_axis(ax, budgets=ckpts, xlabel="Training episodes (log scale)")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(58, 96)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax.set_title("Learning Rules and Controls at 25k–100k")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    q_q = qq[qq["checkpoint"] == 100000]
    q_mc = d17[(d17["condition"] == "q_inv__mc_trd") & (d17["checkpoint"] == 100000)]
    mc_q = d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100000)]
    mc_mc = d16[d16["checkpoint"] == 100000]

    xs = [0, 1]
    for metric, scale, ls_m, title_s in [("fraudster_catch_rate", 100.0, "-", "F"), ("timeout_rate", 100.0, "--", "TO")]:
        for trd_lbl, df0, df1, col, mk in [
            ("Traders: Q", q_q, mc_q, COLORS["purple"], "o"),
            ("Traders: MC", q_mc, mc_mc, COLORS["cyan_dark"], "s"),
        ]:
            m0, c0, _ = mean_t_ci(scale * _seed_vec(df0, metric))
            m1, c1, _ = mean_t_ci(scale * _seed_vec(df1, metric))
            lbl = f"{trd_lbl} ({title_s})"
            ax2.errorbar(xs, [m0, m1], yerr=[c0, c1], fmt=f"{mk}{ls_m}", color=col, ecolor=col,
                         lw=1.9, ms=6.2, capsize=3.2, label=lbl)
            if metric == "fraudster_catch_rate" and trd_lbl == "Traders: Q":
                ax2.text(-0.06, m0 + 6.8, f"{rounded(m0, 1)}%", fontsize=7.2, fontweight="bold", color=col)
                ax2.text(1.07, m1 + 2.4, f"{rounded(m1, 1)}%", ha="right", fontsize=7.2, fontweight="bold", color=col)
            elif metric == "timeout_rate" and trd_lbl == "Traders: Q":
                ax2.text(-0.06, m0 - 7.0, f"{rounded(m0, 1)}%", fontsize=7.2, fontweight="bold", color=col)
                ax2.text(1.07, m1 - 4.6, f"{rounded(m1, 1)}%", ha="right", fontsize=7.2, fontweight="bold", color=col)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Q-learning\nInvestigator", "Constant-alpha MC\nInvestigator"], fontsize=8.0)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Outcome rate at 100k (%)")
    ax2.set_xlim(-0.28, 1.28)
    ax2.set_ylim(-2, 102)
    ax2.legend(loc="center", bbox_to_anchor=(0.5, 0.50), ncol=2, fontsize=6.9,
               frameon=True, facecolor="white", edgecolor=COLORS["grid"], framealpha=0.95)
    ax2.set_title("2×2 Learner Crossover (Fixed α = 0.10)")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    ou100 = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)]
    bar_specs = [
        ("OU\n100k", ou100),
        ("Pool\n50%", d13[(d13["condition"] == "fsp_pool_50") & (d13["checkpoint"] == 100000)]),
        ("Steps\n6:1", d13[(d13["condition"] == "two_timescale_6to1") & (d13["checkpoint"] == 100000)]),
        ("Q_Inv\nMC_Trd", q_mc),
        ("MC_Inv\nMC_Trd", mc_mc),
        ("MC_Inv\nQ_Trd", mc_q),
    ]
    xb = np.arange(len(bar_specs))
    w = 0.36
    acc_m, acc_c, obs_m, obs_c = [], [], [], []
    for _, df_b in bar_specs:
        ma, ca, _ = mean_t_ci(_seed_vec(df_b, "mean_accusations"))
        mo, co, _ = mean_t_ci(_seed_vec(df_b, "mean_observations"))
        acc_m.append(ma); acc_c.append(ca)
        obs_m.append(mo); obs_c.append(co)

    ax3.bar(xb - w / 2, acc_m, width=w, color=COLORS["pink"], edgecolor=COLORS["ink"], lw=0.6, label="ACCUSE / ep")
    ax3.errorbar(xb - w / 2, acc_m, yerr=acc_c, fmt="none", ecolor=COLORS["ink"], elinewidth=1.1, capsize=2.5)
    ax3.bar(xb + w / 2, obs_m, width=w, color=COLORS["cyan"], edgecolor=COLORS["ink"], lw=0.6, label="OBSERVE / ep")
    ax3.errorbar(xb + w / 2, obs_m, yerr=obs_c, fmt="none", ecolor=COLORS["ink"], elinewidth=1.1, capsize=2.5)
    ax3.axvline(3.5, color=COLORS["muted"], ls=":", lw=1.0)
    ax3.text(1.5, 6.25, "Q Investigator", ha="center", fontsize=7.4, fontweight="bold", color=COLORS["pink_dark"])
    ax3.text(4.5, 6.25, "MC Investigator", ha="center", fontsize=7.4, fontweight="bold", color=COLORS["cyan_dark"])

    ax3.set_xticks(xb)
    ax3.set_xticklabels([s[0] for s in bar_specs], fontsize=7.3)
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Mean actions per episode (100k)")
    ax3.set_ylim(0, 6.8)
    ax3.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), fontsize=7.3)
    ax3.set_title("Investigator Actions at 100k")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig25_mitigation_and_mc_q_crossover")


def fig26_coadapt_vs_online_bayes(d9, d14, d17):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    ckpts = [0, 25000, 50000, 100000]
    xs = np.arange(len(ckpts))
    xlbls = ["0", "25k", "50k", "100k"]

    ax = axes[0]
    for cond, lbl, col, mk, ls in [
        ("vs_bayes_continuous", "vs Bayes Continuous", COLORS["ink"], "o", "-"),
        ("vs_bayes_3bin_seq", "vs Bayes 3-Bin Seq", COLORS["cyan_dark"], "s", "--"),
    ]:
        sub = d14[d14["condition"] == cond]
        ms, cis = [], []
        for ck in ckpts:
            m, ci, _ = mean_t_ci(100 * _seed_vec(sub[sub["checkpoint"] == ck], "fraudster_catch_rate"))
            ms.append(m); cis.append(ci)
        ms, cis = np.array(ms), np.array(cis)
        ax.plot(xs, ms, color=col, ls=ls, marker=mk, lw=1.9, ms=5.5, label=f"{lbl} ({rounded(ms[-1])}%)")
        ax.fill_between(xs, ms - cis, ms + cis, color=col, alpha=0.14, lw=0)

    ou100_f = 100 * d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)]["fraudster_catch_rate"].mean()
    mc_q_f = 100 * d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100000)]["fraudster_catch_rate"].mean()
    ax.axhline(mc_q_f, color=COLORS["purple"], ls=":", lw=1.2, label=f"MC_Inv vs Q_Trd ({rounded(mc_q_f)}%)")
    ax.axhline(ou100_f, color=COLORS["pink_dark"], ls="-.", lw=1.2, label=f"Joint Q OU@100k ({rounded(ou100_f)}%)")

    ax.set_xticks(xs)
    ax.set_xticklabels(xlbls)
    style_axis(ax, xlabel="Trader training episodes")
    ax.set_ylabel("Fraudster catch rate (%)")
    ax.set_ylim(64, 103)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=7.2)
    ax.set_title("Detection Against Learning Traders")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    for cond, lbl, col, ls in [
        ("vs_bayes_continuous", "Continuous Bayes", COLORS["ink"], "-"),
        ("vs_bayes_3bin_seq", "3-Bin Seq Bayes", COLORS["cyan_dark"], "--"),
    ]:
        sub = d14[d14["condition"] == cond]
        mc_m, mc_c, sg_m, sg_c = [], [], [], []
        for ck in ckpts:
            m1, c1, _ = mean_t_ci(100 * _seed_vec(sub[sub["checkpoint"] == ck], "mrk_FRAUDSTER_CONCEAL"))
            m2, c2, _ = mean_t_ci(100 * _seed_vec(sub[sub["checkpoint"] == ck], "mrk_FRAUDSTER_SIGNAL"))
            mc_m.append(m1); mc_c.append(c1)
            sg_m.append(m2); sg_c.append(c2)
        ax2.plot(xs, mc_m, color=COLORS["pink_dark"] if "cont" in cond else COLORS["pink"], ls=ls, marker="o", lw=1.8, ms=4.8,
                 label=f"CONCEAL ({lbl})")
        ax2.plot(xs, sg_m, color=COLORS["cyan_dark"] if "cont" in cond else COLORS["cyan"], ls=ls, marker="s", lw=1.8, ms=4.8,
                 label=f"SIGNAL ({lbl})")

    target = d14[(d14["condition"] == "vs_bayes_3bin_seq") & (d14["checkpoint"] == ckpts[-1])]
    seed = target.set_index("seed").loc[137]
    conceal = 100 * seed["mrk_FRAUDSTER_CONCEAL"]
    detection = 100 * seed["fraudster_catch_rate"]
    ax2.scatter(xs[-1], conceal, marker="D", s=34, color=COLORS["pink_dark"], zorder=5)
    ax2.annotate(f"Seed 137, 3-bin rule\n{rounded(conceal)}% CONCEAL\n{rounded(detection)}% detection",
                 xy=(xs[-1], conceal), xytext=(1.6, 20),
                 arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=0.8, shrinkB=5),
                 fontsize=7.0, color=COLORS["ink"])
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlbls)
    style_axis(ax2, xlabel="Trader training episodes")
    ax2.set_ylabel("Fraudster market action (%)")
    ax2.set_ylim(-3, 102)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.66), fontsize=6.9,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    ax2.set_title("Fraudster Concealment and Signalling")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    regimes = [
        ("Joint Q\n(OU)", d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)], COLORS["pink_dark"]),
        ("MC_Inv\nvs Q_Trd", d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100000)], COLORS["purple"]),
        ("Bayes\n3-Bin", d14[(d14["condition"] == "vs_bayes_3bin_seq") & (d14["checkpoint"] == 100000)], COLORS["cyan"]),
        ("Bayes\nCont.", d14[(d14["condition"] == "vs_bayes_continuous") & (d14["checkpoint"] == 100000)], COLORS["cyan_dark"]),
    ]
    xr = np.arange(len(regimes))
    mi_m, mi_c, len_m = [], [], []
    for _, df_r, _ in regimes:
        m, c, _ = mean_t_ci(_seed_vec(df_r, "mi_role_market_bin_bits"))
        mi_m.append(m); mi_c.append(c)
        len_m.append(_seed_vec(df_r, "mean_episode_length").mean())

    ax3.bar(xr, mi_m, width=0.55, color=[r[2] for r in regimes], alpha=0.82, edgecolor=COLORS["ink"], lw=0.6)
    ax3.errorbar(xr, mi_m, yerr=mi_c, fmt="none", ecolor=COLORS["ink"], elinewidth=1.3, capsize=3)
    for i, (m, c, ln) in enumerate(zip(mi_m, mi_c, len_m)):
        ax3.text(i, m + c + 0.014, f"{rounded(m, 3)}\n({rounded(ln, 1)}t)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=COLORS["ink"])
    ax3.set_xticks(xr)
    ax3.set_xticklabels([r[0] for r in regimes], fontsize=7.6)
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Market MI I(Role; MrkBin) (bits)")
    ax3.set_ylim(0, 0.56)
    ax3.set_title("Market Information and Episode Length")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig26_coadapt_vs_online_bayes")


def fig27_reverse_br_asymmetric_exploitability(d3, d4, d15):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    j500 = d3[d3["checkpoint"] == 500000]
    fresh250 = d4[d4["checkpoint"] == 250000]
    u250 = d15[d15["checkpoint"] == 250000]

    ax = axes[0]
    ckpts = [0, 25000, 100000, 250000]
    xs = np.arange(len(ckpts))
    f_m, f_c, to_m, to_c = [], [], [], []
    for ck in ckpts:
        sub = d15[d15["checkpoint"] == ck]
        m1, c1, _ = mean_t_ci(100 * _seed_vec(sub, "fraudster_catch_rate"))
        m2, c2, _ = mean_t_ci(100 * _seed_vec(sub, "timeout_rate"))
        f_m.append(m1); f_c.append(c1)
        to_m.append(m2); to_c.append(c2)

    ax.errorbar(xs, f_m, yerr=f_c, fmt="o-", color=COLORS["purple"], lw=1.9, ms=5.5, capsize=3, label="Catch Rate F (%)")
    ax.errorbar(xs, to_m, yerr=to_c, fmt="s-", color=COLORS["pink_dark"], lw=1.9, ms=5.5, capsize=3, label="Timeout Rate TO (%)")
    j_f = 100 * _seed_vec(j500, "fraudster_catch_rate").mean()
    j_to = 100 * _seed_vec(j500, "timeout_rate").mean()
    ax.axhline(j_f, color=COLORS["purple"], ls="--", lw=1.0, alpha=0.75, label=f"Joint@500k F ({rounded(j_f)}%)")
    ax.axhline(j_to, color=COLORS["pink_dark"], ls="--", lw=1.0, alpha=0.75, label=f"Joint@500k TO ({rounded(j_to)}%)")

    ax.set_xticks(xs)
    ax.set_xticklabels(["0", "25k", "100k", "250k"])
    style_axis(ax, xlabel="Unilateral Fraudster BR episodes")
    ax.set_ylabel("Outcome rate (%)")
    ax.set_ylim(8, 86)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.52), fontsize=7.1)
    ax.set_title("Unilateral Fraudster BR vs Frozen 500k Inv")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    inv_dF = 100 * (_seed_vec(fresh250, "fraudster_catch_rate") - _seed_vec(j500, "fraudster_catch_rate"))
    inv_dTO = 100 * (_seed_vec(fresh250, "timeout_rate") - _seed_vec(j500, "timeout_rate"))
    frd_dF = 100 * (_seed_vec(u250, "fraudster_catch_rate") - _seed_vec(j500, "fraudster_catch_rate"))
    frd_dTO = 100 * (_seed_vec(u250, "timeout_rate") - _seed_vec(j500, "timeout_rate"))

    bars = [
        ("Inv BR\nDelta F", inv_dF, COLORS["purple"]),
        ("Frd BR\nDelta F", frd_dF, COLORS["cyan_dark"]),
        ("Inv BR\nDelta TO", inv_dTO, COLORS["pink"]),
        ("Frd BR\nDelta TO", frd_dTO, COLORS["amber"]),
    ]
    xb = np.arange(len(bars))
    for i, (_, vec, col) in enumerate(bars):
        m, ci, _ = mean_t_ci(vec)
        ax2.bar(i, m, width=0.56, color=col, alpha=0.38, edgecolor=col, lw=1.2)
        ax2.scatter(np.full(10, i) + np.linspace(-0.12, 0.12, 10), vec, color=col, s=22, zorder=4, edgecolors="white", lw=0.4)
        ax2.errorbar(i, m, yerr=ci, fmt="none", ecolor=COLORS["ink"], elinewidth=1.4, capsize=3, zorder=5)
        y_txt = (max(m + ci, float(np.max(vec))) + 1.0) if m >= 0 else (min(m - ci, float(np.min(vec))) - 1.0)
        ax2.text(i, y_txt, f"{rounded(m, signed=True)} pp", ha="center", va="bottom" if m >= 0 else "top",
                 fontsize=7.4, fontweight="bold", color=COLORS["ink"])

    ax2.axhline(0, color=COLORS["ink"], lw=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=7.6)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Paired shift vs new_03@500k (pp)")
    ax2.set_ylim(-22.5, 25.0)
    ratio = abs(inv_dF.mean() / frd_dF.mean())
    ax2.set_title(f"Ratio of Absolute Detection Shifts ({rounded(ratio, 1)}× at 250k)")
    add_panel_label(ax2, "b")

    ax3 = axes[2]
    r0 = _seed_vec(j500, "fraud_rew")
    r1 = _seed_vec(u250, "fraud_rew")
    for i in range(10):
        ax3.plot([0, 1], [r0[i], r1[i]], color=COLORS["cyan_dark"], alpha=0.55, lw=1.1, marker="o", ms=4.0)
    m0, c0, _ = mean_t_ci(r0)
    m1, c1, _ = mean_t_ci(r1)
    ax3.errorbar([0, 1], [m0, m1], yerr=[c0, c1], fmt="D-", color=COLORS["pink_dark"], ecolor=COLORS["ink"], lw=2.0, ms=6.2, capsize=3.5, zorder=6)
    s0 = 100 * _seed_vec(j500, "mrk_FRAUDSTER_CONCEAL")
    s1 = 100 * _seed_vec(u250, "mrk_FRAUDSTER_CONCEAL")
    reward_p = stats.ttest_rel(r1, r0).pvalue
    conceal_p = stats.ttest_rel(s1, s0).pvalue
    ax3.text(0.05, 0.95,
             f"{rounded((r1 - r0).mean(), signed=True)} reward ({sum(r1 > r0)}/{len(r1)} seeds, p={rounded(reward_p, 4)})\n"
             f"CONCEAL {rounded(s0.mean())}% to {rounded(s1.mean())}% (p={rounded(conceal_p)})",
             transform=ax3.transAxes, ha="left", va="top", fontsize=7.1, fontweight="bold", color=COLORS["ink"],
             bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["bg_soft"], edgecolor=COLORS["grid"]))
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Joint Self\n(new_03 @ 500k)", "Unilateral Frd BR\n(new_15 @ 250k)"])
    style_axis(ax3, show_xlabel=False)
    ax3.set_ylabel("Fraudster mean episode reward")
    ax3.set_xlim(-0.22, 1.22)
    ax3.set_ylim(-5.6, -1.25)
    ax3.set_title("Fraudster Reward After 250k Episodes (new_15)")
    add_panel_label(ax3, "c")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig27_reverse_br_asymmetric_exploitability")


def fig28_indist_social_permutation_lesion(s7_df, s7_d, s6_d):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.2, 1.0]})

    ax = axes[0]
    specs = [
        ("Pair resampling\nDelta F", "permute_social_indist", "fraudster_catch_rate"),
        ("Kind resampling\nDelta F", "permute_social_kind_only", "fraudster_catch_rate"),
        ("Pair resampling\nDelta TO", "permute_social_indist", "timeout_rate"),
        ("Kind resampling\nDelta TO", "permute_social_kind_only", "timeout_rate"),
    ]
    x = np.arange(len(specs))
    w = 0.36
    for offset, tag, lbl, col in [(-w / 2, "fresh_br", "Fresh BR (new_04)", COLORS["purple"]),
                                   (+w / 2, "joint_self", "Joint Self (new_03)", COLORS["pink"])]:
        vals, cis = [], []
        for _, mode, metric in specs:
            r = s7_d[(s7_d["agent_tag"] == tag) & (s7_d["mode"] == mode) & (s7_d["metric"] == metric)].iloc[0]
            vals.append(100 * r["mean_delta"])
            cis.append(100 * r["ci95_delta"])
        ax.bar(x + offset, vals, width=w, color=col, alpha=0.84, edgecolor=COLORS["ink"], lw=0.6, label=lbl)
        ax.errorbar(x + offset, vals, yerr=cis, fmt="none", ecolor=COLORS["ink"], elinewidth=1.2, capsize=2.8)
        for i, (v, ci) in enumerate(zip(vals, cis)):
            y_pos = v + ci + 0.7 if v >= 0 else v - ci - 0.7
            ax.text(x[i] + offset, y_pos, rounded(v, 1, signed=True), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.2, fontweight="bold", color=COLORS["ink"])

    ax.axhline(0, color=COLORS["ink"], lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=7.8)
    style_axis(ax, show_xlabel=False)
    ax.set_ylabel("Paired shift vs intact (pp)")
    ax.set_ylim(-25, 16.5)
    ax.legend(loc="lower right", fontsize=7.6)
    ax.set_title("Resampling Social Replies (study_07)")
    add_panel_label(ax, "a")

    ax2 = axes[1]
    audit_labels = ["Clear reply\n(study_06)", "Resample pair\n(study_07)", "Resample kind\n(study_07)"]
    xa = np.arange(len(audit_labels))
    for offset, tag, lbl, col in [(-w / 2, "fresh_br", "Fresh BR", COLORS["purple"]),
                                   (+w / 2, "joint_self", "Joint Self", COLORS["pink"])]:
        v_s6 = 100 * s6_d[(s6_d["agent_tag"] == tag) & (s6_d["lesion"] == "lesion_social") & (s6_d["metric"] == "unseen_step_rate_all")].iloc[0]["mean_delta"]
        v_p1 = 100 * s7_d[(s7_d["agent_tag"] == tag) & (s7_d["mode"] == "permute_social_indist") & (s7_d["metric"] == "unseen_step_rate_all")].iloc[0]["mean_delta"]
        v_p2 = 100 * s7_d[(s7_d["agent_tag"] == tag) & (s7_d["mode"] == "permute_social_kind_only") & (s7_d["metric"] == "unseen_step_rate_all")].iloc[0]["mean_delta"]
        vs = [v_s6, v_p1, v_p2]
        ax2.bar(xa + offset, vs, width=w, color=col, alpha=0.80, edgecolor=COLORS["ink"], lw=0.6, label=lbl)
        for i, v in enumerate(vs):
            ax2.text(xa[i] + offset, v + 1.5, rounded(v, 1, signed=True), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["ink"])

    ax2.set_xticks(xa)
    ax2.set_xticklabels(audit_labels, fontsize=7.6)
    style_axis(ax2, show_xlabel=False)
    ax2.set_ylabel("Change in lookup miss rate (pp)")
    ax2.set_ylim(0, 96)
    ax2.legend(loc="upper right", fontsize=7.6)
    ax2.set_title("Lookup Misses Relative to Intact Policies")
    add_panel_label(ax2, "b")

    fig.tight_layout()
    save_dual(fig, OUT_DIR, "fig28_indist_social_permutation_lesion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serif", action="store_true", help="Use STIX/CM academic serif fonts instead of Inter")
    args = parser.parse_args()

    setup_plot_style(output_root=ROOT / "manuscript", use_serif=args.serif)
    print(f"Generating Extension Figures 25-28 into {OUT_DIR} (serif={args.serif})...")

    d3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    d4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    d9 = pd.read_csv(RUNS / "new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv")
    d13 = pd.read_csv(RUNS / "new_13_mitigation_fsp_timescale/new_13_mitigation_per_seed.csv")
    d14 = pd.read_csv(RUNS / "new_14_coadapt_vs_bayes/new_14_coadapt_vs_bayes_per_seed.csv")
    d15 = pd.read_csv(RUNS / "new_15_reverse_br_traders/new_15_unilateral_250k_per_seed.csv")
    d16 = pd.read_csv(RUNS / "new_16_joint_mc_const_alpha/new_16_joint_mc_per_seed.csv")
    d17 = pd.read_csv(RUNS / "new_17_mc_vs_q_crossover/new_17_crossover_per_seed.csv")
    d18 = pd.read_csv(RUNS / "new_18_final_polish_mc_500k/new_18_final_polish_per_seed.csv")

    s6_d = pd.read_csv(DEEP / "study_06_lesion_deltas.csv")
    s7_df = pd.read_csv(DEEP / "study_07_indist_social_lesion.csv")
    s7_d = pd.read_csv(DEEP / "study_07_indist_social_deltas.csv")

    fig25_mitigation_and_mc_q_crossover(d18[d18["condition"] == "q_inv__q_trd_100k"], d9, d13, d16, d17)
    fig26_coadapt_vs_online_bayes(d9, d14, d17)
    fig27_reverse_br_asymmetric_exploitability(d3, d4, d15)
    fig28_indist_social_permutation_lesion(s7_df, s7_d, s6_d)

    print("Part 3 complete (4/4 extension figures).")


if __name__ == "__main__":
    main()
