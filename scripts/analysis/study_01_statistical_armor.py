#!/usr/bin/env python3
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import integrate, stats
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis._exact_wilcoxon import exact_wilcoxon_p

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
RNG = np.random.default_rng(20261224)


def jzs_bf01(t_val: float, n: int, r: float = np.sqrt(2.0) / 2.0) -> float:
    df = n - 1
    if not np.isfinite(t_val):
        return float("nan")
    null_log = -0.5 * (df + 1) * np.log1p((t_val ** 2) / df)

    def integrand(g: float) -> float:
        if g <= 0.0:
            return 0.0
        val_log = (
            -0.5 * np.log1p(n * g)
            - 0.5 * (df + 1) * np.log1p((t_val ** 2) / ((1.0 + n * g) * df))
            + np.log(r / np.sqrt(2.0 * np.pi))
            - 1.5 * np.log(g)
            - (r ** 2) / (2.0 * g)
            - null_log
        )
        return float(np.exp(np.clip(val_log, -700.0, 700.0)))

    bf10, _ = integrate.quad(integrand, 0.0, np.inf, limit=250)
    return float(1.0 / bf10) if bf10 > 0 else float("inf")


def paired_contrast(a: np.ndarray, b: np.ndarray, family: str, name: str, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    df = n - 1
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    ci_t = t_crit * se

    if sd > 0:
        t_stat = mean / se
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df))
        dz = mean / sd
        j_corr = 1.0 - 3.0 / (4.0 * df - 1.0)
        hedges_gz = dz * j_corr
        _, p_shapiro = stats.shapiro(d)
    else:
        t_stat, p_t, hedges_gz, p_shapiro = float("nan"), 1.0, 0.0, 1.0

    nz = d[np.abs(d) > 1e-15]
    if len(nz) > 0:
        p_wilcox = exact_wilcoxon_p(d)
    else:
        p_wilcox = 1.0

    idx = RNG.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    boot_lo, boot_hi = np.percentile(boot_means, [2.5, 97.5])

    bf01 = jzs_bf01(t_stat, n) if np.isfinite(t_stat) else float("nan")
    bf10 = (1.0 / bf01) if (np.isfinite(bf01) and bf01 > 0) else float("nan")

    t_95 = float(stats.t.ppf(0.95, df))
    tost_min_margin = abs(mean) + t_95 * se

    return {
        "family": family,
        "contrast": name,
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "ci95_t_half": ci_t,
        "boot_ci95_lo": float(boot_lo),
        "boot_ci95_hi": float(boot_hi),
        "t_stat": float(t_stat),
        "p_paired_t": p_t,
        "p_wilcoxon": p_wilcox,
        "p_shapiro": float(p_shapiro),
        "hedges_gz": float(hedges_gz),
        "bf01": bf01,
        "bf10": bf10,
        "tost_min_margin_alpha05": float(tost_min_margin),
        "n_pos": int(np.sum(d > 0)),
        "n_neg": int(np.sum(d < 0)),
    }


def apply_multiple_testing(df: pd.DataFrame, group_col: str = "family") -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = np.nan
    df["p_bh_fdr"] = np.nan
    for fam, sub in df.groupby(group_col):
        pvals = sub["p_paired_t"].to_numpy(dtype=float)
        m = len(pvals)
        order = np.argsort(pvals)
        sorted_p = pvals[order]

        # holm step-down
        holm = np.empty(m)
        running_max = 0.0
        for rank, p in enumerate(sorted_p):
            adj = min(1.0, p * (m - rank))
            running_max = max(running_max, adj)
            holm[order[rank]] = running_max

        # bh step-up
        bh = np.empty(m)
        running_min = 1.0
        for rank in range(m - 1, -1, -1):
            adj = min(1.0, sorted_p[rank] * m / (rank + 1))
            running_min = min(running_min, adj)
            bh[order[rank]] = running_min

        df.loc[sub.index, "p_holm"] = holm
        df.loc[sub.index, "p_bh_fdr"] = bh
    return df


def tost_test(a: np.ndarray, b: np.ndarray, delta: float) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    df = n - 1
    mean = float(np.mean(d))
    se = float(np.std(d, ddof=1)) / np.sqrt(n)
    if se == 0.0:
        return 0.0 if abs(mean) < delta else 1.0
    t_upper = (mean - delta) / se
    t_lower = (mean + delta) / se
    p_upper = float(stats.t.cdf(t_upper, df))
    p_lower = float(stats.t.sf(t_lower, df))
    return max(p_upper, p_lower)


def aligned_series(df: pd.DataFrame, col: str) -> np.ndarray:
    s = df.set_index("seed").loc[SEEDS, col]
    return s.to_numpy(dtype=float)


def _gg_epsilon(Y_sk: np.ndarray) -> float:
    k = Y_sk.shape[1]
    if k <= 2:
        return 1.0
    S = np.cov(Y_sk, rowvar=False, ddof=1)
    S_dc = S - S.mean(axis=1, keepdims=True) - S.mean(axis=0, keepdims=True) + S.mean()
    num = float(np.trace(S_dc) ** 2)
    den = float((k - 1) * np.sum(S_dc ** 2))
    eps = num / den if den > 0 else 1.0
    return float(np.clip(eps, 1.0 / (k - 1), 1.0))


def two_way_rm_anova_new08(df8: pd.DataFrame, metric: str) -> dict:
    sub = df8[["seed", "timeout_reward", "epsilon_mode", metric]].copy()
    sub["timeout_reward"] = sub["timeout_reward"].astype(float)
    penalties = sorted(sub["timeout_reward"].unique())
    eps_modes = sorted(sub["epsilon_mode"].unique())
    n_s, a_lvl, b_lvl = len(SEEDS), len(penalties), len(eps_modes)

    Y = np.zeros((n_s, a_lvl, b_lvl), dtype=float)
    for i, sd in enumerate(SEEDS):
        for j, pen in enumerate(penalties):
            for k, em in enumerate(eps_modes):
                val = sub[(sub["seed"] == sd) & (sub["timeout_reward"] == pen) & (sub["epsilon_mode"] == em)][metric]
                assert len(val) == 1
                Y[i, j, k] = float(val.iloc[0])

    grand = Y.mean()
    m_s = Y.mean(axis=(1, 2), keepdims=True)
    m_a = Y.mean(axis=(0, 2), keepdims=True)
    m_b = Y.mean(axis=(0, 1), keepdims=True)
    m_ab = Y.mean(axis=0, keepdims=True)
    m_sa = Y.mean(axis=2, keepdims=True)
    m_sb = Y.mean(axis=1, keepdims=True)

    ss_a = float(np.sum((m_a - grand) ** 2) * n_s * b_lvl)
    ss_b = float(np.sum((m_b - grand) ** 2) * n_s * a_lvl)
    ss_ab = float(np.sum((m_ab - m_a - m_b + grand) ** 2) * n_s)

    ss_err_a = float(np.sum((m_sa - m_s - m_a + grand) ** 2) * b_lvl)
    ss_err_b = float(np.sum((m_sb - m_s - m_b + grand) ** 2) * a_lvl)
    ss_err_ab = float(np.sum((Y - m_sa - m_sb - m_ab + m_s + m_a + m_b - grand) ** 2))

    df_a, df_ea = a_lvl - 1, (n_s - 1) * (a_lvl - 1)
    df_b, df_eb = b_lvl - 1, (n_s - 1) * (b_lvl - 1)
    df_ab, df_eab = (a_lvl - 1) * (b_lvl - 1), (n_s - 1) * (a_lvl - 1) * (b_lvl - 1)

    eps_a = _gg_epsilon(Y.mean(axis=2))
    eps_ab = _gg_epsilon(Y[:, :, 1] - Y[:, :, 0])

    def f_pack(ss_eff, df_eff, ss_err, df_err, gg_eps=1.0):
        ms_eff = ss_eff / df_eff
        ms_err = ss_err / df_err
        f_val = ms_eff / ms_err if ms_err > 0 else float("inf")
        p_val = float(stats.f.sf(f_val, df_eff, df_err))
        p_gg = float(stats.f.sf(f_val, df_eff * gg_eps, df_err * gg_eps))
        eta_p2 = ss_eff / (ss_eff + ss_err) if (ss_eff + ss_err) > 0 else 0.0
        return {
            "df_eff": df_eff, "df_err": df_err, "F": float(f_val),
            "p": p_val, "gg_eps": float(gg_eps), "p_gg": p_gg,
            "partial_eta2": float(eta_p2),
        }

    weights = np.array([-3.0, -1.0, 1.0, 3.0])
    seed_means_by_pen = Y.mean(axis=2)
    lin_scores = seed_means_by_pen @ weights
    t_lin, p_lin = stats.ttest_1samp(lin_scores, 0.0)

    return {
        "metric": metric,
        "penalties": penalties,
        "epsilon_modes": eps_modes,
        "main_timeout_penalty": f_pack(ss_a, df_a, ss_err_a, df_ea, gg_eps=eps_a),
        "main_epsilon_mode": f_pack(ss_b, df_b, ss_err_b, df_eb, gg_eps=1.0),
        "interaction_pen_x_eps": f_pack(ss_ab, df_ab, ss_err_ab, df_eab, gg_eps=eps_ab),
        "linear_trend_penalty": {
            "t": float(t_lin),
            "p": float(p_lin),
            "mean_slope_per_unit_penalty": float(np.mean(
                [np.polyfit(penalties, seed_means_by_pen[i], 1)[0] for i in range(n_s)]
            )),
        },
    }


def main():
    df1 = pd.read_csv(RUNS / "new_01_frozen_q/new_01_frozen_q_per_seed.csv")
    df2 = pd.read_csv(RUNS / "new_02_frozen_mc/new_02_frozen_mc_per_seed.csv")
    df3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    df4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    df5 = pd.read_csv(RUNS / "new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv")
    df6 = pd.read_csv(RUNS / "new_06_win_register_off/new_06_win_register_off_per_seed.csv")
    df7 = pd.read_csv(RUNS / "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv")
    df8 = pd.read_csv(RUNS / "new_08_reward_x_epsilon/new_08_reward_x_epsilon_per_seed.csv")
    df9 = pd.read_csv(RUNS / "new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv")
    df10 = pd.read_csv(RUNS / "new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv")
    df11 = pd.read_csv(RUNS / "new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv")
    df12 = pd.read_csv(RUNS / "new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv")

    rows = []

    q10, mc10 = df1[df1["checkpoint"] == 10000], df2[df2["checkpoint"] == 10000]
    q500, mc500 = df1[df1["checkpoint"] == 500000], df2[df2["checkpoint"] == 500000]
    j500, f500 = df3[df3["checkpoint"] == 500000], df4[df4["checkpoint"] == 500000]
    bayes = df10[df10["policy"] == "bayes_sequential"]

    rows.append(paired_contrast(aligned_series(mc10, "fraudster_catch_rate"),
                                aligned_series(q10, "fraudster_catch_rate"), "A_staircase", "MC_minus_Q_10k_F"))
    rows.append(paired_contrast(aligned_series(mc500, "fraudster_catch_rate"),
                                aligned_series(q500, "fraudster_catch_rate"), "A_staircase", "MC_minus_Q_500k_F"))
    rows.append(paired_contrast(aligned_series(bayes, "fraudster_catch_rate"),
                                aligned_series(f500, "fraudster_catch_rate"), "A_staircase", "Bayes_minus_Fresh_500k_F"))
    for col, lbl in [
        ("fraudster_catch_rate", "Fresh_minus_Joint_500k_F"),
        ("timeout_rate", "Fresh_minus_Joint_500k_TO"),
        ("conditional_fraudster_rate", "Fresh_minus_Joint_500k_CondF"),
        ("mean_reward", "Fresh_minus_Joint_500k_Rew"),
        ("mean_accusations", "Fresh_minus_Joint_500k_Acc"),
        ("mean_observations", "Fresh_minus_Joint_500k_Obs"),
        ("mean_focuses", "Fresh_minus_Joint_500k_Foc"),
        ("mrk_FRAUDSTER_CONCEAL", "Fresh_minus_Joint_500k_FrdConceal"),
        ("mi_role_market_bin_bits", "Fresh_minus_Joint_500k_MI_Mrk"),
        ("mi_role_soc_rel_bits", "Fresh_minus_Joint_500k_MI_SocRel"),
    ]:
        rows.append(paired_contrast(aligned_series(f500, col), aligned_series(j500, col), "A_staircase", lbl))

    diag = df5[df5["is_self_play"]].set_index("inv_seed").loc[SEEDS]
    inv_off = df5[~df5["is_self_play"]].groupby("inv_seed").mean(numeric_only=True).loc[SEEDS]
    trd_off = df5[~df5["is_self_play"]].groupby("trd_seed").mean(numeric_only=True).loc[SEEDS]
    for col, lbl in [
        ("fraudster_catch_rate", "Diag_minus_InvOff_F"),
        ("timeout_rate", "Diag_minus_InvOff_TO"),
        ("conditional_fraudster_rate", "Diag_minus_InvOff_CondF"),
        ("mean_reward", "Diag_minus_InvOff_Rew"),
        ("mean_accusations", "Diag_minus_InvOff_Acc"),
        ("mean_focuses", "Diag_minus_InvOff_Foc"),
    ]:
        rows.append(paired_contrast(diag[col].to_numpy(), inv_off[col].to_numpy(), "B_crossplay", lbl))
    rows.append(paired_contrast(diag["fraudster_catch_rate"].to_numpy(),
                                trd_off["fraudster_catch_rate"].to_numpy(), "B_crossplay", "Diag_minus_TrdOff_F"))

    wr_off_25 = df6[df6["checkpoint"] == 25000]
    wr_on_25 = df3[df3["checkpoint"] == 25000]
    wr_off_500 = df6[df6["checkpoint"] == 500000]
    fa_500 = df7[df7["checkpoint"] == 500000]
    ou100 = df9[(df9["dynamics"] == "OU") & (df9["checkpoint"] == 100000)]
    iid100 = df9[(df9["dynamics"] == "IID") & (df9["checkpoint"] == 100000)]
    sta100 = df9[(df9["dynamics"] == "STATIC") & (df9["checkpoint"] == 100000)]

    rows.append(paired_contrast(aligned_series(wr_off_25, "conditional_fraudster_rate"),
                                aligned_series(wr_on_25, "conditional_fraudster_rate"), "C_controls", "WinReg_OFF_minus_ON_25k_CondF"))
    for col, lbl in [
        ("fraudster_catch_rate", "WinReg_OFF_minus_ON_500k_F"),
        ("conditional_fraudster_rate", "WinReg_OFF_minus_ON_500k_CondF"),
        ("mean_reward", "WinReg_OFF_minus_ON_500k_Rew"),
        ("trick_rew", "WinReg_OFF_minus_ON_500k_TrickRew"),
    ]:
        rows.append(paired_contrast(aligned_series(wr_off_500, col), aligned_series(j500, col), "C_controls", lbl))

    for col, lbl in [
        ("fraudster_catch_rate", "FixedAlpha_minus_Adap_500k_F"),
        ("conditional_fraudster_rate", "FixedAlpha_minus_Adap_500k_CondF"),
        ("mean_reward", "FixedAlpha_minus_Adap_500k_Rew"),
    ]:
        rows.append(paired_contrast(aligned_series(fa_500, col), aligned_series(j500, col), "C_controls", lbl))

    rows.append(paired_contrast(aligned_series(iid100, "fraudster_catch_rate"),
                                aligned_series(ou100, "fraudster_catch_rate"), "C_controls", "Dyn_IID_minus_OU_100k_F"))
    rows.append(paired_contrast(aligned_series(sta100, "fraudster_catch_rate"),
                                aligned_series(ou100, "fraudster_catch_rate"), "C_controls", "Dyn_STATIC_minus_OU_100k_F"))
    rows.append(paired_contrast(aligned_series(sta100, "mean_focuses"),
                                aligned_series(ou100, "mean_focuses"), "C_controls", "Dyn_STATIC_minus_OU_100k_Focuses"))

    abl_metrics = [
        ("fraudster_catch_rate", "F"),
        ("timeout_rate", "TO"),
        ("conditional_fraudster_rate", "CondF"),
        ("mean_reward", "Rew"),
        ("mean_focuses", "Focuses"),
        ("mrk_FRAUDSTER_CONCEAL", "FrdConceal"),
        ("mi_role_market_bin_bits", "MI_Mrk"),
        ("mi_role_soc_rel_bits", "MI_SocRel"),
    ]
    for abl in sorted(df11["ablation"].unique()):
        sub_a = df11[df11["ablation"] == abl]
        for col, short in abl_metrics:
            rows.append(paired_contrast(
                aligned_series(sub_a, col),
                aligned_series(ou100, col),
                f"E_ablation_{short}",
                f"{abl}__vs_OU100k__{short}",
            ))

    zeros = np.zeros(len(SEEDS), dtype=float)
    for col in [
        "delta_foc_F", "delta_foc_CondF", "delta_foc_Rew",
        "wr_cf_delta_F", "wr_cf_delta_Rew", "wr_cf_trk_soc_shift_js_bits",
        "frd_js_acc_vs_unacc_mrk", "frd_stealth_shift_CONCEAL",
    ]:
        rows.append(paired_contrast(aligned_series(df12, col), zeros, "F_diagnostics", col))

    res_df = pd.DataFrame(rows)
    res_df = apply_multiple_testing(res_df, group_col="family")

    mask_e = res_df["family"].str.startswith("E_ablation_")
    sub_e = res_df.loc[mask_e].copy()
    sub_e["global_e"] = "E_all_56"
    sub_e = apply_multiple_testing(sub_e, group_col="global_e")
    res_df["p_holm_global_new11"] = np.nan
    res_df["p_bh_global_new11"] = np.nan
    res_df.loc[mask_e, "p_holm_global_new11"] = sub_e["p_holm"].to_numpy()
    res_df.loc[mask_e, "p_bh_global_new11"] = sub_e["p_bh_fdr"].to_numpy()

    eq_specs = [
        ("WinReg OFF vs ON (500k F)", aligned_series(wr_off_500, "fraudster_catch_rate"), aligned_series(j500, "fraudster_catch_rate")),
        ("WinReg OFF vs ON (500k CondF)", aligned_series(wr_off_500, "conditional_fraudster_rate"), aligned_series(j500, "conditional_fraudster_rate")),
        ("Fixed vs Adaptive Alpha (500k F)", aligned_series(fa_500, "fraudster_catch_rate"), aligned_series(j500, "fraudster_catch_rate")),
        ("Fixed vs Adaptive Alpha (500k CondF)", aligned_series(fa_500, "conditional_fraudster_rate"), aligned_series(j500, "conditional_fraudster_rate")),
        ("Dynamics IID vs OU (100k F)", aligned_series(iid100, "fraudster_catch_rate"), aligned_series(ou100, "fraudster_catch_rate")),
        ("Dynamics STATIC vs OU (100k F)", aligned_series(sta100, "fraudster_catch_rate"), aligned_series(ou100, "fraudster_catch_rate")),
        ("Cross-Play Diag vs Off-Diag (CondF)", diag["conditional_fraudster_rate"].to_numpy(), inv_off["conditional_fraudster_rate"].to_numpy()),
        ("Focus Cost 1 vs OU@100k (F)", aligned_series(df11[df11["ablation"] == "focus_cost_1"], "fraudster_catch_rate"), aligned_series(ou100, "fraudster_catch_rate")),
    ]
    eq_rows = []
    for label, a, b in eq_specs:
        d = a - b
        t_stat = float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(len(d))))
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        t_95 = float(stats.t.ppf(0.95, len(d) - 1))
        eq_rows.append({
            "invariance_claim": label,
            "mean_diff_pp": float(100.0 * np.mean(d)),
            "sd_diff_pp": float(100.0 * np.std(d, ddof=1)),
            "tost_min_bound_pp": float(100.0 * (abs(np.mean(d)) + t_95 * se)),
            "tost_p_2pp": tost_test(a, b, 0.02),
            "tost_p_3pp": tost_test(a, b, 0.03),
            "tost_p_5pp": tost_test(a, b, 0.05),
            "jzs_bf01": jzs_bf01(t_stat, len(d)),
        })
    eq_df = pd.DataFrame(eq_rows)

    anova_08 = {
        m: two_way_rm_anova_new08(df8, m)
        for m in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward", "mean_focuses"]
    }

    res_df.to_csv(OUT / "study_01_contrasts_table.csv", index=False)
    eq_df.to_csv(OUT / "study_01_equivalence_tost.csv", index=False)
    (OUT / "study_01_anova_new08.json").write_text(json.dumps(anova_08, indent=2))
    (OUT / "study_01_statistical_armor.json").write_text(json.dumps({
        "n_contrasts": len(res_df),
        "n_shapiro_nonnormal_p05": int((res_df["p_shapiro"] < 0.05).sum()),
        "equivalence_tost": eq_rows,
        "anova_new08": anova_08,
    }, indent=2))

    print("\n=== STUDY 01: STATISTICAL ARMOR COMPLETE ===")
    print(f"Total contrasts analyzed: {len(res_df)} | Shapiro-Wilk p<0.05: {int((res_df['p_shapiro'] < 0.05).sum())}")
    print("\n--- Formal TOST Equivalence & JZS BF01 (Invariance Claims) ---")
    print(eq_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n--- new_08 Two-Way Repeated-Measures ANOVA (Timeout Penalty x Epsilon) ---")
    for m, res in anova_08.items():
        mp, me, inter, lin = res["main_timeout_penalty"], res["main_epsilon_mode"], res["interaction_pen_x_eps"], res["linear_trend_penalty"]
        print(
            f"{m:26s} | Pen F={mp['F']:6.2f} (p={mp['p']:.4g}, eta2={mp['partial_eta2']:.2f}) "
            f"| Eps F={me['F']:6.2f} (p={me['p']:.4g}, eta2={me['partial_eta2']:.2f}) "
            f"| Int F={inter['F']:5.2f} (p={inter['p']:.4g}) "
            f"| LinTrend t={lin['t']:+5.2f} (p={lin['p']:.4g})"
        )
    print("\n--- new_11 Ablations Surviving Global 56-Way Holm-Bonferroni (p_holm < 0.05) ---")
    sig56 = res_df[mask_e & (res_df["p_holm_global_new11"] < 0.05)][
        ["contrast", "mean_diff", "hedges_gz", "p_paired_t", "p_holm", "p_holm_global_new11", "bf10"]
    ]
    print(sig56.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
