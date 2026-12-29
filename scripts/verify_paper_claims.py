import json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis._exact_wilcoxon import exact_wilcoxon_p

ROOT = "results/new_runs"
OUT_JSON = "results/audit/paper_claims_verified.json"

def paired_stats(a, b=None):
    d = np.asarray(a, dtype=float) if b is None else (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci95 = t_crit * se
    if sd == 0.0:
        t_stat, p_t = (0.0 if mean == 0.0 else float(np.sign(mean) * np.inf)), (1.0 if mean == 0.0 else 0.0)
        p_w = exact_wilcoxon_p(d)
    else:
        t_res = stats.ttest_1samp(d, 0.0)
        t_stat, p_t = float(t_res.statistic), float(t_res.pvalue)
        try:
            p_w = exact_wilcoxon_p(d)
        except ValueError:
            p_w = 1.0
    pos = int(np.sum(d > 0))
    neg = int(np.sum(d < 0))
    return {
        "n": n, "mean": mean, "sd": sd, "ci95_hw": float(ci95),
        "t": t_stat, "p_t": p_t, "p_wilcoxon": p_w,
        "pos_count": pos, "neg_count": neg,
    }

def mean_ci(x):
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    hw = float(stats.t.ppf(0.975, df=n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci95_hw": hw}

df1 = pd.read_csv(f"{ROOT}/new_01_frozen_q/new_01_frozen_q_per_seed.csv")
df2 = pd.read_csv(f"{ROOT}/new_02_frozen_mc/new_02_frozen_mc_per_seed.csv")
df3 = pd.read_csv(f"{ROOT}/new_03_main_joint/new_03_main_joint_per_seed.csv")
df4 = pd.read_csv(f"{ROOT}/new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
df5 = pd.read_csv(f"{ROOT}/new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv")
s5  = json.load(open(f"{ROOT}/new_05_crossplay_10x10/new_05_summary.json"))
mat5_f  = pd.read_csv(f"{ROOT}/new_05_crossplay_10x10/matrix_fraudster_catch_rate.csv", index_col=0)
mat5_to = pd.read_csv(f"{ROOT}/new_05_crossplay_10x10/matrix_timeout_rate.csv", index_col=0)
mat5_c  = pd.read_csv(f"{ROOT}/new_05_crossplay_10x10/matrix_conditional_fraudster_rate.csv", index_col=0)
mat5_r  = pd.read_csv(f"{ROOT}/new_05_crossplay_10x10/matrix_mean_reward.csv", index_col=0)
df6 = pd.read_csv(f"{ROOT}/new_06_win_register_off/new_06_win_register_off_per_seed.csv")
df7 = pd.read_csv(f"{ROOT}/new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv")
df8 = pd.read_csv(f"{ROOT}/new_08_reward_x_epsilon/new_08_reward_x_epsilon_per_seed.csv")
df9 = pd.read_csv(f"{ROOT}/new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv")
df10 = pd.read_csv(f"{ROOT}/new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv")
df11 = pd.read_csv(f"{ROOT}/new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv")
df12 = pd.read_csv(f"{ROOT}/new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv")

results = {}
failures = []

def assert_claim(cid, cond, statement):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {cid}: {statement}")
    if not cond:
        failures.append(f"{cid}: {statement}")

print("=================================================================")
print("FORMAL PROGRAMMATIC VERIFICATION OF ALL PAPER CLAIMS")
print("=================================================================")

print("\n[CLAIM 1] Stationary Ceiling (01, 02) & Bayes Upper Bound (10)")
d1_500 = df1[df1.checkpoint == 500000].set_index("seed").sort_index()
d2_500 = df2[df2.checkpoint == 500000].set_index("seed").sort_index()
d1_10  = df1[df1.checkpoint == 10000].set_index("seed").sort_index()
d2_10  = df2[df2.checkpoint == 10000].set_index("seed").sort_index()
mc_minus_q_10  = paired_stats(d2_10["fraudster_catch_rate"], d1_10["fraudster_catch_rate"])
mc_minus_q_500 = paired_stats(d2_500["fraudster_catch_rate"], d1_500["fraudster_catch_rate"])
bayes = df10[df10.policy == "bayes_sequential"].set_index("seed").sort_index()
heur  = df10[df10.policy == "heuristic_max_mean"].set_index("seed").sort_index()
rand  = df10[df10.policy == "random_legal"].set_index("seed").sort_index()

results["claim_1_stationary_and_bayes"] = {
    "frozen_q_500k_F": mean_ci(d1_500["fraudster_catch_rate"]),
    "frozen_mc_500k_F": mean_ci(d2_500["fraudster_catch_rate"]),
    "mc_minus_q_10k_F": mc_minus_q_10,
    "mc_minus_q_500k_F": mc_minus_q_500,
    "bayes_F": mean_ci(bayes["fraudster_catch_rate"]),
    "bayes_len": mean_ci(bayes["mean_episode_length"]),
    "heuristic_F": mean_ci(heur["fraudster_catch_rate"]),
    "heuristic_len": mean_ci(heur["mean_episode_length"]),
    "random_legal_F": mean_ci(rand["fraudster_catch_rate"]),
}
assert_claim("C1a", d1_500["fraudster_catch_rate"].mean() > 0.995 and d2_500["fraudster_catch_rate"].mean() > 0.995,
             f"Frozen Q ({d1_500['fraudster_catch_rate'].mean():.4f}) & Frozen MC ({d2_500['fraudster_catch_rate'].mean():.4f}) both exceed 99.5%.")
assert_claim("C1b", mc_minus_q_10["mean"] < 0 and mc_minus_q_10["p_t"] < 0.05 and mc_minus_q_500["mean"] > 0 and mc_minus_q_500["p_t"] < 0.01,
             f"TD-vs-MC crossover verified: 10k MC-Q={mc_minus_q_10['mean']:+.4f} (p={mc_minus_q_10['p_t']:.3g}), 500k MC-Q={mc_minus_q_500['mean']:+.4f} (p={mc_minus_q_500['p_t']:.3g}).")
assert_claim("C1c", bayes["fraudster_catch_rate"].mean() > 0.999 and bayes["mean_episode_length"].mean() < heur["mean_episode_length"].mean(),
             f"Bayes reaches {bayes['fraudster_catch_rate'].mean():.4f} F in {bayes['mean_episode_length'].mean():.2f} steps vs Heuristic {heur['fraudster_catch_rate'].mean():.4f} in {heur['mean_episode_length'].mean():.2f} steps.")

print("\n[CLAIM 2] Co-Adaptive Exploitability Gap & Mechanism (04 vs 03)")
d3_500 = df3[df3.checkpoint == 500000].set_index("seed").sort_index()
d4_500 = df4[df4.checkpoint == 500000].set_index("seed").sort_index()
gap_f    = paired_stats(d4_500["fraudster_catch_rate"], d3_500["fraudster_catch_rate"])
gap_to   = paired_stats(d4_500["timeout_rate"], d3_500["timeout_rate"])
gap_c    = paired_stats(d4_500["conditional_fraudster_rate"], d3_500["conditional_fraudster_rate"])
gap_rew  = paired_stats(d4_500["mean_reward"], d3_500["mean_reward"])
gap_acc  = paired_stats(d4_500["mean_accusations"], d3_500["mean_accusations"])
gap_obs  = paired_stats(d4_500["mean_observations"], d3_500["mean_observations"])
gap_conc = paired_stats(d4_500["mrk_FRAUDSTER_CONCEAL"], d3_500["mrk_FRAUDSTER_CONCEAL"])
gap_mi   = paired_stats(d4_500["mi_role_market_bin_bits"], d3_500["mi_role_market_bin_bits"])

results["claim_2_exploitability_gap"] = {
    "joint_500k_F": mean_ci(d3_500["fraudster_catch_rate"]),
    "joint_500k_CondF": mean_ci(d3_500["conditional_fraudster_rate"]),
    "joint_500k_TO": mean_ci(d3_500["timeout_rate"]),
    "joint_500k_Rew": mean_ci(d3_500["mean_reward"]),
    "fresh_500k_F": mean_ci(d4_500["fraudster_catch_rate"]),
    "fresh_500k_CondF": mean_ci(d4_500["conditional_fraudster_rate"]),
    "fresh_500k_TO": mean_ci(d4_500["timeout_rate"]),
    "fresh_500k_Rew": mean_ci(d4_500["mean_reward"]),
    "paired_fresh_minus_joint": {
        "F": gap_f, "TO": gap_to, "CondF": gap_c, "Rew": gap_rew,
        "accusations": gap_acc, "observations": gap_obs,
        "fraudster_conceal": gap_conc, "mi_market_bits": gap_mi,
    }
}
assert_claim("C2a", gap_f["mean"] > 0.14 and gap_f["p_t"] < 1e-6 and gap_f["pos_count"] == 10,
             f"Fresh Inv beats Joint by {gap_f['mean']:+.4f} +/- {gap_f['ci95_hw']:.4f} F (10/10 seeds, p={gap_f['p_t']:.2e}).")
assert_claim("C2b", gap_to["mean"] < -0.10 and gap_to["p_t"] < 1e-5 and gap_c["mean"] > 0.03 and gap_c["p_t"] < 1e-4,
             f"Fresh Inv cuts TO by {gap_to['mean']:+.4f} (p={gap_to['p_t']:.2e}) and raises CondF by {gap_c['mean']:+.4f} (p={gap_c['p_t']:.2e}).")
assert_claim("C2c", gap_acc["mean"] < -2.0 and gap_obs["mean"] > 0.5 and gap_conc["mean"] < -0.05 and gap_mi["mean"] > 0.02,
             f"Ambush mechanism verified: acc {gap_acc['mean']:+.2f}, obs {gap_obs['mean']:+.2f}, Frd CONCEAL {gap_conc['mean']:+.4f} (p={gap_conc['p_t']:.3g}), MI_Y {gap_mi['mean']:+.4f} (p={gap_mi['p_t']:.3g}).")

print("\n[CLAIM 3] Partner-Specific Co-Adaptation in 10x10 Cross-Play (05)")
diag_f = np.diag(mat5_f.values)
inv_off_f = np.array([np.delete(mat5_f.values[i], i).mean() for i in range(10)])
trd_off_f = np.array([np.delete(mat5_f.values[:, j], j).mean() for j in range(10)])
diag_to = np.diag(mat5_to.values)
inv_off_to = np.array([np.delete(mat5_to.values[i], i).mean() for i in range(10)])
diag_c = np.diag(mat5_c.values)
inv_off_c = np.array([np.delete(mat5_c.values[i], i).mean() for i in range(10)])
diag_r = np.diag(mat5_r.values)
inv_off_r = np.array([np.delete(mat5_r.values[i], i).mean() for i in range(10)])

cp_f_inv  = paired_stats(diag_f, inv_off_f)
cp_f_trd  = paired_stats(diag_f, trd_off_f)
cp_to_inv = paired_stats(diag_to, inv_off_to)
cp_c_inv  = paired_stats(diag_c, inv_off_c)
cp_r_inv  = paired_stats(diag_r, inv_off_r)
inv_row_sd = float(s5["fraudster_catch_rate"]["variance_decomposition"]["inv_row_sd"])
trd_col_sd = float(s5["fraudster_catch_rate"]["variance_decomposition"]["trd_col_sd"])

results["claim_3_crossplay"] = {
    "diag_F": mean_ci(diag_f),
    "offdiag_F_mean": float(s5["fraudster_catch_rate"]["off_diagonal_all_pairs"]["mean"]),
    "paired_diag_minus_inv_off_F": cp_f_inv,
    "paired_diag_minus_trd_off_F": cp_f_trd,
    "paired_diag_minus_inv_off_TO": cp_to_inv,
    "paired_diag_minus_inv_off_CondF": cp_c_inv,
    "paired_diag_minus_inv_off_Rew": cp_r_inv,
    "inv_row_sd": inv_row_sd, "trd_col_sd": trd_col_sd, "sd_ratio": inv_row_sd / trd_col_sd,
}
assert_claim("C3a", cp_f_inv["mean"] < -0.02 and cp_f_inv["p_t"] < 0.001 and cp_f_inv["neg_count"] == 10,
             f"Off-diag beats diag by {-cp_f_inv['mean']:+.4f} F (10/10 inv seeds, p={cp_f_inv['p_t']:.2e}; trd p={cp_f_trd['p_t']:.3g}).")
assert_claim("C3b", cp_to_inv["mean"] > 0.02 and cp_to_inv["p_t"] < 0.001 and cp_c_inv["p_t"] > 0.05,
             f"Counter-specialization is timeout-driven: Diag-Off TO={cp_to_inv['mean']:+.4f} (p={cp_to_inv['p_t']:.2e}), CondF diff={cp_c_inv['mean']:+.4f} (p={cp_c_inv['p_t']:.3f}, n.s.).")
assert_claim("C3c", inv_row_sd > 1.5 * trd_col_sd,
             f"InvRowSD ({inv_row_sd:.4f}) is {inv_row_sd/trd_col_sd:.2f}x TrdColSD ({trd_col_sd:.4f}).")

print("\n[CLAIM 4] WinRegister Ablation: Early Friction, Asymptotic Invariance & Trickster Flip (06 vs 03)")
d3_25  = df3[df3.checkpoint == 25000].set_index("seed").sort_index()
d6_25  = df6[df6.checkpoint == 25000].set_index("seed").sort_index()
d6_500 = df6[df6.checkpoint == 500000].set_index("seed").sort_index()
wr_25_c   = paired_stats(d6_25["conditional_fraudster_rate"], d3_25["conditional_fraudster_rate"])
wr_500_f  = paired_stats(d6_500["fraudster_catch_rate"], d3_500["fraudster_catch_rate"])
wr_500_c  = paired_stats(d6_500["conditional_fraudster_rate"], d3_500["conditional_fraudster_rate"])
wr_500_r  = paired_stats(d6_500["mean_reward"], d3_500["mean_reward"])
wr_500_tk = paired_stats(d6_500["trick_rew"], d3_500["trick_rew"])

results["claim_4_win_register"] = {
    "25k_off_minus_on_CondF": wr_25_c,
    "500k_off_minus_on_F": wr_500_f,
    "500k_off_minus_on_CondF": wr_500_c,
    "500k_off_minus_on_Rew": wr_500_r,
    "500k_off_minus_on_trick_rew": wr_500_tk,
}
assert_claim("C4a", wr_25_c["mean"] < 0 and wr_25_c["p_t"] < 0.05,
             f"Early 25k friction under WR OFF: CondF diff={wr_25_c['mean']:+.4f} (p={wr_25_c['p_t']:.3f}).")
assert_claim("C4b", wr_500_f["p_t"] > 0.20 and wr_500_c["p_t"] > 0.20 and wr_500_r["p_t"] > 0.20,
             f"500k Inv invariance: F diff={wr_500_f['mean']:+.4f} (p={wr_500_f['p_t']:.3f}), CondF diff={wr_500_c['mean']:+.4f} (p={wr_500_c['p_t']:.3f}).")
assert_claim("C4c", wr_500_tk["mean"] < -3.0 and wr_500_tk["p_t"] < 1e-10 and wr_500_tk["neg_count"] == 10,
             f"Trickster welfare flip: WR OFF - ON = {wr_500_tk['mean']:+.3f} (10/10 seeds, p={wr_500_tk['p_t']:.2e}).")

print("\n[CLAIM 5] Fixed-Alpha Control Invariance (07 vs 03)")
d7_500 = df7[df7.checkpoint == 500000].set_index("seed").sort_index()
fa_f = paired_stats(d7_500["fraudster_catch_rate"], d3_500["fraudster_catch_rate"])
fa_c = paired_stats(d7_500["conditional_fraudster_rate"], d3_500["conditional_fraudster_rate"])
fa_r = paired_stats(d7_500["mean_reward"], d3_500["mean_reward"])
results["claim_5_fixed_alpha"] = {"500k_fixed_minus_adaptive_F": fa_f, "CondF": fa_c, "Rew": fa_r}
assert_claim("C5a", fa_f["p_t"] > 0.05 and fa_c["p_t"] > 0.05 and fa_r["p_t"] > 0.05,
             f"Fixed alpha=0.10 n.s. vs adaptive at 500k: F={fa_f['mean']:+.4f} (p={fa_f['p_t']:.3f}), CondF={fa_c['mean']:+.4f} (p={fa_c['p_t']:.3f}), Rew={fa_r['mean']:+.3f} (p={fa_r['p_t']:.3f}).")

print("\n[CLAIM 6] Timeout Penalty x Exploration Schedule Sweep (08)")
df8["timeout_pen"] = df8["condition"].str.extract(r"timeout_(-?\d+)").astype(int)
df8["eps_mode"] = df8["condition"].str.extract(r"epsilon_(\w+)")
piv8_f = df8.pivot_table(index=["timeout_pen", "seed"], columns="eps_mode", values="fraudster_catch_rate")
piv8_to = df8.pivot_table(index=["timeout_pen", "seed"], columns="eps_mode", values="timeout_rate")
eps_diff_f = paired_stats(piv8_f["fixed"], piv8_f["scheduled"])
to_pen_0  = df8[df8["timeout_pen"] == 0].groupby("seed")["timeout_rate"].mean()
to_pen_m3 = df8[df8["timeout_pen"] == -3].groupby("seed")["timeout_rate"].mean()
pen_to_diff = paired_stats(to_pen_m3, to_pen_0)
cond8_summary = {c: {"F": mean_ci(g["fraudster_catch_rate"]), "TO": mean_ci(g["timeout_rate"]), "CondF": mean_ci(g["conditional_fraudster_rate"])}
                 for c, g in df8.groupby("condition")}
results["claim_6_reward_x_epsilon"] = {
    "by_condition": cond8_summary,
    "pooled_fixed_minus_scheduled_F": eps_diff_f,
    "timeout_pen_m3_minus_0_TO": pen_to_diff,
}
assert_claim("C6a", pen_to_diff["mean"] < 0 and pen_to_diff["p_t"] < 0.05,
             f"Harsher timeout penalty (-3 vs 0) reduces TO rate by {pen_to_diff['mean']:+.4f} (p={pen_to_diff['p_t']:.3g}).")
assert_claim("C6b", eps_diff_f["n"] == 40 and np.isfinite(eps_diff_f["mean"]),
             f"Pooled Fixed vs Scheduled eps (n=40 pairs): F diff={eps_diff_f['mean']:+.4f} (p={eps_diff_f['p_t']:.3g}) | canonical timeout_-1_scheduled F={cond8_summary['timeout_-1__epsilon_scheduled']['F']['mean']:.4f}.")

print("\n[CLAIM 7] Market Dynamics Robustness: OU vs IID vs STATIC (09)")
d9_100 = df9[df9.checkpoint == 100000]
ou_100  = d9_100[d9_100.dynamics == "OU"].set_index("seed").sort_index()
iid_100 = d9_100[d9_100.dynamics == "IID"].set_index("seed").sort_index()
sta_100 = d9_100[d9_100.dynamics == "STATIC"].set_index("seed").sort_index()
iid_vs_ou = paired_stats(iid_100["fraudster_catch_rate"], ou_100["fraudster_catch_rate"])
sta_vs_ou = paired_stats(sta_100["fraudster_catch_rate"], ou_100["fraudster_catch_rate"])
sta_vs_iid = paired_stats(sta_100["fraudster_catch_rate"], iid_100["fraudster_catch_rate"])
results["claim_7_dynamics"] = {
    "OU_100k_F": mean_ci(ou_100["fraudster_catch_rate"]),
    "IID_100k_F": mean_ci(iid_100["fraudster_catch_rate"]),
    "STATIC_100k_F": mean_ci(sta_100["fraudster_catch_rate"]),
    "IID_minus_OU_F": iid_vs_ou,
    "STATIC_minus_OU_F": sta_vs_ou,
    "STATIC_minus_IID_F": sta_vs_iid,
}
assert_claim("C7a", iid_vs_ou["p_t"] > 0.05 and sta_vs_ou["p_t"] > 0.05 and sta_vs_iid["p_t"] > 0.05,
             f"Dynamics invariance at 100k: OU={ou_100['fraudster_catch_rate'].mean():.4f}, IID={iid_100['fraudster_catch_rate'].mean():.4f} (p={iid_vs_ou['p_t']:.3f}), STATIC={sta_100['fraudster_catch_rate'].mean():.4f} (p={sta_vs_ou['p_t']:.3f}).")

print("\n[CLAIM 8] Causal Mechanics & Payoff Ablations (11 vs 09 OU_100k)")
abl_out = {}
for abl in ["focus_cost_1", "oracle_targets_true", "fraud_stealth_scale_0", "fraud_greedy_scale_2",
            "inv_rew_asymmetric_high_risk", "inv_rew_aggressive_low_pen", "inv_rew_step_cost_020"]:
    g = df11[df11.ablation == abl].set_index("seed").sort_index()
    abl_out[abl] = {
        "F": paired_stats(g["fraudster_catch_rate"], ou_100["fraudster_catch_rate"]),
        "TO": paired_stats(g["timeout_rate"], ou_100["timeout_rate"]),
        "CondF": paired_stats(g["conditional_fraudster_rate"], ou_100["conditional_fraudster_rate"]),
        "focuses": paired_stats(g["mean_focuses"], ou_100["mean_focuses"]),
        "frd_conceal": paired_stats(g["mrk_FRAUDSTER_CONCEAL"], ou_100["mrk_FRAUDSTER_CONCEAL"]),
        "mi_market": paired_stats(g["mi_role_market_bin_bits"], ou_100["mi_role_market_bin_bits"]),
        "mi_social": paired_stats(g["mi_role_soc_rel_bits"], ou_100["mi_role_soc_rel_bits"]),
    }
results["claim_8_ablations_vs_OU100k"] = abl_out

s0 = abl_out["fraud_stealth_scale_0"]
s2 = abl_out["fraud_greedy_scale_2"]
assert_claim("C8a", s0["F"]["mean"] < -0.10 and s0["F"]["p_t"] < 1e-4 and s2["F"]["mean"] > 0.08 and s2["F"]["p_t"] < 1e-3,
             f"Profit-vs-stealth F ladder verified: scale0-OU={s0['F']['mean']:+.4f} (p={s0['F']['p_t']:.2e}), scale2-OU={s2['F']['mean']:+.4f} (p={s2['F']['p_t']:.2e}).")
assert_claim("C8b", s0["frd_conceal"]["mean"] > 0.20 and s0["frd_conceal"]["p_t"] < 0.01 and s2["frd_conceal"]["mean"] < -0.10 and s2["frd_conceal"]["p_t"] < 0.01,
             f"Fraudster CONCEAL strictly monotone: scale0={s0['frd_conceal']['mean']:+.4f} (p={s0['frd_conceal']['p_t']:.3g}), scale2={s2['frd_conceal']['mean']:+.4f} (p={s2['frd_conceal']['p_t']:.3g}).")
assert_claim("C8c", s0["mi_market"]["mean"] < -0.05 and s0["mi_market"]["p_t"] < 0.001 and s2["mi_market"]["mean"] > 0.04 and s2["mi_market"]["p_t"] < 0.001,
             f"Market MI strictly monotone: scale0={s0['mi_market']['mean']:+.4f} (p={s0['mi_market']['p_t']:.2e}), scale2={s2['mi_market']['mean']:+.4f} (p={s2['mi_market']['p_t']:.2e}).")
orc = abl_out["oracle_targets_true"]
assert_claim("C8d", orc["mi_social"]["mean"] > 0.03 and orc["mi_social"]["p_t"] < 1e-4,
             f"oracle_targets=True leaks role into social channel: MI_soc diff={orc['mi_social']['mean']:+.4f} bits (p={orc['mi_social']['p_t']:.2e}).")
hi = abl_out["inv_rew_asymmetric_high_risk"]
lo = abl_out["inv_rew_aggressive_low_pen"]
sc = abl_out["inv_rew_step_cost_020"]
assert_claim("C8e", hi["TO"]["mean"] > 0 and hi["TO"]["p_t"] < 0.05 and hi["focuses"]["mean"] > 0 and hi["focuses"]["p_t"] < 0.01,
             f"High-risk penalty raises caution: TO={hi['TO']['mean']:+.4f} (p={hi['TO']['p_t']:.3f}), focuses={hi['focuses']['mean']:+.3f} (p={hi['focuses']['p_t']:.3g}).")
assert_claim("C8f", lo["TO"]["mean"] < 0 and lo["TO"]["p_t"] < 0.05 and lo["focuses"]["mean"] < 0 and lo["focuses"]["p_t"] < 0.01,
             f"Aggressive low penalty cuts caution: TO={lo['TO']['mean']:+.4f} (p={lo['TO']['p_t']:.3f}), focuses={lo['focuses']['mean']:+.3f} (p={lo['focuses']['p_t']:.3g}).")
assert_claim("C8g", sc["focuses"]["mean"] < -0.20 and sc["focuses"]["p_t"] < 0.001 and sc["TO"]["mean"] < 0 and sc["TO"]["p_t"] < 0.01 and sc["F"]["mean"] > 0 and sc["F"]["p_t"] < 0.05,
             f"Step cost (-0.20) cuts focuses ({sc['focuses']['mean']:+.3f}, p={sc['focuses']['p_t']:.2e}) & TO ({sc['TO']['mean']:+.4f}, p={sc['TO']['p_t']:.3g}) while raising F ({sc['F']['mean']:+.4f}, p={sc['F']['p_t']:.3f}).")

print("\n[CLAIM 9] Behavioral & Counterfactual Diagnostics (12)")
foc_f   = paired_stats(df12["delta_foc_F"])
foc_rew = paired_stats(df12["delta_foc_Rew"])
wr_cf_f = paired_stats(df12["wr_cf_delta_F"])
wr_cf_js = paired_stats(df12["wr_cf_trk_soc_shift_js_bits"])
frd_js   = paired_stats(df12["frd_js_acc_vs_unacc_mrk"])
frd_sgn  = paired_stats(df12["frd_stealth_shift_CONCEAL"])
results["claim_9_diagnostics"] = {
    "delta_foc_F": foc_f, "delta_foc_Rew": foc_rew,
    "wr_cf_delta_F": wr_cf_f, "wr_cf_trk_soc_shift_js_bits": wr_cf_js,
    "frd_js_acc_vs_unacc_mrk": frd_js, "frd_stealth_shift_CONCEAL": frd_sgn,
}
assert_claim("C9a", foc_f["mean"] > 0.03 and foc_f["p_t"] < 0.001 and foc_f["pos_count"] == 10,
             f"FOCUS is causally vital: +{foc_f['mean']:.4f} F (10/10 seeds, p={foc_f['p_t']:.2e}), +{foc_rew['mean']:.3f} Rew (p={foc_rew['p_t']:.2e}).")
assert_claim("C9b", wr_cf_js["mean"] > 0 and wr_cf_js["p_t"] < 0.01 and wr_cf_js["pos_count"] == 10,
             f"WinRegister eval counterfactual shifts Trickster social policy: JS={wr_cf_js['mean']:.4f} bits (10/10 seeds, p={wr_cf_js['p_t']:.3g}), dF={wr_cf_f['mean']:+.4f} (p={wr_cf_f['p_t']:.3g}).")
assert_claim("C9c", frd_js["mean"] > 0.02 and frd_js["p_t"] < 0.05 and frd_js["pos_count"] == 10 and frd_sgn["mean"] > 0.15 and frd_sgn["p_t"] < 0.001 and frd_sgn["pos_count"] == 10,
             f"Fraudster state-conditioned stealth (fixed obs[1]): unsigned JS={frd_js['mean']:.4f} bits (10/10 seeds, p={frd_js['p_t']:.3g}), signed CONCEAL shift={frd_sgn['mean']:+.4f} (10/10 seeds, p={frd_sgn['p_t']:.3g}).")

os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)

print("\n=================================================================")
if not failures:
    print(f"Experiment 01–12 contrast checks passed -> {OUT_JSON}")
    sys.exit(0)
else:
    print(f"CLAIM VERIFICATION FAILED ({len(failures)} failures):")
    for fl in failures:
        print(" -", fl)
    sys.exit(1)
