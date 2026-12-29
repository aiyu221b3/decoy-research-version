#!/usr/bin/env python3
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.spatial.distance import jensenshannon
from scipy.cluster.hierarchy import linkage, fcluster

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
RNG = np.random.default_rng(20261224)


def load_square_matrix(pairs_df: pd.DataFrame, col: str) -> np.ndarray:
    piv = pairs_df.pivot(index="inv_seed", columns="trd_seed", values=col)
    return piv.loc[SEEDS, SEEDS].to_numpy(dtype=float)


def variance_decomposition_with_perm(M: np.ndarray, n_perm: int = 10000) -> dict:
    K = M.shape[0]
    y = M.reshape(-1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    X_row = np.zeros((K * K, K - 1))
    X_col = np.zeros((K * K, K - 1))
    x_diag = np.zeros((K * K, 1))
    for i in range(K):
        for j in range(K):
            idx = i * K + j
            if i < K - 1:
                X_row[idx, i] = 1.0
            if j < K - 1:
                X_col[idx, j] = 1.0
            if i == j:
                x_diag[idx, 0] = 1.0

    ones = np.ones((K * K, 1))

    def r2_of(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        ss_res = float(np.sum((y - pred) ** 2))
        return 1.0 - ss_res / ss_tot, pred.reshape(K, K), beta

    r2_row, _, _ = r2_of(np.hstack([ones, X_row]))
    r2_col, _, _ = r2_of(np.hstack([ones, X_col]))
    r2_rc, pred_rc, _ = r2_of(np.hstack([ones, X_row, X_col]))
    r2_full, pred_full, beta_full = r2_of(np.hstack([ones, X_row, X_col, x_diag]))

    # exclude the diagonal
    off_mask = ~np.eye(K, dtype=bool).reshape(-1)
    X_add = np.hstack([ones, X_row, X_col])
    beta_off, *_ = np.linalg.lstsq(X_add[off_mask], y[off_mask], rcond=None)
    pred_off_add = (X_add @ beta_off).reshape(K, K)
    resid = M - pred_off_add
    diag_resid = np.diag(resid)

    obs_diag_gap = float(np.diag(M).mean() - M[~np.eye(K, dtype=bool)].mean())
    perm_gaps = np.empty(n_perm, dtype=float)
    off_bool = ~np.eye(K, dtype=bool)
    for p in range(n_perm):
        perm = RNG.permutation(K)
        Mp = M[:, perm]
        perm_gaps[p] = float(np.diag(Mp).mean() - Mp[off_bool].mean())
    p_perm_two_sided = float((np.sum(np.abs(perm_gaps) >= abs(obs_diag_gap)) + 1) / (n_perm + 1))

    return {
        "grand_mean": float(y.mean()),
        "diag_mean": float(np.diag(M).mean()),
        "offdiag_mean": float(M[off_bool].mean()),
        "obs_diag_minus_off": obs_diag_gap,
        "perm_p_two_sided": p_perm_two_sided,
        "r2_inv_main": float(r2_row),
        "r2_trd_main": float(r2_col),
        "r2_additive_inv_plus_trd": float(r2_rc),
        "r2_unique_diag_ambush": float(r2_full - r2_rc),
        "r2_residual_offdiag_interaction": float(1.0 - r2_full),
        "diag_residuals_by_seed": {str(sd): float(val) for sd, val in zip(SEEDS, diag_resid)},
        "n_negative_diag_residuals": int(np.sum(diag_resid < 0)),
        "residual_matrix": resid,
    }


def solve_zero_sum_nash(A: np.ndarray) -> dict:
    K = A.shape[0]
    shift = -float(A.min()) + 1.0
    Ap = A + shift

    res_p = optimize.linprog(np.ones(K), A_ub=-Ap.T, b_ub=-np.ones(K), bounds=(0, None), method="highs")
    res_q = optimize.linprog(-np.ones(K), A_ub=Ap, b_ub=np.ones(K), bounds=(0, None), method="highs")
    assert res_p.success and res_q.success, "LP failed"

    v_p = 1.0 / float(res_p.x.sum())
    p = res_p.x * v_p
    v_q = 1.0 / float(res_q.x.sum())
    q = res_q.x * v_q
    val_p = v_p - shift
    val_q = v_q - shift

    return {
        "value_inv": float(val_p),
        "duality_gap": float(abs(val_p - val_q)),
        "inv_support_size": int(np.sum(p > 1e-6)),
        "trd_support_size": int(np.sum(q > 1e-6)),
        "inv_mix": {str(sd): float(w) for sd, w in zip(SEEDS, p)},
        "trd_mix": {str(sd): float(w) for sd, w in zip(SEEDS, q)},
        "best_pure_inv_vs_uniform_trd": float(A.mean(axis=1).max()),
        "worst_pure_trd_vs_uniform_inv": float(A.mean(axis=0).min()),
    }


def alpharank_2pop(M_row: np.ndarray, M_col: np.ndarray, alpha: float = 10.0, m: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K1, K2 = M_row.shape
    N = K1 * K2
    P = np.zeros((N, N), dtype=float)
    eta = 1.0 / ((K1 - 1) + (K2 - 1))

    def rho(delta: float) -> float:
        x = alpha * delta
        if abs(x) < 1e-12:
            return 1.0 / m
        if x > 0:
            return float((1.0 - np.exp(-x)) / (1.0 - np.exp(-m * x)))
        return float(np.exp(np.clip((m - 1) * x, -700, 0)) * np.expm1(x) / np.expm1(m * x))

    for i in range(K1):
        for j in range(K2):
            s = i * K2 + j
            out = 0.0
            for ip in range(K1):
                if ip != i:
                    prob = eta * rho(M_row[ip, j] - M_row[i, j])
                    P[s, ip * K2 + j] = prob
                    out += prob
            for jp in range(K2):
                if jp != j:
                    prob = eta * rho(M_col[i, jp] - M_col[i, j])
                    P[s, i * K2 + jp] = prob
                    out += prob
            P[s, s] = max(0.0, 1.0 - out)

    pi = np.full(N, 1.0 / N, dtype=float)
    P_lazy = 0.5 * (P + np.eye(N))
    for _ in range(50000):
        pi_next = pi @ P_lazy
        if np.max(np.abs(pi_next - pi)) < 1e-13:
            pi = pi_next
            break
        pi = pi_next
    pi = np.maximum(pi, 0.0)
    pi /= pi.sum()
    joint = pi.reshape(K1, K2)
    return joint, joint.sum(axis=1), joint.sum(axis=0)


def main():
    df3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    df4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    df5 = pd.read_csv(RUNS / "new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv")
    df12 = pd.read_csv(RUNS / "new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv")

    M_F = load_square_matrix(df5, "fraudster_catch_rate")
    M_TO = load_square_matrix(df5, "timeout_rate")
    M_CondF = load_square_matrix(df5, "conditional_fraudster_rate")
    M_InvRew = load_square_matrix(df5, "mean_reward")
    M_FrdRew = load_square_matrix(df5, "fraud_rew")

    vdec = {}
    for name, M in [("fraudster_catch_rate", M_F), ("timeout_rate", M_TO),
                    ("conditional_fraudster_rate", M_CondF), ("mean_reward", M_InvRew)]:
        res = variance_decomposition_with_perm(M, n_perm=10000)
        resid_mat = res.pop("residual_matrix")
        vdec[name] = res
        if name == "fraudster_catch_rate":
            pd.DataFrame(resid_mat, index=[f"inv_{s}" for s in SEEDS],
                         columns=[f"trd_{s}" for s in SEEDS]).to_csv(OUT / "study_02_residual_matrix_F.csv")
        if name == "timeout_rate":
            pd.DataFrame(resid_mat, index=[f"inv_{s}" for s in SEEDS],
                         columns=[f"trd_{s}" for s in SEEDS]).to_csv(OUT / "study_02_residual_matrix_TO.csv")

    nash_F = solve_zero_sum_nash(M_F)
    nash_Rew = solve_zero_sum_nash(M_InvRew)

    ar_results = {}
    for alpha in [1.0, 10.0, 50.0, 200.0]:
        _, inv_m, trd_m = alpharank_2pop(M_F, -M_F, alpha=alpha, m=50)
        ar_results[f"zerosum_F_alpha_{int(alpha)}"] = {
            "inv_mass": {str(s): float(v) for s, v in zip(SEEDS, inv_m)},
            "trd_mass": {str(s): float(v) for s, v in zip(SEEDS, trd_m)},
        }
    for alpha in [0.5, 2.0, 10.0]:
        _, inv_m, trd_m = alpharank_2pop(M_InvRew, M_FrdRew, alpha=alpha, m=50)
        ar_results[f"generalsum_InvVsFrd_alpha_{alpha}"] = {
            "inv_mass": {str(s): float(v) for s, v in zip(SEEDS, inv_m)},
            "trd_mass": {str(s): float(v) for s, v in zip(SEEDS, trd_m)},
        }

    f500 = df4[df4["checkpoint"] == 500000].set_index("seed").loc[SEEDS]
    self_F = np.diag(M_F)
    pool_br_inv_F = M_F.max(axis=0)
    fresh_br_inv_F = f500["fraudster_catch_rate"].to_numpy(dtype=float)

    exploit_summary = {
        "mean_self_play_F": float(self_F.mean()),
        "mean_crossplay_pool_BR_F": float(pool_br_inv_F.mean()),
        "mean_pool_BR_gain_over_self_pp": float(100.0 * (pool_br_inv_F - self_F).mean()),
        "mean_fresh_BR_new04_F": float(fresh_br_inv_F.mean()),
        "mean_fresh_BR_gain_over_pool_BR_pp": float(100.0 * (fresh_br_inv_F - pool_br_inv_F).mean()),
        "mean_total_inv_exploitability_pp": float(100.0 * (fresh_br_inv_F - self_F).mean()),
    }

    j500 = df3[df3["checkpoint"] == 500000].set_index("seed").loc[SEEDS]
    d12 = df12.set_index("seed").loc[SEEDS]

    trd_mrk_cols = [
        "mrk_FRAUDSTER_NORMAL", "mrk_FRAUDSTER_CONCEAL", "mrk_FRAUDSTER_SIGNAL",
        "mrk_INNOCENT_NORMAL", "mrk_INNOCENT_CONCEAL", "mrk_INNOCENT_SIGNAL",
        "mrk_TRICKSTER_NORMAL", "mrk_TRICKSTER_CONCEAL", "mrk_TRICKSTER_SIGNAL",
    ]
    trd_soc_cols = [
        "soc_FRAUDSTER_NEUTRAL", "soc_FRAUDSTER_DEFEND", "soc_FRAUDSTER_ACCUSE", "soc_FRAUDSTER_SUPPORT", "soc_FRAUDSTER_SELF_DEFEND",
        "soc_INNOCENT_NEUTRAL", "soc_INNOCENT_DEFEND", "soc_INNOCENT_ACCUSE", "soc_INNOCENT_SUPPORT", "soc_INNOCENT_SELF_DEFEND",
        "soc_TRICKSTER_NEUTRAL", "soc_TRICKSTER_DEFEND", "soc_TRICKSTER_ACCUSE", "soc_TRICKSTER_SUPPORT", "soc_TRICKSTER_SELF_DEFEND",
    ]

    K = len(SEEDS)
    D_trd = np.zeros((K, K), dtype=float)
    simplex_groups = [
        trd_mrk_cols[0:3], trd_mrk_cols[3:6], trd_mrk_cols[6:9],
        trd_soc_cols[0:5], trd_soc_cols[5:10], trd_soc_cols[10:15],
    ]
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            dists = []
            for grp in simplex_groups:
                p = np.clip(j500.iloc[i][grp].to_numpy(dtype=float), 1e-12, 1.0)
                q = np.clip(j500.iloc[j][grp].to_numpy(dtype=float), 1e-12, 1.0)
                dists.append(float(jensenshannon(p, q, base=2.0) ** 2))
            D_trd[i, j] = float(np.mean(dists))

    off_idx = np.where(~np.eye(K, dtype=bool))
    gain_over_self = M_F - np.diag(M_F)[:, None]
    d_vec = D_trd[off_idx]
    g_vec = gain_over_self[off_idx]
    rho_raw, p_raw = stats.spearmanr(d_vec, g_vec)

    resid_F = pd.read_csv(OUT / "study_02_residual_matrix_F.csv", index_col=0).to_numpy(dtype=float)
    r_vec = resid_F[off_idx]
    rho_res, p_res = stats.spearmanr(d_vec, r_vec)

    n_mantel = 5000
    mantel_rhos = np.empty(n_mantel)
    for m_i in range(n_mantel):
        perm = RNG.permutation(K)
        Dp = D_trd[np.ix_(perm, perm)]
        mantel_rhos[m_i] = stats.spearmanr(Dp[off_idx], r_vec).statistic
    p_mantel = float((np.sum(np.abs(mantel_rhos) >= abs(rho_res)) + 1) / (n_mantel + 1))

    prof_cols = trd_mrk_cols + trd_soc_cols + ["mean_accusations", "mean_focuses", "mi_role_market_bin_bits"]
    X_prof = j500[prof_cols].to_numpy(dtype=float)
    X_std = (X_prof - X_prof.mean(axis=0)) / np.where(X_prof.std(axis=0) > 1e-12, X_prof.std(axis=0), 1.0)
    Z = linkage(X_std, method="ward")
    clusters_k2 = fcluster(Z, t=2, criterion="maxclust")
    clusters_k3 = fcluster(Z, t=3, criterion="maxclust")

    U, S, _ = np.linalg.svd(X_std, full_matrices=False)
    var_exp = (S ** 2) / np.sum(S ** 2)

    cluster_df = pd.DataFrame({
        "seed": SEEDS,
        "cluster_k2": clusters_k2,
        "cluster_k3": clusters_k3,
        "pc1": U[:, 0] * S[0],
        "pc2": U[:, 1] * S[1],
        "self_F": self_F,
        "inv_off_F": (M_F.sum(axis=1) - self_F) / (K - 1),
        "trd_off_F": (M_F.sum(axis=0) - self_F) / (K - 1),
        "fresh_BR_F": fresh_br_inv_F,
        "frd_conceal": j500["mrk_FRAUDSTER_CONCEAL"].to_numpy(),
        "frd_stealth_shift": d12["frd_stealth_shift_CONCEAL"].to_numpy(),
        "frd_js_acc_vs_unacc": d12["frd_js_acc_vs_unacc_mrk"].to_numpy(),
        "mi_mrk_bits": j500["mi_role_market_bin_bits"].to_numpy(),
    })
    cluster_df.to_csv(OUT / "study_02_seed_clusters.csv", index=False)

    payload = {
        "variance_decomposition": vdec,
        "meta_nash_F": nash_F,
        "meta_nash_InvRew": nash_Rew,
        "alpharank": ar_results,
        "exploitability_hierarchy": exploit_summary,
        "policy_distance_vs_crossplay": {
            "mean_interseed_trd_js_bits": float(d_vec.mean()),
            "spearman_dist_vs_gain_over_self": {"rho": float(rho_raw), "p": float(p_raw)},
            "spearman_dist_vs_residual_F": {"rho": float(rho_res), "p_naive": float(p_res), "p_mantel_5k": p_mantel},
        },
        "pca_var_explained_top3": [float(v) for v in var_exp[:3]],
    }
    (OUT / "study_02_metagame_crossplay.json").write_text(json.dumps(payload, indent=2))

    print("\n=== STUDY 02: META-GAME & CROSS-PLAY COMPLETE ===")
    for name, vd in vdec.items():
        print(
            f"{name:26s} | Diag-Off={vd['obs_diag_minus_off']:+.4f} (perm p={vd['perm_p_two_sided']:.4g}) "
            f"| R2_inv={vd['r2_inv_main']:.3f}, R2_trd={vd['r2_trd_main']:.3f}, "
            f"R2_diag={vd['r2_unique_diag_ambush']:.3f}, R2_resid={vd['r2_residual_offdiag_interaction']:.3f} "
            f"| neg_diag_resid={vd['n_negative_diag_residuals']}/10"
        )
    print("\n--- Meta-Nash & Exploitability Hierarchy ---")
    print(f"Meta-Nash (F): val={nash_F['value_inv']:.4f}, inv_supp={nash_F['inv_support_size']}, trd_supp={nash_F['trd_support_size']}")
    print(json.dumps(exploit_summary, indent=2))
    print("\n--- Policy Distance vs Cross-Play (Mantel Test) ---")
    print(json.dumps(payload["policy_distance_vs_crossplay"], indent=2))
    print("\n--- Seed Behavioral Clusters & PCA ---")
    print(cluster_df[["seed", "cluster_k2", "self_F", "inv_off_F", "trd_off_F", "fresh_BR_F", "frd_conceal", "frd_stealth_shift"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
