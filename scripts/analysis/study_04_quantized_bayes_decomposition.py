#!/usr/bin/env python3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, InvAction, Role, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.multi_training import mk_row
from decoy.training import mk_dual_q
from experiments_new._common import MAIN_KWARGS, MATCHED_LATENT_STD, load_joint_checkpoint

RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
MODES = ["bayes_continuous", "bayes_3bin_seq", "bayes_15tuple_markov"]
N_EVAL = 2000


def _logsumexp(vals) -> float:
    m = max(vals)
    return float(m + math.log(sum(math.exp(v - m) for v in vals)))


def _log_norm_pdf(x: float, mu: float, var: float) -> float:
    return -0.5 * (math.log(2.0 * math.pi * var) + ((x - mu) ** 2) / var)


def _bin_log_prob_normal(b: int, mu: float, var: float) -> float:
    sd = math.sqrt(var)
    if b == -1:
        p = float(ndtr((-0.4 - mu) / sd))
    elif b == 0:
        p = float(ndtr((0.4 - mu) / sd) - ndtr((-0.4 - mu) / sd))
    elif b == 1:
        p = float(1.0 - ndtr((0.4 - mu) / sd))
    else:
        raise ValueError(f"Invalid bin: {b}")
    return math.log(max(p, 1e-15))


def make_bayes_policy(mode: str, env: DecoyEnv):
    buf = {"log_post": np.zeros(3, dtype=float), "last_step": 0}
    mu_f = float(env.fraud_mu)
    std_x = float(MATCHED_LATENT_STD)
    scales = (0.5, 1.0, 1.5)
    timeout_rew = float(env.inv_reward(None))

    def _update_sequential(quantized: bool):
        if env.step_count <= 1 and buf["last_step"] != 1:
            buf["log_post"] = np.zeros(3, dtype=float)
            buf["last_step"] = 0
        if env.step_count == buf["last_step"]:
            return
        buf["last_step"] = env.step_count

        ll_f = np.zeros(3, dtype=float)
        ll_0 = np.zeros(3, dtype=float)
        for i in TRADER_IDS:
            y = float(env.obs_hist[i][-1])
            obs_sig = env.obs_sig * (env.focus_noise_scale if env.last_focus_target == i else 1.0)
            obs_var = obs_sig ** 2
            if not quantized:
                ll_f[i] = _logsumexp([
                    _log_norm_pdf(y, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                    for sc in scales
                ])
                ll_0[i] = _logsumexp([
                    _log_norm_pdf(y, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                    for sc in scales
                ])
            else:
                b = env.disc_mrk(y)
                ll_f[i] = _logsumexp([
                    _bin_log_prob_normal(b, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                    for sc in scales
                ])
                ll_0[i] = _logsumexp([
                    _bin_log_prob_normal(b, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                    for sc in scales
                ])

        buf["log_post"] += (ll_f - ll_0)
        buf["log_post"] -= _logsumexp(buf["log_post"].tolist())

    def _markov_15tuple_probs(state: tuple) -> np.ndarray:
        foc_tgt = int(state[14])
        ll_f = np.zeros(3, dtype=float)
        ll_0 = np.zeros(3, dtype=float)
        for i in TRADER_IDS:
            curr_b = int(state[3 * i])
            seen = int(state[3 * i + 1])
            insp_b = int(state[3 * i + 2])
            obs_sig = env.obs_sig * (env.focus_noise_scale if foc_tgt == i else 1.0)
            obs_var = obs_sig ** 2

            lf = _logsumexp([
                _bin_log_prob_normal(curr_b, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                for sc in scales
            ])
            l0 = _logsumexp([
                _bin_log_prob_normal(curr_b, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                for sc in scales
            ])

            if seen > 0:
                insp_var = (env.obs_sig ** 2) / 2.0
                lf += _logsumexp([
                    _bin_log_prob_normal(insp_b, sc * mu_f, (sc * std_x) ** 2 + insp_var) - math.log(3.0)
                    for sc in scales
                ])
                l0 += _logsumexp([
                    _bin_log_prob_normal(insp_b, 0.0, (sc * std_x) ** 2 + insp_var) - math.log(3.0)
                    for sc in scales
                ])

            ll_f[i] = lf
            ll_0[i] = l0

        log_post = ll_f - ll_0
        log_post -= _logsumexp(log_post.tolist())
        return np.exp(log_post)

    def policy(state, acts):
        if mode == "bayes_continuous":
            _update_sequential(quantized=False)
            probs = np.exp(buf["log_post"])
        elif mode == "bayes_3bin_seq":
            _update_sequential(quantized=True)
            probs = np.exp(buf["log_post"])
        elif mode == "bayes_15tuple_markov":
            probs = _markov_15tuple_probs(state)
        else:
            raise ValueError(mode)

        accus = None if int(state[11]) == -1 else int(state[11])
        budget_clip = int(state[12])
        focus_charges = int(state[13])

        top = int(np.argmax(probs))
        p_top = float(probs[top])
        vote_ev_positive = (10.0 * p_top - 6.5 * (1.0 - p_top)) > timeout_rew

        if p_top >= 0.94:
            if accus == top and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            if budget_clip >= 2 and (InvAction.ACCUSE, top) in acts:
                return (InvAction.ACCUSE, top)

        if focus_charges > 0 and budget_clip >= 2 and (InvAction.FOCUS, top) in acts:
            return (InvAction.FOCUS, top)

        if budget_clip == 1:
            if accus == top and vote_ev_positive and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            return (InvAction.OBSERVE, top)

        if budget_clip == 2:
            if accus == top and p_top >= 0.85 and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            if vote_ev_positive and (InvAction.ACCUSE, top) in acts:
                return (InvAction.ACCUSE, top)
            return (InvAction.OBSERVE, top)

        if mode == "bayes_15tuple_markov":
            unseen = [i for i in TRADER_IDS if int(state[3 * i + 1]) == 0]
            if unseen:
                tgt = max(unseen, key=lambda i: probs[i])
                if (InvAction.OBSERVE, tgt) in acts:
                    return (InvAction.OBSERVE, tgt)

        return (InvAction.OBSERVE, top)

    return policy


def _run_seed(seed: int) -> list[dict]:
    ckpt = RUNS / "new_03_main_joint" / f"seed_{seed}" / "checkpoint_500000"
    _, mrk, soc, reg = load_joint_checkpoint(ckpt, seed=seed + 4000)
    total_eps = max(reg.episodes_seen, N_EVAL) if reg is not None else N_EVAL
    trd_mk = mk_dual_q(
        mrk, soc, eps=0.0, trick_advisor=reg,
        episode_no=0, total_episodes=total_eps,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )

    out_rows = []
    for m_idx, mode in enumerate(MODES):
        env = DecoyEnv(
            rng=np.random.default_rng(404_000_000 + m_idx * 10_000_000 + seed * 1_000),
            max_steps=MAIN_KWARGS["max_steps"],
            budget=MAIN_KWARGS["budget"],
            focus_cost=MAIN_KWARGS["focus_cost"],
            soc_shaping=MAIN_KWARGS["soc_shaping"],
            fraud_mu=MAIN_KWARGS["fraud_mu"],
            fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
            step_cost=MAIN_KWARGS["step_cost"],
        )
        pol = make_bayes_policy(mode, env)
        hist = []
        for ep_no in range(N_EVAL):
            inv_ep, trd_eps, outcome = run_multi(
                env, pol, trd_mk,
                state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
            )
            hist.append(mk_row(ep_no, env, inv_ep, trd_eps, outcome))

        n = len(hist)
        f_cnt = sum(1 for r in hist if r["outcome"] == "fraudster_caught")
        i_cnt = sum(1 for r in hist if r["outcome"] == "innocent_caught")
        t_cnt = sum(1 for r in hist if r["outcome"] == "trickster_caught")
        to_cnt = sum(1 for r in hist if r["outcome"] is None)
        dec = f_cnt + i_cnt + t_cnt

        out_rows.append({
            "policy": mode,
            "seed": seed,
            "n_eval": n,
            "fraudster_catch_rate": f_cnt / n,
            "innocent_catch_rate": i_cnt / n,
            "trickster_catch_rate": t_cnt / n,
            "timeout_rate": to_cnt / n,
            "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
            "mean_reward": float(np.mean([r["inv_rew"] for r in hist])),
            "mean_episode_length": float(np.mean([r["length"] for r in hist])),
            "mean_focuses": float(np.mean([r["focuses"] for r in hist])),
            "mean_observations": float(np.mean([r["observations"] for r in hist])),
            "mean_accusations": float(np.mean([r["accusations"] for r in hist])),
        })
    return out_rows


def paired_summary(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    ci = float(stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
    t_val, p_val = stats.ttest_rel(a, b) if sd > 0 else (float("nan"), 1.0)
    return {
        "mean_pp": 100.0 * mean, "ci95_pp": 100.0 * ci, "sd_pp": 100.0 * sd,
        "t": float(t_val), "p": float(p_val),
        "pos": int(np.sum(d > 0)), "neg": int(np.sum(d < 0)),
    }


def main():
    n_workers = min(len(SEEDS), os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed_rows in ex.map(_run_seed, SEEDS):
            rows.extend(seed_rows)

    df = pd.DataFrame(rows).sort_values(["policy", "seed"]).reset_index(drop=True)
    df.to_csv(OUT / "study_04_quantized_bayes_per_seed.csv", index=False)

    df10 = pd.read_csv(RUNS / "new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv")
    canon_b = df10[df10["policy"] == "bayes_sequential"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    repro_b = df[df["policy"] == "bayes_continuous"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    max_diff = float(np.max(np.abs(canon_b - repro_b)))
    assert max_diff < 0.01, f"Bayes alignment mismatch! max_diff={max_diff}"

    df3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    df4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    j500 = df3[df3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    f500 = df4[df4["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    b3 = df[df["policy"] == "bayes_3bin_seq"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    bm = df[df["policy"] == "bayes_15tuple_markov"].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()

    decomp = {
        "alignment_check_max_abs_diff_vs_new10": max_diff,
        "levels_mean_F": {
            "bayes_continuous_repro": float(repro_b.mean()),
            "bayes_continuous_new10": float(canon_b.mean()),
            "bayes_3bin_seq": float(b3.mean()),
            "bayes_15tuple_markov": float(bm.mean()),
            "fresh_BR_new04_500k": float(f500.mean()),
            "joint_IQL_new03_500k": float(j500.mean()),
        },
        "gaps_pp": {
            "1_quantization_loss__cont_minus_3bin": paired_summary(repro_b, b3),
            "2_markov_truncation__3bin_minus_15tuple": paired_summary(b3, bm),
            "3_freshBR_minus_15tuple_markov": paired_summary(f500, bm),
            "2plus3_rep_and_sample__3bin_minus_freshBR": paired_summary(b3, f500),
            "4_coadaptation_exploitability__freshBR_minus_joint": paired_summary(f500, j500),
            "total_gap__cont_minus_joint": paired_summary(repro_b, j500),
        },
    }
    (OUT / "study_04_error_decomposition.json").write_text(json.dumps(decomp, indent=2))

    print("\n=== STUDY 04: QUANTIZED BAYES & MULTI-WAY ERROR DECOMPOSITION COMPLETE ===")
    print(f"Alignment check vs new_10 bayes_sequential: max |diff| = {max_diff:.5f} (PASSED)")
    print("\n--- Observer Summary (10-Seed Means, 2,000 eps/seed) ---")
    cols = ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward", "mean_episode_length", "mean_focuses"]
    print(df.groupby("policy")[cols].mean().to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n--- Additive Error Decomposition (Percentage Points, 95% t-CI) ---")
    for k, v in decomp["gaps_pp"].items():
        print(f"{k:52s} | {v['mean_pp']:+6.2f} +/- {v['ci95_pp']:.2f} pp (t={v['t']:+6.2f}, p={v['p']:.3g}, {v['pos']}+/{v['neg']}-)")


if __name__ == "__main__":
    main()
