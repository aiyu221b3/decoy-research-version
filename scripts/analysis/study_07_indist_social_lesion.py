#!/usr/bin/env python3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv
from decoy.multi_runner import run_multi
from decoy.multi_training import mk_row
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, mk_dual_q, mk_inv
from experiments_new._common import MAIN_KWARGS, load_joint_checkpoint

RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
N_EVAL = 2000


def load_fresh_inv(seed: int) -> QLearning:
    p = RUNS / "new_04_fresh_inv_500k" / f"seed_{seed}" / "checkpoint_500000" / "investigator_qtable.npy"
    raw = np.load(p, allow_pickle=True).item()
    inv = QLearning(actions=inv_action_space(), epsilon=0.0, rng=np.random.default_rng(seed + 7000))
    inv.q.update(raw)
    return inv


def eval_condition(inv: QLearning, mrk, soc, reg, seed: int, tag: str, mode: str,
                   soc_pool: list | None = None, n_eps: int = N_EVAL):
    tag_idx = {"joint_self": 1, "fresh_br": 2}[tag]
    mode_idx = {"intact": 0, "permute_social_indist": 1, "permute_social_kind_only": 2}[mode]

    env = DecoyEnv(
        rng=np.random.default_rng(707_000_000 + tag_idx * 10_000_000 + seed * 1_000),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    perm_rng = np.random.default_rng(808_000_000 + tag_idx * 10_000_000 + mode_idx * 100_000 + seed)

    total_eps = max(reg.episodes_seen, n_eps) if reg is not None else n_eps
    trd_mk = mk_dual_q(
        mrk, soc, eps=0.0, trick_advisor=reg,
        episode_no=0, total_episodes=total_eps,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    base_pol = mk_inv(inv)

    observed_tokens = []
    if soc_pool is not None:
        pool_arr = np.asarray(soc_pool, dtype=int)
        n_pool = len(pool_arr)
    else:
        pool_arr, n_pool = None, 0

    n_f = n_i = n_t = n_to = 0
    tot_rew = 0.0
    tot_steps = unseen_steps = soc_active_steps = 0

    for ep_no in range(n_eps):
        def wrapped_pol(state, acts):
            nonlocal tot_steps, unseen_steps, soc_active_steps
            st_in = state
            if int(state[9]) != -1:
                soc_active_steps += 1
                if mode == "intact":
                    observed_tokens.append((int(state[9]), int(state[10])))
                elif mode == "permute_social_indist" and n_pool > 0:
                    tok = pool_arr[int(perm_rng.integers(n_pool))]
                    s = list(state)
                    s[9], s[10] = int(tok[0]), int(tok[1])
                    st_in = tuple(s)
                elif mode == "permute_social_kind_only" and n_pool > 0:
                    if int(state[10]) != -1:
                        non_neut = pool_arr[pool_arr[:, 1] != -1, 0]
                        if len(non_neut) > 0:
                            s = list(state)
                            s[9] = int(non_neut[int(perm_rng.integers(len(non_neut)))])
                            st_in = tuple(s)

            tot_steps += 1
            if st_in not in inv.q:
                unseen_steps += 1
            return base_pol(st_in, acts)

        inv_ep, trd_eps, outcome = run_multi(
            env, wrapped_pol, trd_mk,
            state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
        )
        row = mk_row(ep_no, env, inv_ep, trd_eps, outcome)
        tot_rew += float(row["inv_rew"])
        out_str = row["outcome"]
        if out_str == "fraudster_caught":
            n_f += 1
        elif out_str == "innocent_caught":
            n_i += 1
        elif out_str == "trickster_caught":
            n_t += 1
        else:
            n_to += 1

    decisive = n_f + n_i + n_t
    rec = {
        "agent_tag": tag,
        "mode": mode,
        "seed": seed,
        "n_eval": n_eps,
        "fraudster_catch_rate": n_f / n_eps,
        "timeout_rate": n_to / n_eps,
        "conditional_fraudster_rate": (n_f / decisive) if decisive > 0 else float("nan"),
        "mean_reward": tot_rew / n_eps,
        "unseen_step_rate_all": (unseen_steps / tot_steps) if tot_steps > 0 else float("nan"),
        "soc_active_step_frac": (soc_active_steps / tot_steps) if tot_steps > 0 else float("nan"),
        "n_empirical_soc_tokens": len(observed_tokens) if mode == "intact" else n_pool,
    }
    return rec, observed_tokens


def _run_seed(sd: int) -> list[dict]:
    ckpt = RUNS / "new_03_main_joint" / f"seed_{sd}" / "checkpoint_500000"
    inv_j, mrk, soc, reg = load_joint_checkpoint(ckpt, seed=sd + 7100)
    inv_f = load_fresh_inv(sd)

    rows = []
    for tag, inv in [("joint_self", inv_j), ("fresh_br", inv_f)]:
        r_intact, pool = eval_condition(inv, mrk, soc, reg, sd, tag, mode="intact")
        rows.append(r_intact)
        for m in ["permute_social_indist", "permute_social_kind_only"]:
            r_perm, _ = eval_condition(inv, mrk, soc, reg, sd, tag, mode=m, soc_pool=pool)
            rows.append(r_perm)
    return rows


def main():
    n_workers = min(len(SEEDS), os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s_rows in ex.map(_run_seed, SEEDS):
            rows.extend(s_rows)

    df = pd.DataFrame(rows).sort_values(["agent_tag", "mode", "seed"]).reset_index(drop=True)
    df.to_csv(OUT / "study_07_indist_social_lesion.csv", index=False)

    delta_rows = []
    for tag in ["joint_self", "fresh_br"]:
        base = df[(df["agent_tag"] == tag) & (df["mode"] == "intact")].set_index("seed").loc[SEEDS]
        for mode in ["permute_social_indist", "permute_social_kind_only"]:
            sub = df[(df["agent_tag"] == tag) & (df["mode"] == mode)].set_index("seed").loc[SEEDS]
            for metric in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward", "unseen_step_rate_all"]:
                d = sub[metric].to_numpy() - base[metric].to_numpy()
                sd_d = float(np.std(d, ddof=1))
                ci95 = float(stats.t.ppf(0.975, len(d) - 1) * sd_d / np.sqrt(len(d)))
                t_val, p_val = stats.ttest_rel(sub[metric].to_numpy(), base[metric].to_numpy()) if sd_d > 0 else (float("nan"), 1.0)
                delta_rows.append({
                    "agent_tag": tag,
                    "mode": mode,
                    "metric": metric,
                    "mean_delta": float(np.mean(d)),
                    "ci95_delta": ci95,
                    "t": float(t_val),
                    "p": float(p_val),
                    "pos": int(np.sum(d > 0)),
                    "neg": int(np.sum(d < 0)),
                })

    df_d = pd.DataFrame(delta_rows)
    df_d.to_csv(OUT / "study_07_indist_social_deltas.csv", index=False)
    (OUT / "study_07_indist_social_summary.json").write_text(json.dumps(delta_rows, indent=2))

    print("\n=== STUDY 07: IN-DISTRIBUTION SOCIAL PERMUTATION LESION COMPLETE ===")
    print("\n--- Absolute Means (10 Seeds, 2,000 eps/seed) ---")
    cols = ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "unseen_step_rate_all", "soc_active_step_frac"]
    print(df.groupby(["agent_tag", "mode"])[cols].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Paired Deltas (Permuted minus Intact) ---")
    piv = df_d.pivot_table(index=["agent_tag", "mode"], columns="metric", values="mean_delta")
    print(piv[["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "unseen_step_rate_all"]].to_string(float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
