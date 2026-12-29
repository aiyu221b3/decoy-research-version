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
FAMS = ["OBSERVE", "FOCUS", "ACCUSE", "VOTE"]
FAM_IDX = {f: i for i, f in enumerate(FAMS)}
LESIONS = ["intact", "lesion_social", "lesion_focus_bit", "lesion_curr_market", "lesion_inspections"]
N_EVAL = 2000

ACTS = inv_action_space()
ACT_TO_IDX = {a: i for i, a in enumerate(ACTS)}


def load_fresh_inv(seed: int) -> QLearning:
    p = RUNS / "new_04_fresh_inv_500k" / f"seed_{seed}" / "checkpoint_500000" / "investigator_qtable.npy"
    raw = np.load(p, allow_pickle=True).item()
    inv = QLearning(actions=inv_action_space(), epsilon=0.0, rng=np.random.default_rng(seed + 6000))
    inv.q.update(raw)
    return inv


def state_legal_margin(inv: QLearning, state: tuple, acts: list) -> tuple[bool, float]:
    if state not in inv.q:
        return False, 0.0
    vec = np.asarray(inv.q[state], dtype=float).ravel()
    leg_idx = [ACT_TO_IDX[a] for a in acts]
    lvals = vec[leg_idx]
    if len(lvals) < 2:
        return True, 0.0
    part = np.partition(lvals, -2)
    return True, float(part[-1] - part[-2])


def apply_lesion(state: tuple, lesion: str) -> tuple:
    if lesion == "intact":
        return state
    s = list(state)
    if lesion == "lesion_social":
        s[9], s[10] = -1, -1
    elif lesion == "lesion_focus_bit":
        s[14] = -1
    elif lesion == "lesion_curr_market":
        s[0], s[3], s[6] = 0, 0, 0
    elif lesion == "lesion_inspections":
        s[1], s[2], s[4], s[5], s[7], s[8] = 0, 0, 0, 0, 0, 0
    else:
        raise ValueError(f"Unknown lesion: {lesion}")
    return tuple(s)


def run_forensics(inv: QLearning, mrk, soc, reg, seed: int, tag: str, lesion: str = "intact", n_eps: int = N_EVAL):
    tag_idx = {"joint_self": 1, "fresh_br": 2, "joint_xplay_partner": 3}[tag]
    les_idx = LESIONS.index(lesion)
    env = DecoyEnv(
        rng=np.random.default_rng(606_000_000 + tag_idx * 10_000_000 + les_idx * 1_000_000 + seed * 1_000),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    total_eps = max(reg.episodes_seen, n_eps) if reg is not None else n_eps
    trd_mk = mk_dual_q(
        mrk, soc, eps=0.0, trick_advisor=reg,
        episode_no=0, total_episodes=total_eps,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    base_pol = mk_inv(inv)

    trans_dec = np.zeros((4, 4), dtype=np.int64)
    trans_to = np.zeros((4, 4), dtype=np.int64)

    n_f = n_i = n_t = n_to = 0
    tot_rew = 0.0
    to_acc_counts, to_obs_counts, to_foc_counts = [], [], []
    dec_acc_counts, dec_obs_counts, dec_foc_counts = [], [], []
    to_acc_to_acc = to_total_trans = 0
    dec_acc_to_acc = dec_total_trans = 0
    seen_dec = unseen_dec = seen_to = unseen_to = 0
    m_dec_sum = m_to_sum = 0.0
    m_dec_n = m_to_n = 0

    for ep_no in range(n_eps):
        ep_fams = []
        ep_seen = []
        ep_margins = []

        def wrapped_pol(state, acts):
            st_in = apply_lesion(state, lesion)
            is_seen, margin = state_legal_margin(inv, st_in, acts)
            act = base_pol(st_in, acts)
            ep_fams.append(act[0].name)
            ep_seen.append(is_seen)
            ep_margins.append(margin)
            return act

        inv_ep, trd_eps, outcome = run_multi(
            env, wrapped_pol, trd_mk,
            state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
        )
        row = mk_row(ep_no, env, inv_ep, trd_eps, outcome)
        tot_rew += float(row["inv_rew"])

        out_str = row["outcome"]
        is_to = (out_str is None)
        if out_str == "fraudster_caught":
            n_f += 1
        elif out_str == "innocent_caught":
            n_i += 1
        elif out_str == "trickster_caught":
            n_t += 1
        else:
            n_to += 1

        c_acc = ep_fams.count("ACCUSE")
        c_obs = ep_fams.count("OBSERVE")
        c_foc = ep_fams.count("FOCUS")

        mat = trans_to if is_to else trans_dec
        for f1, f2 in zip(ep_fams[:-1], ep_fams[1:]):
            mat[FAM_IDX[f1], FAM_IDX[f2]] += 1
            if is_to:
                to_total_trans += 1
                if f1 == "ACCUSE" and f2 == "ACCUSE":
                    to_acc_to_acc += 1
            else:
                dec_total_trans += 1
                if f1 == "ACCUSE" and f2 == "ACCUSE":
                    dec_acc_to_acc += 1

        if is_to:
            to_acc_counts.append(c_acc)
            to_obs_counts.append(c_obs)
            to_foc_counts.append(c_foc)
            for s_flag, mg in zip(ep_seen, ep_margins):
                if s_flag:
                    seen_to += 1
                    m_to_sum += mg
                    m_to_n += 1
                else:
                    unseen_to += 1
        else:
            dec_acc_counts.append(c_acc)
            dec_obs_counts.append(c_obs)
            dec_foc_counts.append(c_foc)
            for s_flag, mg in zip(ep_seen, ep_margins):
                if s_flag:
                    seen_dec += 1
                    m_dec_sum += mg
                    m_dec_n += 1
                else:
                    unseen_dec += 1

    decisive = n_f + n_i + n_t
    to_arr = np.asarray(to_acc_counts, dtype=float)
    tot_steps = seen_dec + unseen_dec + seen_to + unseen_to
    tot_unseen = unseen_dec + unseen_to

    rec = {
        "agent_tag": tag,
        "lesion": lesion,
        "seed": seed,
        "n_eval": n_eps,
        "fraudster_catch_rate": n_f / n_eps,
        "timeout_rate": n_to / n_eps,
        "conditional_fraudster_rate": (n_f / decisive) if decisive > 0 else float("nan"),
        "mean_reward": tot_rew / n_eps,
        "unseen_step_rate_all": (tot_unseen / tot_steps) if tot_steps > 0 else float("nan"),
        "unseen_step_rate_dec": (unseen_dec / (seen_dec + unseen_dec)) if (seen_dec + unseen_dec) > 0 else float("nan"),
        "unseen_step_rate_to": (unseen_to / (seen_to + unseen_to)) if (seen_to + unseen_to) > 0 else float("nan"),
        "visited_margin_dec": (m_dec_sum / m_dec_n) if m_dec_n > 0 else float("nan"),
        "visited_margin_to": (m_to_sum / m_to_n) if m_to_n > 0 else float("nan"),
        "dec_mean_acc": float(np.mean(dec_acc_counts)) if dec_acc_counts else float("nan"),
        "dec_mean_obs": float(np.mean(dec_obs_counts)) if dec_obs_counts else float("nan"),
        "dec_mean_foc": float(np.mean(dec_foc_counts)) if dec_foc_counts else float("nan"),
        "to_mean_acc": float(np.mean(to_acc_counts)) if to_acc_counts else float("nan"),
        "to_mean_obs": float(np.mean(to_obs_counts)) if to_obs_counts else float("nan"),
        "to_mean_foc": float(np.mean(to_foc_counts)) if to_foc_counts else float("nan"),
        "to_frac_passive_zero_acc": float(np.mean(to_arr == 0)) if len(to_arr) else float("nan"),
        "to_frac_thrash_2plus_acc": float(np.mean(to_arr >= 2)) if len(to_arr) else float("nan"),
        "to_frac_heavy_thrash_5plus_acc": float(np.mean(to_arr >= 5)) if len(to_arr) else float("nan"),
        "to_acc_to_acc_trans_frac": (to_acc_to_acc / to_total_trans) if to_total_trans > 0 else float("nan"),
        "dec_acc_to_acc_trans_frac": (dec_acc_to_acc / dec_total_trans) if dec_total_trans > 0 else float("nan"),
    }
    return rec, trans_dec, trans_to


def _run_seed(idx_s: int):
    sd = SEEDS[idx_s]
    ckpt_self = RUNS / "new_03_main_joint" / f"seed_{sd}" / "checkpoint_500000"
    inv_j, mrk_s, soc_s, reg_s = load_joint_checkpoint(ckpt_self, seed=sd + 6100)
    inv_f = load_fresh_inv(sd)

    sd_other = SEEDS[(idx_s + 1) % len(SEEDS)]
    ckpt_other = RUNS / "new_03_main_joint" / f"seed_{sd_other}" / "checkpoint_500000"
    _, mrk_o, soc_o, reg_o = load_joint_checkpoint(ckpt_other, seed=sd + 6200)

    seed_rows = []
    seed_trans = {}
    for les in LESIONS:
        r_j, td_j, tt_j = run_forensics(inv_j, mrk_s, soc_s, reg_s, sd, "joint_self", lesion=les)
        seed_rows.append(r_j)
        if les == "intact":
            seed_trans["joint_self_dec"] = td_j
            seed_trans["joint_self_to"] = tt_j

        r_f, td_f, tt_f = run_forensics(inv_f, mrk_s, soc_s, reg_s, sd, "fresh_br", lesion=les)
        seed_rows.append(r_f)
        if les == "intact":
            seed_trans["fresh_br_dec"] = td_f
            seed_trans["fresh_br_to"] = tt_f

    r_x, td_x, tt_x = run_forensics(inv_j, mrk_o, soc_o, reg_o, sd, "joint_xplay_partner", lesion="intact")
    seed_rows.append(r_x)
    seed_trans["joint_xplay_dec"] = td_x
    seed_trans["joint_xplay_to"] = tt_x

    return seed_rows, seed_trans


def norm_rows(mat: np.ndarray) -> pd.DataFrame:
    row_sums = mat.sum(axis=1, keepdims=True)
    probs = np.divide(mat, row_sums, out=np.zeros_like(mat, dtype=float), where=row_sums > 0)
    return pd.DataFrame(probs, index=FAMS, columns=FAMS)


def main():
    n_workers = min(len(SEEDS), os.cpu_count() or 4)
    rows = []
    trans_agg = {
        k: np.zeros((4, 4), dtype=np.int64)
        for k in ["joint_self_dec", "joint_self_to", "joint_xplay_dec", "joint_xplay_to", "fresh_br_dec", "fresh_br_to"]
    }

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s_rows, s_trans in ex.map(_run_seed, range(len(SEEDS))):
            rows.extend(s_rows)
            for k in trans_agg:
                trans_agg[k] += s_trans[k]

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "study_06_forensics_and_lesions.csv", index=False)

    df3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    df4 = pd.read_csv(RUNS / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
    c_j = df3[df3["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    c_f = df4[df4["checkpoint"] == 500000].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    r_j = df[(df["agent_tag"] == "joint_self") & (df["lesion"] == "intact")].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    r_f = df[(df["agent_tag"] == "fresh_br") & (df["lesion"] == "intact")].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    assert abs(float(np.mean(r_j - c_j))) < 0.015, f"Joint alignment mismatch: {np.mean(r_j - c_j)}"
    assert abs(float(np.mean(r_f - c_f))) < 0.015, f"Fresh alignment mismatch: {np.mean(r_f - c_f)}"

    trans_json = {}
    for key, mat in trans_agg.items():
        df_m = norm_rows(mat)
        df_m.to_csv(OUT / f"study_06_trans_{key}.csv")
        trans_json[key] = df_m.round(4).to_dict()
    (OUT / "study_06_transitions.json").write_text(json.dumps(trans_json, indent=2))

    delta_rows = []
    for tag in ["joint_self", "fresh_br"]:
        base = df[(df["agent_tag"] == tag) & (df["lesion"] == "intact")].set_index("seed").loc[SEEDS]
        for les in LESIONS[1:]:
            sub = df[(df["agent_tag"] == tag) & (df["lesion"] == les)].set_index("seed").loc[SEEDS]
            for metric in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "unseen_step_rate_all"]:
                d = sub[metric].to_numpy() - base[metric].to_numpy()
                t_val, p_val = stats.ttest_rel(sub[metric].to_numpy(), base[metric].to_numpy())
                delta_rows.append({
                    "agent_tag": tag,
                    "lesion": les,
                    "metric": metric,
                    "mean_delta": float(np.mean(d)),
                    "sd_delta": float(np.std(d, ddof=1)),
                    "t": float(t_val),
                    "p": float(p_val),
                    "pos": int(np.sum(d > 0)),
                    "neg": int(np.sum(d < 0)),
                })
    df_deltas = pd.DataFrame(delta_rows)
    df_deltas.to_csv(OUT / "study_06_lesion_deltas.csv", index=False)

    print("\n=== STUDY 06: TIMEOUT FORENSICS & CAUSAL CHANNEL LESIONS COMPLETE ===")
    print(f"Alignment checks PASSED | Joint diff={100*np.mean(r_j - c_j):+.2f} pp | Fresh BR diff={100*np.mean(r_f - c_f):+.2f} pp")
    print("\n--- Part A: Intact Timeout Forensics & Visited Q-Margins (10-Seed Means) ---")
    intact = df[df["lesion"] == "intact"]
    cols_a = [
        "fraudster_catch_rate", "timeout_rate", "unseen_step_rate_dec", "unseen_step_rate_to",
        "visited_margin_dec", "visited_margin_to",
        "to_mean_acc", "to_mean_obs", "to_frac_passive_zero_acc", "to_frac_thrash_2plus_acc",
        "to_frac_heavy_thrash_5plus_acc", "to_acc_to_acc_trans_frac",
    ]
    print(intact.groupby("agent_tag")[cols_a].mean().T.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Part A2: Action Transition Matrix in TIMEOUT Episodes (Joint Self-Play) ---")
    print(norm_rows(trans_agg["joint_self_to"]).to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Part A3: Action Transition Matrix in DECISIVE Episodes (Joint Self-Play) ---")
    print(norm_rows(trans_agg["joint_self_dec"]).to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Part B: Causal Channel Lesions (Delta vs Intact, 10 Seeds) ---")
    piv_d = df_deltas.pivot_table(index=["agent_tag", "lesion"], columns="metric", values="mean_delta")
    print(piv_d[["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "unseen_step_rate_all"]].to_string(float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
