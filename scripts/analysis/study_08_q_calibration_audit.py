#!/usr/bin/env python3
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv
from decoy.multi_runner import run_multi
from decoy.training import mk_dual_q
from experiments_new._common import (
    MAIN_KWARGS, RESULTS_ROOT, SEEDS, _eval_shell, load_joint_checkpoint, summarize_seeds,
)

DEEP_DIR = ROOT / "results" / "deep_studies"
DEEP_DIR.mkdir(parents=True, exist_ok=True)
N_EVAL = 2_000
GAMMA = MAIN_KWARGS["gamma"]


def _action_kind(action) -> str:
    head = action[0] if isinstance(action, tuple) and len(action) > 0 else action
    s = getattr(head, "name", str(head)).upper()
    for k in ("ACCUSE", "OBSERVE", "FOCUS", "VOTE"):
        if k in s:
            return k
    return s


def _lookup_q(agent, state, action):
    q = agent.q
    if (state, action) in q:
        val = q[(state, action)]
        if not isinstance(val, (dict, list, np.ndarray)):
            return float(val), True
    if state in q:
        entry = q[state]
        if isinstance(entry, dict):
            if action in entry:
                return float(entry[action]), True
            return 0.0, False
        if isinstance(entry, (np.ndarray, list, tuple)):
            act_map = getattr(agent, "action_to_idx", None) or getattr(agent, "_a2i", None)
            if isinstance(act_map, dict) and action in act_map:
                return float(entry[act_map[action]]), True
            acts = getattr(agent, "actions", None)
            if acts is not None:
                try:
                    return float(entry[acts.index(action)]), True
                except ValueError:
                    pass
    if hasattr(agent, "get_q"):
        try:
            return float(agent.get_q(state, action)), (state in q)
        except Exception:
            pass
    return 0.0, False


def _is_timeout_outcome(outcome) -> bool:
    s = getattr(outcome, "name", str(outcome)).upper()
    if any(k in s for k in ("TIME", "EXHAUST", "HORIZON", "LIMIT", "DRAW", "NONE", "UNRESOLVED")):
        return True
    if any(k in s for k in ("FRAUD", "INNOCENT", "TRICK")):
        return False
    return True


def _audit_one_seed(job) -> dict:
    tag, ckpt_dir_s, trd_ckpt_dir_s, seed, tag_idx = job
    ckpt_dir = Path(ckpt_dir_s)
    trd_ckpt_dir = Path(trd_ckpt_dir_s) if trd_ckpt_dir_s else None

    if trd_ckpt_dir is None or trd_ckpt_dir == ckpt_dir:
        inv_loaded, mrk_loaded, soc_loaded, reg = load_joint_checkpoint(ckpt_dir, seed=0)
    else:
        inv_loaded, mrk_loaded, soc_loaded, reg = load_joint_checkpoint(trd_ckpt_dir, seed=0)
        q_candidates = [ckpt_dir / "inv_qtable.npy", ckpt_dir / "q_table.npy"] + sorted(ckpt_dir.glob("*inv*.npy")) + sorted(ckpt_dir.glob("*.npy"))
        q_file = next((f for f in q_candidates if f.exists()), None)
        if q_file is None:
            raise FileNotFoundError(f"No investigator .npy table in {ckpt_dir}")
        inv_loaded.q = np.load(q_file, allow_pickle=True).item()

    rng_root = np.random.SeedSequence(188_000_000 + tag_idx * 100_000 + seed)
    kids = rng_root.spawn(8)

    env = DecoyEnv(
        rng=np.random.default_rng(kids[0]),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    inv_shell = _eval_shell(inv_loaded, np.random.default_rng(kids[1]))
    mrk_shells = {r: _eval_shell(m, np.random.default_rng(kids[2 + i])) for i, (r, m) in enumerate(mrk_loaded.items())}
    soc_shells = {r: _eval_shell(s, np.random.default_rng(kids[5 + i])) for i, (r, s) in enumerate(soc_loaded.items())}
    total_reg_eps = max(reg.episodes_seen, 100_000) if reg is not None else 100_000
    trd_mk = mk_dual_q(
        mrk_shells, soc_shells, eps=0.0, trick_advisor=reg,
        episode_no=0, total_episodes=total_reg_eps,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )

    init_budget = int(MAIN_KWARGS["budget"])
    focus_cost = int(MAIN_KWARGS["focus_cost"])

    n_fraud, n_to = 0, 0
    seen_outcomes = set()
    all_q, all_g = [], []
    n_seen, n_total = 0, 0
    b3_acc_q, b3_acc_g = [], []
    b3_to_acc_q, b3_to_acc_g = [], []
    blow_to_acc_q, blow_to_acc_g = [], []
    to_acc_next_acc, to_acc_next_tot = 0, 0
    tot_acc, tot_obs = 0, 0

    for _ in range(N_EVAL):
        rem_budget = init_budget
        step_budgets = []

        def pol(state, acts):
            nonlocal rem_budget
            step_budgets.append(rem_budget)
            act = inv_shell.act(state, epsilon=0.0, available_actions=acts)
            kind = _action_kind(act)
            rem_budget -= (focus_cost if kind == "FOCUS" else 1)
            return act

        inv_ep, _, outcome = run_multi(
            env, pol, trd_mk, state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
        )
        out_s = getattr(outcome, "name", str(outcome)).upper()
        seen_outcomes.add(out_s)
        is_to = _is_timeout_outcome(outcome)
        if "FRAUD" in out_s:
            n_fraud += 1
        if is_to:
            n_to += 1

        trs = inv_ep.transitions
        G = 0.0
        returns = [0.0] * len(trs)
        for t in range(len(trs) - 1, -1, -1):
            G = float(trs[t].reward) + GAMMA * G
            returns[t] = G

        kinds = [_action_kind(tr.action) for tr in trs]
        for t, tr in enumerate(trs):
            k = kinds[t]
            if k == "ACCUSE":
                tot_acc += 1
            elif k == "OBSERVE":
                tot_obs += 1
            qv, seen = _lookup_q(inv_loaded, tr.observation, tr.action)
            gt = returns[t]
            all_q.append(qv)
            all_g.append(gt)
            n_total += 1
            if seen:
                n_seen += 1

            b = step_budgets[t]
            if k == "ACCUSE":
                if b >= 3:
                    b3_acc_q.append(qv); b3_acc_g.append(gt)
                    if is_to:
                        b3_to_acc_q.append(qv); b3_to_acc_g.append(gt)
                elif is_to:
                    blow_to_acc_q.append(qv); blow_to_acc_g.append(gt)
                if is_to and t + 1 < len(kinds):
                    to_acc_next_tot += 1
                    if kinds[t + 1] == "ACCUSE":
                        to_acc_next_acc += 1

    def _arr_stats(qs, gs):
        if not qs:
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
        qa, ga = np.asarray(qs, dtype=float), np.asarray(gs, dtype=float)
        diff = qa - ga
        return (float(np.mean(qa)), float(np.mean(ga)), float(np.mean(diff)),
                float(np.mean(np.abs(diff))), float(np.mean(qa > 0.0)), len(qs))

    aq, ag, abias, amae, _, _ = _arr_stats(all_q, all_g)
    b3q, b3g, b3bias, _, b3pos, b3n = _arr_stats(b3_acc_q, b3_acc_g)
    tq, tg, tbias, tmae, tpos, tn = _arr_stats(b3_to_acc_q, b3_to_acc_g)
    lq, lg, lbias, _, lpos, ln = _arr_stats(blow_to_acc_q, blow_to_acc_g)

    return {
        "condition": tag, "seed": int(seed),
        "outcomes_seen": ",".join(sorted(seen_outcomes)),
        "fraudster_catch_rate": n_fraud / N_EVAL, "timeout_rate": n_to / N_EVAL,
        "mean_accusations": tot_acc / N_EVAL, "mean_observations": tot_obs / N_EVAL,
        "seen_step_rate": n_seen / max(n_total, 1),
        "p_acc_to_acc_in_to": (to_acc_next_acc / to_acc_next_tot) if to_acc_next_tot > 0 else float("nan"),
        "all_mean_q": aq, "all_mean_g": ag, "all_bias_q_minus_g": abias, "all_mae_q_g": amae,
        "b3_acc_n": b3n, "b3_acc_mean_q": b3q, "b3_acc_mean_g": b3g, "b3_acc_bias": b3bias, "b3_acc_frac_q_pos": b3pos,
        "b3_to_acc_n": tn, "b3_to_acc_mean_q": tq, "b3_to_acc_mean_g": tg, "b3_to_acc_bias": tbias,
        "b3_to_acc_mae": tmae, "b3_to_acc_frac_q_pos": tpos,
        "blow_to_acc_n": ln, "blow_to_acc_mean_q": lq, "blow_to_acc_mean_g": lg,
        "blow_to_acc_bias": lbias, "blow_to_acc_frac_q_pos": lpos,
    }


def main():
    t0 = time.perf_counter()
    targets = [
        ("100k_q_inv__q_trd", RESULTS_ROOT / "new_18_final_polish_mc_500k/q_inv__q_trd_100k", None, 100_000),
        ("100k_q_inv__mc_trd", RESULTS_ROOT / "new_17_mc_vs_q_crossover/q_inv__mc_trd", None, 100_000),
        ("100k_mc_inv__mc_trd", RESULTS_ROOT / "new_16_joint_mc_const_alpha", None, 100_000),
        ("100k_mc_inv__q_trd", RESULTS_ROOT / "new_17_mc_vs_q_crossover/mc_inv__q_trd", None, 100_000),
        ("500k_joint_q_adap_new03", RESULTS_ROOT / "new_03_main_joint", None, 500_000),
        ("500k_joint_q_fixed_new07", RESULTS_ROOT / "new_07_fixed_alpha_joint", None, 500_000),
        ("500k_fresh_br_new04", RESULTS_ROOT / "new_04_fresh_inv_500k", RESULTS_ROOT / "new_03_main_joint", 500_000),
        ("500k_mc_inv__q_trd_new18", RESULTS_ROOT / "new_18_final_polish_mc_500k/mc_inv__q_trd_500k", None, 500_000),
    ]

    jobs, available_tags = [], []
    for idx, (tag, base_dir, trd_dir, cp) in enumerate(targets):
        paths = [base_dir / f"seed_{s}" / f"checkpoint_{cp:06d}" for s in SEEDS]
        if not all(pp.exists() for pp in paths):
            continue
        available_tags.append(tag)
        for s, pp in zip(SEEDS, paths):
            tp = str(trd_dir / f"seed_{s}" / f"checkpoint_{cp:06d}") if trd_dir else None
            jobs.append((tag, str(pp), tp, s, idx))

    rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for fut in as_completed([ex.submit(_audit_one_seed, j) for j in jobs]):
            rows.append(fut.result())

    df = pd.DataFrame(rows).sort_values(["condition", "seed"]).reset_index(drop=True)
    df.to_csv(DEEP_DIR / "study_08_q_calibration_per_seed.csv", index=False)

    print(f"Detected outcome strings: {sorted(set(','.join(df['outcomes_seen']).split(',')))}")
    print("\n=== STUDY 08 (FIXED): Q-VALUE VS realised RETURN (G_t) CALIBRATION AUDIT ===")
    hdr = (f"  {'Condition':<26s} | {'F%':>5s} | {'TO%':>5s} | {'Seen%':>5s} | "
           f"{'All Q-G':>8s} | {'b>=3 TO Q':>9s} | {'b>=3 TO G':>9s} | {'b>=3 TO Bias':>12s} | {'P(Q>0|TO,b>=3)':>14s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    summary = {"by_condition": {}, "paired_contrasts": {}}
    key_cols = [
        "fraudster_catch_rate", "timeout_rate", "seen_step_rate", "p_acc_to_acc_in_to",
        "all_bias_q_minus_g", "all_mae_q_g", "b3_acc_bias", "b3_acc_frac_q_pos",
        "b3_to_acc_mean_q", "b3_to_acc_mean_g", "b3_to_acc_bias", "b3_to_acc_frac_q_pos",
        "blow_to_acc_bias", "blow_to_acc_frac_q_pos",
    ]
    for tag in available_tags:
        sub = df[df["condition"] == tag]
        summary["by_condition"][tag] = {
            c: summarize_seeds(sub[c].dropna().to_numpy()) for c in key_cols if sub[c].notna().any()
        }
        print(
            f"  {tag:<26s} | {100*sub['fraudster_catch_rate'].mean():5.1f} | {100*sub['timeout_rate'].mean():5.1f} | "
            f"{100*sub['seen_step_rate'].mean():5.1f} | {sub['all_bias_q_minus_g'].mean():+8.3f} | "
            f"{sub['b3_to_acc_mean_q'].mean():+9.3f} | {sub['b3_to_acc_mean_g'].mean():+9.3f} | "
            f"{sub['b3_to_acc_bias'].mean():+12.3f} | {100*sub['b3_to_acc_frac_q_pos'].mean():13.1f}%"
        )

    for a_tag, b_tag in [
        ("100k_mc_inv__q_trd", "100k_q_inv__q_trd"),
        ("500k_mc_inv__q_trd_new18", "500k_joint_q_fixed_new07"),
        ("500k_mc_inv__q_trd_new18", "500k_joint_q_adap_new03"),
    ]:
        a_df = df[df["condition"] == a_tag].set_index("seed").loc[list(SEEDS)]
        b_df = df[df["condition"] == b_tag].set_index("seed").loc[list(SEEDS)]
        key = f"{a_tag}__minus__{b_tag}"
        summary["paired_contrasts"][key] = {}
        for m in ("all_bias_q_minus_g", "b3_to_acc_bias", "b3_to_acc_frac_q_pos"):
            va, vb = a_df[m].to_numpy(), b_df[m].to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            if np.sum(mask) >= 3:
                d = va[mask] - vb[mask]
                t_val, p_t = stats.ttest_rel(va[mask], vb[mask])
                summary["paired_contrasts"][key][m] = {**summarize_seeds(d), "t": float(t_val), "p_paired_t": float(p_t)}
                sc = 100.0 if "frac" in m else 1.0
                u = " pp" if "frac" in m else ""
                print(f"  {key:<50s} [{m:<20s}]: {np.mean(d)*sc:+7.3f}{u} (p={p_t:.3g})")

    (DEEP_DIR / "study_08_q_calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSTUDY 08 (FIXED) COMPLETE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
