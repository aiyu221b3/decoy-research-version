#!/usr/bin/env python3
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, Role, StatType, TraderAction
from decoy.episode import Episode
from decoy.multi_runner import run_multi
from decoy.multi_training import (
    _replace_last_reward, compute_trickster_reward, get_eps,
    mk_row, scheduled_epsilon, tr_multi,
)
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, mk_dual_q, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import (
    CHECKPOINTS_100K, MAIN_KWARGS, RESULTS_ROOT, SEEDS, SOCIAL_ACTIONS,
    bin_training_history, clone_q, evaluate_info_and_pooling,
    evaluate_joint_rich, restore_register, save_joint_checkpoint,
    snapshot_register, summarize_seeds,
)

CONDITIONS = ("two_timescale_6to1", "fsp_pool_50")


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_pack(condition, seed, ckpt, inv, mrk, soc, reg, n_eval, live_trd_eps):
    ev_seed = 130_000_000 + CONDITIONS.index(condition) * 10_000_000 + seed * 10_000 + ckpt
    rich = evaluate_joint_rich(
        inv, mrk, soc, n_eps=n_eval, seed=ev_seed, win_register=reg,
        focus_cost=MAIN_KWARGS["focus_cost"], soc_shaping=MAIN_KWARGS["soc_shaping"],
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    info = evaluate_info_and_pooling(
        inv, mrk, soc, n_eps=min(n_eval, 2000), seed=ev_seed + 777, win_register=reg,
        focus_cost=MAIN_KWARGS["focus_cost"], soc_shaping=MAIN_KWARGS["soc_shaping"],
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    snap = snapshot_register(reg) if reg is not None else {}
    row = {
        "experiment": "new_13_mitigation_fsp_timescale",
        "condition": condition,
        "seed": int(seed),
        "checkpoint": int(ckpt),
        "live_trd_episodes": int(live_trd_eps),
        "alpha_inv": float(inv.alpha),
        "wr_decisive_eps": int(snap.get("decisive_episodes", 0)),
        "wr_pred_winner": snap.get("predicted_winner", None),
        "wr_pred_prob": snap.get("predicted_prob", float("nan")),
        "wr_commit_stationary": snap.get("commit_stationary", None),
    }
    for k, v in rich.items():
        if not isinstance(v, dict):
            row[k] = v
    row.update(info)
    return row


def _run_fsp_pool(n_eps, seed, ckpts, n_eval, out_seed_dir, p_hist=0.50, snap_every=2000, max_pool=50):
    seq = np.random.SeedSequence(seed)
    seeds = seq.spawn(9)
    env = DecoyEnv(
        rng=np.random.default_rng(seeds[0]),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    inv = QLearning(inv_action_space(), alpha=0.10, gamma=MAIN_KWARGS["gamma"],
                    epsilon=MAIN_KWARGS["inv_eps"], rng=np.random.default_rng(seeds[1]))
    mrk = {r: QLearning(trd_space(), alpha=0.10, gamma=MAIN_KWARGS["gamma"],
                        epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
           for r, s in zip(Role, seeds[2:5])}
    soc = {r: QLearning(SOCIAL_ACTIONS, alpha=0.10, gamma=MAIN_KWARGS["gamma"],
                        epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
           for r, s in zip(Role, seeds[5:8])}
    pool_rng = np.random.default_rng(seeds[8])

    register = WinRegister()
    pool = []
    hist_live = []
    ckpt_rows = []
    ckpt_set = set(ckpts)
    live_count = 0

    def pol(state, acts):
        return inv.act(state, available_actions=acts)

    for ep_no in range(n_eps):
        cur_inv_eps = scheduled_epsilon(MAIN_KWARGS["inv_eps"], MAIN_KWARGS["epsilon_end"], ep_no, n_eps)
        cur_trd_eps = scheduled_epsilon(MAIN_KWARGS["epsilon_start"], MAIN_KWARGS["epsilon_end"], ep_no, n_eps)
        inv.epsilon = cur_inv_eps

        use_hist = (len(pool) > 0) and (pool_rng.random() < p_hist)
        if use_hist:
            h_mrk, h_soc, h_reg = pool[int(pool_rng.integers(len(pool)))]
            trd_mk = mk_dual_q(
                h_mrk, h_soc, eps=0.0, trick_advisor=h_reg,
                episode_no=ep_no, total_episodes=n_eps,
                oracle_targets=MAIN_KWARGS["oracle_targets"],
            )
            inv_ep, _, _ = run_multi(env, pol, trd_mk, state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state)
            for trans in inv_ep.transitions:
                inv.update(trans.observation, trans.action, trans.reward,
                           trans.next_observation, trans.done, trans.next_actions)
        else:
            predicted_side = register.should_commit(ep_no, n_eps)
            trd_mk = mk_dual_q(
                mrk, soc, eps=cur_trd_eps, trick_advisor=register,
                episode_no=ep_no, total_episodes=n_eps,
                oracle_targets=MAIN_KWARGS["oracle_targets"],
            )
            inv_ep, trd_episodes, outcome = run_multi(
                env, pol, trd_mk, state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
            )
            register.record(outcome)
            role_eps = get_eps(env, trd_episodes)
            trick_ep = role_eps[Role.TRICKSTER]
            had_soc = any(isinstance(t.action, tuple) and isinstance(t.action[0], StatType) for t in trick_ep.transitions)
            t_rew = compute_trickster_reward(env, outcome, predicted_side, had_soc, register, include_confusion=True)
            _replace_last_reward(trick_ep.transitions, lambda a: isinstance(a, TraderAction), t_rew)
            _replace_last_reward(trick_ep.transitions, lambda a: isinstance(a, tuple) and isinstance(a[0], StatType), t_rew)

            for trans in inv_ep.transitions:
                inv.update(trans.observation, trans.action, trans.reward,
                           trans.next_observation, trans.done, trans.next_actions)
            for role, ep in role_eps.items():
                for trans in ep.transitions:
                    if isinstance(trans.action, TraderAction):
                        mrk[role].update(trans.observation, trans.action, trans.reward,
                                         trans.next_observation, trans.done, trans.next_actions)
                    elif isinstance(trans.action, tuple) and isinstance(trans.action[0], StatType):
                        soc[role].update(trans.observation, trans.action, trans.reward,
                                         trans.next_observation, trans.done, trans.next_actions)
            hist_live.append(mk_row(live_count, env, inv_ep, trd_episodes, outcome))
            live_count += 1

        step_done = ep_no + 1
        if step_done % snap_every == 0:
            s_mrk = {r: clone_q(mrk[r], seed=seed + step_done + idx) for idx, r in enumerate(Role)}
            s_soc = {r: clone_q(soc[r], seed=seed + step_done + 10 + idx) for idx, r in enumerate(Role)}
            s_reg = restore_register(snapshot_register(register))
            pool.append((s_mrk, s_soc, s_reg))
            if len(pool) > max_pool:
                pool.pop(0)

        if step_done in ckpt_set:
            row = _eval_pack("fsp_pool_50", seed, step_done, inv, mrk, soc, register, n_eval, live_count)
            ckpt_rows.append(row)
            print(f"  [FSP50 seed={seed} ep={step_done:,}] F={100*row['fraudster_catch_rate']:.2f}% "
                  f"TO={100*row['timeout_rate']:.2f}% CondF={100*row['conditional_fraudster_rate']:.2f}% "
                  f"Rew={row['mean_reward']:+.3f} live_trd={live_count:,}", flush=True)
            if step_done == n_eps:
                save_joint_checkpoint(out_seed_dir / f"checkpoint_{step_done:06d}", inv, mrk, soc, register)

    return ckpt_rows, hist_live


def _run_one_job(job):
    condition, seed, n_eps, ckpts, n_eval, out_root, smoke = job
    out_seed_dir = Path(out_root) / condition / f"seed_{seed}"
    done_file = out_seed_dir / "job_done.json"
    if done_file.exists():
        return json.loads(done_file.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    ckpt_rows = []
    ckpt_set = set(ckpts)

    if condition == "two_timescale_6to1":
        def cb(step_done, env, inv, mrk, soc, reg, hist):
            if step_done in ckpt_set:
                row = _eval_pack(condition, seed, step_done, inv, mrk, soc, reg, n_eval, step_done)
                ckpt_rows.append(row)
                print(f"  [2TS   seed={seed} ep={step_done:,}] F={100*row['fraudster_catch_rate']:.2f}% "
                      f"TO={100*row['timeout_rate']:.2f}% CondF={100*row['conditional_fraudster_rate']:.2f}% "
                      f"Rew={row['mean_reward']:+.3f}", flush=True)
                if step_done == n_eps:
                    save_joint_checkpoint(out_seed_dir / f"checkpoint_{step_done:06d}", inv, mrk, soc, reg)

        kw = dict(MAIN_KWARGS)
        kw.update(adaptive_inv_alpha=False, alpha_inv=0.15, alpha_trd=0.025)
        _, _, _, hist, _, _ = tr_multi(n_eps=n_eps, seed=seed, checkpoint_callback=cb, **kw)
    elif condition == "fsp_pool_50":
        snap_every = 100 if smoke else 2000
        ckpt_rows, hist = _run_fsp_pool(n_eps, seed, ckpts, n_eval, out_seed_dir, p_hist=0.50, snap_every=snap_every)
    else:
        raise ValueError(condition)

    _write_csv(out_seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=100 if smoke else 1000))
    elapsed = time.perf_counter() - t0
    for r in ckpt_rows:
        r["wall_seconds"] = round(elapsed, 2)
    payload = {"condition": condition, "seed": seed, "elapsed": elapsed, "rows": ckpt_rows}
    done_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"==> DONE ({elapsed/60:.1f}m) {condition} seed={seed} | final F={100*ckpt_rows[-1]['fraudster_catch_rate']:.2f}%", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=5_000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke:
        seeds = (71,)
        n_eps, ckpts, n_eval = 400, (200, 400), 100
        out_root = RESULTS_ROOT / "new_13_mitigation_fsp_timescale" / "_smoke_test"
    else:
        seeds = SEEDS
        n_eps, ckpts, n_eval = args.episodes, CHECKPOINTS_100K, args.eval_episodes
        out_root = RESULTS_ROOT / "new_13_mitigation_fsp_timescale"

    jobs = [(c, sd, n_eps, ckpts, n_eval, str(out_root), args.smoke) for c in CONDITIONS for sd in seeds]
    all_rows = []
    if args.workers <= 1 or len(jobs) == 1:
        for j in jobs:
            all_rows.extend(_run_one_job(j)["rows"])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_run_one_job, jobs):
                all_rows.extend(res["rows"])

    all_rows.sort(key=lambda r: (r["condition"], r["checkpoint"], r["seed"]))
    _write_csv(out_root / "new_13_mitigation_per_seed.csv", all_rows)

    summary = {"by_condition_and_checkpoint": {}, "paired_vs_new_09_OU_100k": {}}
    df = pd.DataFrame(all_rows)
    for cond in CONDITIONS:
        summary["by_condition_and_checkpoint"][cond] = {}
        for ck in ckpts:
            sub = df[(df["condition"] == cond) & (df["checkpoint"] == ck)]
            summary["by_condition_and_checkpoint"][cond][str(ck)] = {
                m: summarize_seeds(sub[m].to_numpy())
                for m in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate",
                          "mean_reward", "mean_accusations", "mean_observations", "mean_focuses",
                          "mrk_FRAUDSTER_CONCEAL", "mi_role_market_bin_bits"]
            }

    ou_csv = RESULTS_ROOT / "new_09_dynamics_ablation" / "new_09_dynamics_ablation_per_seed.csv"
    if not args.smoke and ou_csv.exists():
        d9 = pd.read_csv(ou_csv)
        ou = d9[(d9["dynamics"] == "OU") & (d9["checkpoint"] == 100000)].set_index("seed").loc[list(SEEDS)]
        for cond in CONDITIONS:
            sub = df[(df["condition"] == cond) & (df["checkpoint"] == n_eps)].set_index("seed").loc[list(SEEDS)]
            summary["paired_vs_new_09_OU_100k"][cond] = {}
            for m in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward", "mean_accusations"]:
                diff = sub[m].to_numpy() - ou[m].to_numpy()
                t_val, p_val = stats.ttest_rel(sub[m].to_numpy(), ou[m].to_numpy())
                summary["paired_vs_new_09_OU_100k"][cond][m] = {
                    **summarize_seeds(diff), "t": float(t_val), "p_paired_t": float(p_val),
                    "n_pos": int(np.sum(diff > 0)), "n_neg": int(np.sum(diff < 0)),
                }

    (out_root / "new_13_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNEW EXP 13 COMPLETE in {(time.perf_counter()-t0)/60:.2f} min -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
