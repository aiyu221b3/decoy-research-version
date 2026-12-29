#!/usr/bin/env python3
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from decoy.monte_carlo import MonteCarlo
from decoy.multi_runner import run_multi
from decoy.multi_training import (
    _replace_last_reward, compute_trickster_reward, get_eps, mk_row, scheduled_epsilon,
)
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, mk_dual_q, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import (
    CHECKPOINTS_100K, MAIN_KWARGS, RESULTS_ROOT, SEEDS, SOCIAL_ACTIONS,
    bin_training_history, evaluate_info_and_pooling, evaluate_joint_rich,
    save_joint_checkpoint, snapshot_register, summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_18_final_polish_mc_500k"
CONDITIONS = ("q_inv__q_trd_100k", "mc_inv__q_trd_500k")
CHECKPOINTS_500K = (10_000, 25_000, 50_000, 100_000, 250_000, 500_000)


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_pack(condition, seed, ckpt, inv, mrk, soc, reg, n_eval):
    ev_seed = 180_000_000 + CONDITIONS.index(condition) * 50_000_000 + seed * 1_000_000 + ckpt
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
    snap = snapshot_register(reg)
    row = {
        "experiment": "new_18_final_polish_mc_500k",
        "condition": condition,
        "seed": int(seed),
        "checkpoint": int(ckpt),
        "alpha": 0.10,
        "eval_episodes": int(n_eval),
        "wr_decisive_eps": int(snap["decisive_episodes"]),
        "wr_pred_winner": snap["predicted_winner"],
        "wr_pred_prob": snap["predicted_prob"],
        "wr_commit_stationary": snap["commit_stationary"],
    }
    for k, v in rich.items():
        if not isinstance(v, dict):
            row[k] = v
    row.update(info)
    return row


def _run_one_job(job):
    condition, seed, n_eps, ckpts, eval_mid, eval_final, out_root, smoke = job
    out_seed_dir = Path(out_root) / condition / f"seed_{seed}"
    done_file = out_seed_dir / "job_done.json"
    if done_file.exists():
        return json.loads(done_file.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    inv_is_mc = condition.startswith("mc_inv")

    seeds = np.random.SeedSequence(seed).spawn(8)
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

    if inv_is_mc:
        inv = MonteCarlo(
            inv_action_space(), gamma=MAIN_KWARGS["gamma"],
            rng=np.random.default_rng(seeds[1]), epsilon=MAIN_KWARGS["inv_eps"], alpha=0.10,
        )
    else:
        inv = QLearning(
            inv_action_space(), alpha=0.10, gamma=MAIN_KWARGS["gamma"],
            epsilon=MAIN_KWARGS["inv_eps"], rng=np.random.default_rng(seeds[1]),
        )

    mrk = {
        r: QLearning(trd_space(), alpha=0.10, gamma=MAIN_KWARGS["gamma"],
                     epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
        for r, s in zip(Role, seeds[2:5])
    }
    soc = {
        r: QLearning(SOCIAL_ACTIONS, alpha=0.10, gamma=MAIN_KWARGS["gamma"],
                     epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
        for r, s in zip(Role, seeds[5:8])
    }

    register = WinRegister()
    hist = []
    ckpt_rows = []
    ckpt_set = set(ckpts)

    def pol(state, acts):
        return inv.act(state, available_actions=acts)

    for ep_no in range(n_eps):
        inv.epsilon = scheduled_epsilon(MAIN_KWARGS["inv_eps"], MAIN_KWARGS["epsilon_end"], ep_no, n_eps)
        cur_trd_eps = scheduled_epsilon(MAIN_KWARGS["epsilon_start"], MAIN_KWARGS["epsilon_end"], ep_no, n_eps)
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

        if inv_is_mc:
            inv.update(inv_ep)
        else:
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

        hist.append(mk_row(ep_no, env, inv_ep, trd_episodes, outcome))
        step_done = ep_no + 1
        if step_done in ckpt_set:
            n_ev = eval_final if step_done == n_eps else eval_mid
            row = _eval_pack(condition, seed, step_done, inv, mrk, soc, register, n_ev)
            ckpt_rows.append(row)
            tag = "MC500k" if inv_is_mc else "QQ100k"
            print(
                f"  [{tag} seed={seed:3d} ep={step_done:6,d}] F={100*row['fraudster_catch_rate']:5.2f}% "
                f"TO={100*row['timeout_rate']:5.2f}% CondF={100*row['conditional_fraudster_rate']:5.2f}% "
                f"Acc={row['mean_accusations']:.2f} Obs={row['mean_observations']:.2f} "
                f"FrdC={100*row['mrk_FRAUDSTER_CONCEAL']:4.1f}%",
                flush=True,
            )
            if step_done == n_eps:
                save_joint_checkpoint(out_seed_dir / f"checkpoint_{step_done:06d}", inv, mrk, soc, register)

    _write_csv(out_seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=100 if smoke else 1000))
    elapsed = time.perf_counter() - t0
    for r in ckpt_rows:
        r["wall_seconds"] = round(elapsed, 2)
    payload = {"condition": condition, "seed": int(seed), "elapsed": elapsed, "rows": ckpt_rows}
    done_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"==> DONE ({elapsed/60:.1f}m) {condition} seed={seed} | final F={100*ckpt_rows[-1]['fraudster_catch_rate']:.2f}%", flush=True)
    return payload


def _paired_dict(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    t_val, p_t = stats.ttest_rel(a, b)
    try:
        _, p_w = stats.wilcoxon(d, method="exact")
    except Exception:
        _, p_w = stats.wilcoxon(d)
    sd = float(np.std(d, ddof=1))
    gz = float((np.mean(d) / sd) * (1.0 - 3.0 / (4.0 * (len(d) - 1) - 1.0))) if sd > 0 else 0.0
    return {
        **summarize_seeds(d), "t": float(t_val), "p_paired_t": float(p_t),
        "p_wilcoxon": float(p_w), "hedges_gz": gz,
        "n_pos": int(np.sum(d > 0)), "n_neg": int(np.sum(d < 0)),
    }


def _vec(df, metric):
    return df.set_index("seed").loc[list(SEEDS), metric].to_numpy(dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        jobs = [
            ("q_inv__q_trd_100k", 71, 400, (200, 400), 100, 100, str(out_root), True),
            ("mc_inv__q_trd_500k", 71, 400, (200, 400), 100, 100, str(out_root), True),
        ]
        workers = 2
    else:
        out_root = OUT_DIR
        jobs = (
            [("q_inv__q_trd_100k", sd, 100_000, CHECKPOINTS_100K, 5_000, 5_000, str(out_root), False) for sd in SEEDS]
            + [("mc_inv__q_trd_500k", sd, 500_000, CHECKPOINTS_500K, 5_000, 10_000, str(out_root), False) for sd in SEEDS]
        )
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 18 (FINAL POLISH): {len(jobs)} jobs, workers={workers} ===", flush=True)

    all_rows = []
    if workers <= 1:
        for j in jobs:
            all_rows.extend(_run_one_job(j)["rows"])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_run_one_job, j) for j in jobs]):
                all_rows.extend(fut.result()["rows"])

    all_rows.sort(key=lambda r: (CONDITIONS.index(r["condition"]), r["checkpoint"], r["seed"]))
    _write_csv(out_root / "new_18_final_polish_per_seed.csv", all_rows)

    df = pd.DataFrame(all_rows)
    metrics = [
        "fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate",
        "mean_reward", "mean_accusations", "mean_observations",
        "mrk_FRAUDSTER_CONCEAL", "mi_role_market_bin_bits", "inv_q_size",
    ]
    summary = {"by_condition_and_checkpoint": {}, "matched_2x2_100k": {}, "matched_500k_contrasts": {}}
    for cond in CONDITIONS:
        summary["by_condition_and_checkpoint"][cond] = {}
        sub_c = df[df["condition"] == cond]
        for ck in sorted(sub_c["checkpoint"].unique()):
            sub = sub_c[sub_c["checkpoint"] == ck]
            summary["by_condition_and_checkpoint"][cond][str(int(ck))] = {
                m: summarize_seeds(sub[m].to_numpy()) for m in metrics if m in sub.columns
            }

    if not args.smoke:
        qq = df[(df["condition"] == "q_inv__q_trd_100k") & (df["checkpoint"] == 100_000)]
        d16 = pd.read_csv(RESULTS_ROOT / "new_16_joint_mc_const_alpha/new_16_joint_mc_per_seed.csv")
        mm = d16[d16["checkpoint"] == 100_000]
        d17 = pd.read_csv(RESULTS_ROOT / "new_17_mc_vs_q_crossover/new_17_crossover_per_seed.csv")
        qm = d17[(d17["condition"] == "q_inv__mc_trd") & (d17["checkpoint"] == 100_000)]
        mq = d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100_000)]

        print("\n=== EXACT SCHEDULE-MATCHED 100k 2x2 FACTORIAL (Fixed alpha=0.10) ===")
        for m in ("fraudster_catch_rate", "timeout_rate", "mean_accusations", "mean_observations"):
            v_qq, v_qm, v_mq, v_mm = _vec(qq, m), _vec(qm, m), _vec(mq, m), _vec(mm, m)
            main_inv = 0.5 * ((v_mq - v_qq) + (v_mm - v_qm))
            main_trd = 0.5 * ((v_qm - v_qq) + (v_mm - v_mq))
            inter = (v_mm - v_mq) - (v_qm - v_qq)
            summary["matched_2x2_100k"][m] = {
                "cell_qq": summarize_seeds(v_qq),
                "cell_qm": summarize_seeds(v_qm),
                "cell_mq": summarize_seeds(v_mq),
                "cell_mm": summarize_seeds(v_mm),
                "main_inv_mc_minus_q": _paired_dict(main_inv, np.zeros(len(SEEDS))),
                "main_trd_mc_minus_q": _paired_dict(main_trd, np.zeros(len(SEEDS))),
                "interaction": _paired_dict(inter, np.zeros(len(SEEDS))),
            }
            sc = 100.0 if "rate" in m else 1.0
            u = " pp" if "rate" in m else ""
            ri = summary["matched_2x2_100k"][m]["main_inv_mc_minus_q"]
            rt = summary["matched_2x2_100k"][m]["main_trd_mc_minus_q"]
            rx = summary["matched_2x2_100k"][m]["interaction"]
            print(f"  {m:<22s} | Inv(MC-Q): {ri['mean']*sc:+6.2f}+/-{ri['t_hw']*sc:4.2f}{u} (p={ri['p_paired_t']:.3g}) | "
                  f"Trd(MC-Q): {rt['mean']*sc:+6.2f}{u} (p={rt['p_paired_t']:.3g}) | Int: {rx['mean']*sc:+6.2f}{u} (p={rx['p_paired_t']:.3g})")

        mc500 = df[(df["condition"] == "mc_inv__q_trd_500k") & (df["checkpoint"] == 500_000)]
        d3 = pd.read_csv(RESULTS_ROOT / "new_03_main_joint/new_03_main_joint_per_seed.csv")
        d4 = pd.read_csv(RESULTS_ROOT / "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv")
        d7 = pd.read_csv(RESULTS_ROOT / "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv")
        j3 = d3[d3["checkpoint"] == 500_000]
        f4 = d4[d4["checkpoint"] == 500_000]
        q7 = d7[d7["checkpoint"] == 500_000]

        print("\n=== MATCHED 500k HORIZON CONTRASTS (mc_inv__q_trd_500k) ===")
        for label, ref_df in [("vs_fixed_q_new07_500k", q7), ("vs_joint_main_new03_500k", j3), ("vs_fresh_br_new04_500k", f4)]:
            summary["matched_500k_contrasts"][label] = {}
            for m in ("fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward"):
                res = _paired_dict(_vec(mc500, m), _vec(ref_df, m))
                summary["matched_500k_contrasts"][label][m] = res
                if m in ("fraudster_catch_rate", "timeout_rate"):
                    print(f"  {label:<26s} [{m:<20s}]: {100*res['mean']:+6.2f} +/- {100*res['t_hw']:4.2f} pp (p_t={res['p_paired_t']:.3g}, g_z={res['hedges_gz']:+.2f}, {res['n_pos']}+/{res['n_neg']}-)")

    (out_root / "new_18_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNEW EXP 18 COMPLETE in {(time.perf_counter()-t0)/60:.2f} min -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
