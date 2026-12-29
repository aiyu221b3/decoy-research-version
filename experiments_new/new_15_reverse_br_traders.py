#!/usr/bin/env python3
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, Role, StatType, TraderAction
from decoy.multi_runner import run_multi
from decoy.multi_training import get_eps, mk_row, scheduled_epsilon
from decoy.q_learning import QLearning
from decoy.training import mk_dual_q, trd_space
from experiments_new._common import (
    MAIN_KWARGS, RESULTS_ROOT, SEEDS, SOCIAL_ACTIONS,
    _eval_shell, bin_training_history, evaluate_info_and_pooling,
    evaluate_joint_rich, load_joint_checkpoint, save_joint_checkpoint,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_15_reverse_br_traders"
SOURCE_DIR = RESULTS_ROOT / "new_03_main_joint"
CONDITION = "unilateral_fraudster_br"
CHECKPOINTS = (0, 25_000, 100_000, 250_000)
EPSILON_SCHEDULE_EPS = 500_000


def _write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_and_pack(cp, seed, inv, mrk, soc, reg, eval_eps, info_eps, ckpt_dir, kwargs, save_tables=False):
    eval_seed = 150_000_000 + seed * 100_000 + cp
    eval_summ = evaluate_joint_rich(
        inv, mrk, soc,
        n_eps=eval_eps,
        seed=eval_seed,
        win_register=reg,
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        oracle_targets=kwargs["oracle_targets"],
    )
    info_summ = evaluate_info_and_pooling(
        inv, mrk, soc,
        n_eps=info_eps,
        seed=eval_seed + 500,
        win_register=reg,
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        oracle_targets=kwargs["oracle_targets"],
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if save_tables:
        save_joint_checkpoint(ckpt_dir, inv, mrk, soc, reg)

    flat_row = {
        "experiment": "new_15_reverse_br_traders",
        "condition": CONDITION,
        "seed": int(seed),
        "checkpoint": int(cp),
        **{k: v for k, v in eval_summ.items() if not isinstance(v, dict)},
        **info_summ,
    }
    (ckpt_dir / "summary.json").write_text(
        json.dumps({"condition": CONDITION, "checkpoint": int(cp), "seed": int(seed),
                    "eval_summary": eval_summ, "info_pooling": info_summ, "flat_row": flat_row}, indent=2),
        encoding="utf-8",
    )
    return flat_row


def _run_one_seed(job):
    seed, train_eps, eps_horizon, checkpoints, eval_eps, info_eps, src_ckpt_dir, out_root = job
    seed_dir = Path(out_root) / CONDITION / f"seed_{seed}"
    done_marker = seed_dir / "seed_done.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "seed": seed, "rows": payload["checkpoint_rows"]}

    t0 = time.perf_counter()
    seed_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(MAIN_KWARGS)

    inv_loaded, mrk_loaded, soc_loaded, reg = load_joint_checkpoint(src_ckpt_dir, seed=0)
    inv_size_before = len(inv_loaded.q)
    reg_seen_before = reg.episodes_seen if reg is not None else 0
    inn_mrk_before = len(mrk_loaded[Role.INNOCENT].q)
    trk_mrk_before = len(mrk_loaded[Role.TRICKSTER].q)
    inn_soc_before = len(soc_loaded[Role.INNOCENT].q)
    trk_soc_before = len(soc_loaded[Role.TRICKSTER].q)

    seq = np.random.SeedSequence(seed + 150_000)
    child = seq.spawn(8)

    env = DecoyEnv(
        rng=np.random.default_rng(child[0]),
        max_steps=kwargs["max_steps"],
        budget=kwargs["budget"],
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        fraud_mu=kwargs["fraud_mu"],
        fraud_profit_scale=kwargs["fraud_profit_scale"],
        step_cost=kwargs["step_cost"],
    )
    inv_frozen = _eval_shell(inv_loaded, np.random.default_rng(child[1]))

    def inv_pol(state, acts):
        return inv_frozen.act(state, epsilon=0.0, available_actions=acts)

    mrk_active = {}
    soc_active = {}
    for idx, r in enumerate(Role):
        if r == Role.FRAUDSTER:
            mrk_active[r] = QLearning(
                actions=trd_space(), alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"],
                epsilon=kwargs["trd_eps"], rng=np.random.default_rng(child[2 + idx]),
            )
            soc_active[r] = QLearning(
                actions=SOCIAL_ACTIONS, alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"],
                epsilon=kwargs["trd_eps"], rng=np.random.default_rng(child[5 + idx]),
            )
        else:
            mrk_active[r] = _eval_shell(mrk_loaded[r], np.random.default_rng(child[2 + idx]))
            soc_active[r] = _eval_shell(soc_loaded[r], np.random.default_rng(child[5 + idx]))

    total_reg_eps = max(reg.episodes_seen, eps_horizon) if reg is not None else eps_horizon
    ckpt_set = set(checkpoints)
    final_cp = max(checkpoints)
    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)
    ckpt_rows = []
    hist = []

    if 0 in ckpt_set:
        ckpt_rows.append(
            _eval_and_pack(0, seed, inv_loaded, mrk_active, soc_active, reg,
                           eval_eps, info_eps, seed_dir / "checkpoint_000000", kwargs, save_tables=False)
        )

    for ep_no in range(train_eps):
        cur_trd_eps = scheduled_epsilon(kwargs["epsilon_start"], kwargs["epsilon_end"], ep_no, eps_horizon)

        for r in Role:
            eps_r = cur_trd_eps if r == Role.FRAUDSTER else 0.0
            mrk_active[r].epsilon = eps_r
            soc_active[r].epsilon = eps_r

        trd_mk = mk_dual_q(
            mrk_active, soc_active, eps=None, trick_advisor=reg,
            episode_no=0, total_episodes=total_reg_eps,
            oracle_targets=kwargs["oracle_targets"],
        )
        inv_ep, trd_episodes, outcome = run_multi(
            env, inv_pol, trd_mk,
            state_fn=env.inv_q_state,
            trd_state_fn=env.trd_q_state,
        )
        role_eps = get_eps(env, trd_episodes)

        for trans in role_eps[Role.FRAUDSTER].transitions:
            if isinstance(trans.action, TraderAction):
                mrk_active[Role.FRAUDSTER].update(
                    trans.observation, trans.action, trans.reward,
                    trans.next_observation, trans.done, trans.next_actions,
                )
            elif isinstance(trans.action, tuple) and isinstance(trans.action[0], StatType):
                soc_active[Role.FRAUDSTER].update(
                    trans.observation, trans.action, trans.reward,
                    trans.next_observation, trans.done, trans.next_actions,
                )

        hist.append(mk_row(ep_no, env, inv_ep, trd_episodes, outcome))
        ep = ep_no + 1
        if ep in ckpt_set:
            row = _eval_and_pack(
                ep, seed, inv_loaded, mrk_active, soc_active, reg,
                eval_eps, info_eps, seed_dir / f"checkpoint_{ep:06d}", kwargs,
                save_tables=(ep == final_cp),
            )
            ckpt_rows.append(row)
            print(
                f"  [UNI-F seed={seed:3d} ep={ep:6,d}] F={row['fraudster_catch_rate']*100:5.2f}% "
                f"TO={row['timeout_rate']*100:5.2f}% FrdRew={row['fraud_rew']:+6.3f} "
                f"InvRew={row['mean_reward']:+6.3f} FrdC={row['mrk_FRAUDSTER_CONCEAL']*100:4.1f}%",
                flush=True,
            )

    assert len(inv_loaded.q) == inv_size_before, "Frozen Investigator mutated!"
    assert (reg.episodes_seen if reg is not None else 0) == reg_seen_before, "Frozen WinRegister mutated!"
    assert len(mrk_loaded[Role.INNOCENT].q) == inn_mrk_before, "Frozen Innocent mrk mutated!"
    assert len(mrk_loaded[Role.TRICKSTER].q) == trk_mrk_before, "Frozen Trickster mrk mutated!"
    assert len(soc_loaded[Role.INNOCENT].q) == inn_soc_before, "Frozen Innocent soc mutated!"
    assert len(soc_loaded[Role.TRICKSTER].q) == trk_soc_before, "Frozen Trickster soc mutated!"

    _write_csv(seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=bin_size))
    elapsed = time.perf_counter() - t0
    for r in ckpt_rows:
        r["wall_seconds"] = round(elapsed, 2)

    done_marker.write_text(
        json.dumps({
            "condition": CONDITION, "seed": int(seed), "source_checkpoint": str(src_ckpt_dir),
            "train_episodes": int(train_eps), "epsilon_schedule_episodes": int(eps_horizon),
            "checkpoints": list(checkpoints), "wall_seconds": round(elapsed, 2),
            "checkpoint_rows": ckpt_rows,
        }, indent=2),
        encoding="utf-8",
    )
    return {"skipped": False, "seed": seed, "rows": ckpt_rows, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--episodes", type=int, default=250_000)
    parser.add_argument("--eval-episodes", type=int, default=5_000)
    args = parser.parse_args()

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        ckpts = (0, 200, 400)
        jobs = [(71, 400, 400, ckpts, 100, 100, str(SOURCE_DIR / "_smoke_test" / "seed_71" / "checkpoint_000600"), str(out_root))]
        workers = 1
    else:
        out_root = OUT_DIR
        ckpts = CHECKPOINTS
        jobs = [
            (s, args.episodes, EPSILON_SCHEDULE_EPS, ckpts, args.eval_episodes, 2_000,
             str(SOURCE_DIR / f"seed_{s}" / "checkpoint_500000"), str(out_root))
            for s in SEEDS
        ]
        workers = min(args.workers, len(jobs))

    for j in jobs:
        if not Path(j[6]).exists():
            raise FileNotFoundError(f"Missing frozen new_03 checkpoint: {j[6]}")

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 15: 250k Unilateral Fraudster BR ({len(jobs)} seeds, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    if workers <= 1:
        for j in jobs:
            all_rows.extend(_run_one_seed(j)["rows"])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_run_one_seed, j) for j in jobs]):
                res = fut.result()
                all_rows.extend(res["rows"])
                tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']/60:.1f}m)"
                last = res["rows"][-1]
                print(
                    f"==> {tag} UNI-F seed={res['seed']:3d} | 250k F={last['fraudster_catch_rate']*100:5.2f}% "
                    f"TO={last['timeout_rate']*100:5.2f}% FrdRew={last['fraud_rew']:+6.3f} InvRew={last['mean_reward']:+6.3f}",
                    flush=True,
                )

    all_rows.sort(key=lambda r: (r["checkpoint"], r["seed"]))
    _write_csv(out_root / "new_15_unilateral_250k_per_seed.csv", all_rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "fraud_rew", "inn_rew", "trick_rew", "mean_focuses", "mean_accusations",
        "mrk_FRAUDSTER_CONCEAL", "mrk_FRAUDSTER_NORMAL", "mrk_FRAUDSTER_SIGNAL",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
    ]
    by_ckpt = {
        str(cp): {m: summarize_seeds([r[m] for r in all_rows if r["checkpoint"] == cp]) for m in key_metrics}
        for cp in ckpts
    }

    paired = {}
    joint_csv = SOURCE_DIR / "new_03_main_joint_per_seed.csv"
    final_cp = max(ckpts)
    if not args.smoke and joint_csv.exists():
        with joint_csv.open("r", encoding="utf-8") as f:
            j_map = {int(r["seed"]): r for r in csv.DictReader(f) if int(r["checkpoint"]) == 500_000}
        c_map = {r["seed"]: r for r in all_rows if r["checkpoint"] == final_cp}
        shared = sorted(set(j_map) & set(c_map))
        for m in ("fraudster_catch_rate", "timeout_rate", "mean_reward", "fraud_rew", "mrk_FRAUDSTER_CONCEAL", "mi_role_market_bin_bits"):
            a = np.array([float(c_map[s][m]) for s in shared])
            b = np.array([float(j_map[s][m]) for s in shared])
            d = a - b
            t_val, p_val = stats.ttest_rel(a, b)
            paired[m] = {
                **summarize_seeds(d), "t": float(t_val), "p_paired_t": float(p_val),
                "n_pos": int(np.sum(d > 0)), "n_neg": int(np.sum(d < 0)),
            }

    (out_root / "new_15_unilateral_250k_summary.json").write_text(
        json.dumps({"by_checkpoint": by_ckpt, "paired_unilateral_250k_minus_joint_500k": paired}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 15 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
