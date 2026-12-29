import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, Role
from decoy.multi_runner import run_multi
from decoy.multi_training import mk_row, scheduled_epsilon
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, mk_dual_q
from experiments_new._common import (
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    _eval_shell,
    bin_training_history,
    evaluate_info_and_pooling,
    evaluate_joint_rich,
    load_joint_checkpoint,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_04_fresh_inv_500k"
SOURCE_DIR = RESULTS_ROOT / "new_03_main_joint"
CHECKPOINTS = (0, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _eval_and_pack(cp, seed, inv, mrk, soc, reg, eval_eps, info_eps, ckpt_dir, kwargs):
    eval_seed = 400_000_000 + seed * 1_000_000 + cp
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
    if cp > 0:
        np.save(ckpt_dir / "investigator_qtable.npy", {k: v.copy() for k, v in inv.q.items()}, allow_pickle=True)

    flat_row = {
        "experiment": "new_04_fresh_inv_500k",
        "seed": int(seed),
        "checkpoint": int(cp),
        "alpha_inv": float(inv.alpha),
        **{k: v for k, v in eval_summ.items() if not isinstance(v, dict)},
        **info_summ,
    }
    (ckpt_dir / "summary.json").write_text(
        json.dumps({"checkpoint": int(cp), "seed": int(seed), "eval_summary": eval_summ, "info_pooling": info_summ, "flat_row": flat_row}, indent=2),
        encoding="utf-8",
    )
    return flat_row


def _run_one_seed(job):
    seed, train_eps, checkpoints, eval_eps, info_eps, src_ckpt_dir, out_root = job
    seed_dir = Path(out_root) / f"seed_{seed}"
    done_marker = seed_dir / "seed_done.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "seed": seed, "rows": payload["checkpoint_rows"]}

    t0 = time.perf_counter()
    seed_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(MAIN_KWARGS)

    _, mrk_loaded, soc_loaded, reg = load_joint_checkpoint(src_ckpt_dir, seed=0)
    mrk_sizes_before = {r: len(mrk_loaded[r].q) for r in Role}
    soc_sizes_before = {r: len(soc_loaded[r].q) for r in Role}
    reg_seen_before = reg.episodes_seen if reg is not None else 0

    seq = np.random.SeedSequence(seed + 400_000)
    child = seq.spawn(8)
    env = DecoyEnv(
        rng=np.random.default_rng(child[0]),
        max_steps=kwargs["max_steps"],
        budget=kwargs["budget"],
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        fraud_mu=kwargs["fraud_mu"], fraud_profit_scale=kwargs["fraud_profit_scale"], step_cost=kwargs["step_cost"],
    )
    inv = QLearning(
        actions=inv_action_space(),
        alpha=kwargs["alpha_inv"],
        gamma=kwargs["gamma"],
        epsilon=kwargs["inv_eps"],
        rng=np.random.default_rng(child[1]),
    )
    mrk_frozen = {r: _eval_shell(mrk_loaded[r], np.random.default_rng(s)) for r, s in zip(Role, child[2:5])}
    soc_frozen = {r: _eval_shell(soc_loaded[r], np.random.default_rng(s)) for r, s in zip(Role, child[5:8])}

    total_reg_eps = max(reg.episodes_seen, train_eps) if reg is not None else train_eps
    trd_mk = mk_dual_q(
        mrk_frozen,
        soc_frozen,
        eps=0.0,
        trick_advisor=reg,
        episode_no=0,
        total_episodes=total_reg_eps,
        oracle_targets=kwargs["oracle_targets"],
    )

    def inv_pol(state, acts):
        return inv.act(state, available_actions=acts)

    ckpt_set = set(checkpoints)
    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)
    ckpt_rows = []
    trace_rows = []
    hist = []
    recent_inv_rewards = []

    if 0 in ckpt_set:
        ckpt_rows.append(
            _eval_and_pack(0, seed, inv, mrk_loaded, soc_loaded, reg, eval_eps, info_eps, seed_dir / "checkpoint_000000", kwargs)
        )

    for ep_no in range(train_eps):
        inv.epsilon = scheduled_epsilon(kwargs["inv_eps"], kwargs["epsilon_end"], ep_no, train_eps)

        if kwargs["adaptive_inv_alpha"] and len(recent_inv_rewards) >= 2 * kwargs["performance_window"]:
            w = kwargs["performance_window"]
            delta = float(np.mean(recent_inv_rewards[w:]) - np.mean(recent_inv_rewards[:w]))
            if delta < -kwargs["performance_tolerance"]:
                inv.alpha = min(inv.alpha + kwargs["alpha_inv_step"], kwargs["alpha_inv_max"])
            elif delta > kwargs["performance_tolerance"]:
                inv.alpha = max(inv.alpha - kwargs["alpha_inv_step"], kwargs["alpha_inv_min"])

        inv_ep, trd_eps, outcome = run_multi(
            env, inv_pol, trd_mk,
            state_fn=env.inv_q_state,
            trd_state_fn=env.trd_q_state,
        )

        for trans in inv_ep.transitions:
            inv.update(
                state=trans.observation,
                action=trans.action,
                reward=trans.reward,
                next_state=trans.next_observation,
                done=trans.done,
                next_actions=trans.next_actions,
            )

        ep_rew = sum(trans.reward for trans in inv_ep.transitions)
        if kwargs["adaptive_inv_alpha"]:
            recent_inv_rewards.append(ep_rew)
            if len(recent_inv_rewards) > 2 * kwargs["performance_window"]:
                recent_inv_rewards.pop(0)

        hist.append(mk_row(ep_no, env, inv_ep, trd_eps, outcome))
        ep = ep_no + 1

        if ep % bin_size == 0 or ep == train_eps:
            trace_rows.append({
                "episode": int(ep),
                "inv_alpha": float(inv.alpha),
                "inv_epsilon": float(inv.epsilon),
                "inv_q_size": len(inv.q),
            })

        if ep in ckpt_set:
            row = _eval_and_pack(
                ep, seed, inv, mrk_loaded, soc_loaded, reg, eval_eps, info_eps,
                seed_dir / f"checkpoint_{ep:06d}", kwargs,
            )
            ckpt_rows.append(row)
            print(
                f"  [FRESH seed={seed:3d} ep={ep:6,d}] F={row['fraudster_catch_rate']*100:5.2f}% "
                f"TO={row['timeout_rate']*100:5.2f}% CondF={row['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={row['mean_reward']:+6.3f} alpha={row['alpha_inv']:.3f}",
                flush=True,
            )

    assert {r: len(mrk_loaded[r].q) for r in Role} == mrk_sizes_before, "Frozen mrk mutated!"
    assert {r: len(soc_loaded[r].q) for r in Role} == soc_sizes_before, "Frozen soc mutated!"
    assert (reg.episodes_seen if reg is not None else 0) == reg_seen_before, "Frozen WinRegister mutated!"

    _write_csv(seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=bin_size))
    _write_csv(seed_dir / "alpha_trace.csv", trace_rows)

    elapsed = time.perf_counter() - t0
    done_marker.write_text(
        json.dumps(
            {
                "seed": int(seed),
                "source_checkpoint": str(src_ckpt_dir),
                "train_episodes": int(train_eps),
                "checkpoints": list(checkpoints),
                "wall_seconds": round(elapsed, 2),
                "checkpoint_rows": ckpt_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"skipped": False, "seed": seed, "rows": ckpt_rows, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        src_root = SOURCE_DIR / "_smoke_test"
        out_root = OUT_DIR / "_smoke_test"
        ckpts = (0, 300, 600)
        jobs = [(s, 600, ckpts, 100, 100, str(src_root / f"seed_{s}" / "checkpoint_000600"), str(out_root)) for s in (71, 74)]
        workers = 2
    else:
        src_root = SOURCE_DIR
        out_root = OUT_DIR
        ckpts = CHECKPOINTS
        jobs = [(s, 500_000, ckpts, 10_000, 2_000, str(src_root / f"seed_{s}" / "checkpoint_500000"), str(out_root)) for s in SEEDS]
        workers = min(args.workers, len(jobs))

    for j in jobs:
        if not Path(j[5]).exists():
            raise FileNotFoundError(f"Missing new_03 checkpoint: {j[5]} — run new_03_main_joint.py first.")

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 04: Matched 500k Fresh Investigator Control ({len(jobs)} seeds, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_seed, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res["rows"])
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']/60:.1f}m)"
            last = res["rows"][-1]
            print(
                f"==> {tag} FRESH seed={res['seed']:3d} | 500k F={last['fraudster_catch_rate']*100:5.2f}% "
                f"TO={last['timeout_rate']*100:5.2f}% CondF={last['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={last['mean_reward']:+6.3f}",
                flush=True,
            )

    all_rows.sort(key=lambda x: (x["checkpoint"], x["seed"]))
    _write_csv(out_root / "new_04_fresh_inv_500k_per_seed.csv", all_rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_focuses", "mean_accusations", "accuse_to_vote_rate",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
        "js_frd_vs_inn_mrk_bits", "js_frd_vs_inn_soc_rel_bits",
    ]
    summary_by_ckpt = {
        str(cp): {m: summarize_seeds([r[m] for r in all_rows if r["checkpoint"] == cp]) for m in key_metrics}
        for cp in ckpts
    }

    paired_500k = {}
    joint_csv = src_root / "new_03_main_joint_per_seed.csv"
    final_cp = ckpts[-1]
    if joint_csv.exists():
        with joint_csv.open("r", encoding="utf-8") as f:
            j_rows = {int(r["seed"]): r for r in csv.DictReader(f) if int(r["checkpoint"]) == final_cp}
        f_rows = {int(r["seed"]): r for r in all_rows if int(r["checkpoint"]) == final_cp}
        shared = sorted(set(j_rows) & set(f_rows))
        for m in ("fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward"):
            diffs = [float(f_rows[s][m]) - float(j_rows[s][m]) for s in shared]
            paired_500k[m] = summarize_seeds(diffs)

    (out_root / "new_04_summary.json").write_text(
        json.dumps({"by_checkpoint": summary_by_ckpt, "paired_fresh_minus_joint_final": paired_500k}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 04 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
