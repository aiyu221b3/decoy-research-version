import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decoy.multi_training import tr_multi
from experiments_new._common import (
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    TimeoutRewardDecoyEnv,
    bin_training_history,
    evaluate_info_and_pooling,
    evaluate_joint_rich,
    save_joint_checkpoint,
    snapshot_register,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_08_reward_x_epsilon"
TIMEOUT_REWARDS = (0, -1, -2, -3)
EPS_MODES = ("fixed", "scheduled")


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _run_one_job(job):
    r_tau, eps_mode, seed, train_eps, eval_eps, info_eps, out_root = job
    cond_name = f"timeout_{r_tau}__epsilon_{eps_mode}"
    job_dir = Path(out_root) / cond_name / f"seed_{seed}"
    done_marker = job_dir / "summary.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "cond": cond_name, "seed": seed, "row": payload["flat_row"]}

    t0 = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(MAIN_KWARGS)
    kwargs["epsilon_decay"] = (eps_mode == "scheduled")

    def env_factory(rng):
        return TimeoutRewardDecoyEnv(
            timeout_reward=r_tau,
            rng=rng,
            max_steps=kwargs["max_steps"],
            budget=kwargs["budget"],
            focus_cost=kwargs["focus_cost"],
            soc_shaping=kwargs["soc_shaping"],
            fraud_mu=kwargs["fraud_mu"], fraud_profit_scale=kwargs["fraud_profit_scale"], step_cost=kwargs["step_cost"],
        )

    inv, mrk, soc, hist, train_summ, reg = tr_multi(
        n_eps=train_eps,
        seed=seed,
        env_factory=env_factory,
        **kwargs,
    )

    r_code = {0: 0, -1: 1, -2: 2, -3: 3}[r_tau]
    m_code = 0 if eps_mode == "fixed" else 1
    eval_seed = 800_000_000 + r_code * 10_000_000 + m_code * 1_000_000 + seed * 1_000

    eval_summ = evaluate_joint_rich(
        inv, mrk, soc,
        n_eps=eval_eps,
        seed=eval_seed,
        win_register=reg,
        oracle_targets=kwargs["oracle_targets"],
        env_factory=env_factory,
    )
    info_summ = evaluate_info_and_pooling(
        inv, mrk, soc,
        n_eps=info_eps,
        seed=eval_seed + 500,
        win_register=reg,
        oracle_targets=kwargs["oracle_targets"],
        env_factory=env_factory,
    )

    bins = bin_training_history(hist, bin_size=1000 if train_eps >= 1000 else max(1, train_eps // 5))
    _write_csv(job_dir / "training_bins.csv", bins)
    save_joint_checkpoint(job_dir / "checkpoint_final", inv, mrk, soc, reg)

    reg_snap = snapshot_register(reg)
    elapsed = time.perf_counter() - t0

    flat_row = {
        "condition": cond_name,
        "timeout_reward": int(r_tau),
        "epsilon_mode": eps_mode,
        "seed": int(seed),
        "train_episodes": int(train_eps),
        "eval_episodes": int(eval_eps),
        "alpha_inv_final": float(inv.alpha),
        "wr_decisive_eps": reg_snap["decisive_episodes"],
        "wr_pred_winner": reg_snap["predicted_winner"],
        "wr_pred_prob": reg_snap["predicted_prob"],
        "wr_commit_stationary": reg_snap["commit_stationary"],
        **{k: v for k, v in eval_summ.items() if not isinstance(v, dict)},
        **info_summ,
        "wall_seconds": round(elapsed, 2),
    }

    payload = {
        "config": {"timeout_reward": r_tau, "epsilon_mode": eps_mode, "seed": seed, **kwargs},
        "train_summary": train_summ,
        "eval_summary": eval_summ,
        "info_pooling": info_summ,
        "win_register": {k: v for k, v in reg_snap.items() if k not in ("all_history", "recent_history", "entropy_history")},
        "flat_row": flat_row,
    }
    done_marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"skipped": False, "cond": cond_name, "seed": seed, "row": flat_row, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--smoke", action="store_true", help="Fast 2-job sanity check")
    args = parser.parse_args()

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        jobs = [
            (0, "fixed", 71, 400, 100, 100, str(out_root)),
            (-3, "scheduled", 71, 400, 100, 100, str(out_root)),
        ]
        workers = 2
    else:
        out_root = OUT_DIR
        jobs = [
            (r_tau, eps_mode, seed, 100_000, 10_000, 2_000, str(out_root))
            for r_tau in TIMEOUT_REWARDS
            for eps_mode in EPS_MODES
            for seed in SEEDS
        ]
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 08: Reward x Exploration ({len(jobs)} jobs, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    rows = []
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            completed += 1
            rows.append(res["row"])
            r = res["row"]
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']:.1f}s)"
            print(
                f"[{completed:2d}/{len(jobs)}] {tag:13s} | {res['cond']:28s} seed={res['seed']:3d} | "
                f"F={r['fraudster_catch_rate']*100:5.2f}% TO={r['timeout_rate']*100:5.2f}% "
                f"CondF={r['conditional_fraudster_rate']*100:5.2f}% Rew={r['mean_reward']:+6.3f} "
                f"JS_soc={r['js_frd_vs_inn_soc_rel_bits']:.3f}",
                flush=True,
            )

    rows.sort(key=lambda x: (-x["timeout_reward"], x["epsilon_mode"], x["seed"]))
    _write_csv(out_root / "new_08_reward_x_epsilon_per_seed.csv", rows)

    cond_summary = {}
    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_focuses", "mean_accusations", "accuse_to_vote_rate",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
        "js_frd_vs_inn_mrk_bits", "js_frd_vs_inn_soc_rel_bits",
    ]
    for r_tau in TIMEOUT_REWARDS:
        for eps_mode in EPS_MODES:
            cname = f"timeout_{r_tau}__epsilon_{eps_mode}"
            sub = [r for r in rows if r["condition"] == cname]
            if not sub:
                continue
            cond_summary[cname] = {m: summarize_seeds([r[m] for r in sub]) for m in key_metrics}

    (out_root / "new_08_summary.json").write_text(json.dumps(cond_summary, indent=2), encoding="utf-8")
    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"\nALL {len(rows)} JOBS COMPLETE in {total_min:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
