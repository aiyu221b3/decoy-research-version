import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decoy.environment import Role
from decoy.multi_training import tr_multi
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import (
    DynamicsDecoyEnv,
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    SOCIAL_ACTIONS,
    bin_training_history,
    evaluate_info_and_pooling,
    evaluate_joint_rich,
    save_joint_checkpoint,
    snapshot_register,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_09_dynamics_ablation"
DYNAMICS = ("OU", "IID", "STATIC")
CHECKPOINTS = (0, 25_000, 50_000, 100_000)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _eval_and_pack(dyn, cp, seed, inv, mrk, soc, reg, eval_eps, info_eps, ckpt_dir, env_factory, kwargs, save_q):
    dyn_code = {"OU": 0, "IID": 1, "STATIC": 2}[dyn]
    eval_seed = 900_000_000 + dyn_code * 10_000_000 + seed * 10_000 + cp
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
    if save_q:
        save_joint_checkpoint(ckpt_dir, inv, mrk, soc, reg)

    reg_snap = snapshot_register(reg)
    flat_row = {
        "experiment": "new_09_dynamics_ablation",
        "dynamics": dyn,
        "seed": int(seed),
        "checkpoint": int(cp),
        "alpha_inv": float(inv.alpha),
        "wr_decisive_eps": reg_snap["decisive_episodes"],
        "wr_pred_winner": reg_snap["predicted_winner"],
        "wr_pred_prob": reg_snap["predicted_prob"],
        "wr_commit_stationary": reg_snap["commit_stationary"],
        **{k: v for k, v in eval_summ.items() if not isinstance(v, dict)},
        **info_summ,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "summary.json").write_text(
        json.dumps({"dynamics": dyn, "checkpoint": int(cp), "seed": int(seed), "eval_summary": eval_summ, "info_pooling": info_summ, "flat_row": flat_row}, indent=2),
        encoding="utf-8",
    )
    return flat_row


def _run_one_job(job):
    dyn, seed, train_eps, checkpoints, eval_eps, info_eps, out_root = job
    job_dir = Path(out_root) / dyn / f"seed_{seed}"
    done_marker = job_dir / "job_done.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "dyn": dyn, "seed": seed, "rows": payload["checkpoint_rows"]}

    t0 = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(MAIN_KWARGS)
    ckpt_set = set(checkpoints)
    final_cp = max(checkpoints)
    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)

    def env_factory(rng):
        return DynamicsDecoyEnv(
            dynamics=dyn,
            rng=rng,
            max_steps=kwargs["max_steps"],
            budget=kwargs["budget"],
            focus_cost=kwargs["focus_cost"],
            soc_shaping=kwargs["soc_shaping"],
            fraud_mu=kwargs["fraud_mu"],
            fraud_profit_scale=kwargs["fraud_profit_scale"],
            step_cost=kwargs["step_cost"],
        )

    ckpt_rows = []
    if 0 in ckpt_set:
        inv0 = QLearning(inv_action_space(), alpha=kwargs["alpha_inv"], gamma=kwargs["gamma"], epsilon=0.0)
        mrk0 = {r: QLearning(trd_space(), alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"], epsilon=0.0) for r in Role}
        soc0 = {r: QLearning(SOCIAL_ACTIONS, alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"], epsilon=0.0) for r in Role}
        reg0 = WinRegister()
        ckpt_rows.append(
            _eval_and_pack(dyn, 0, seed, inv0, mrk0, soc0, reg0, eval_eps, info_eps, job_dir / "checkpoint_000000", env_factory, kwargs, save_q=False)
        )

    def on_episode(ep, env, inv, mrk, soc, reg, hist):
        if ep in ckpt_set:
            row = _eval_and_pack(
                dyn, ep, seed, inv, mrk, soc, reg, eval_eps, info_eps,
                job_dir / f"checkpoint_{ep:06d}", env_factory, kwargs,
                save_q=(ep == final_cp),
            )
            ckpt_rows.append(row)

    _, _, _, hist, train_summ, _ = tr_multi(
        n_eps=train_eps,
        seed=seed,
        env_factory=env_factory,
        checkpoint_callback=on_episode,
        **kwargs,
    )

    _write_csv(job_dir / "training_bins.csv", bin_training_history(hist, bin_size=bin_size))
    elapsed = time.perf_counter() - t0
    done_marker.write_text(
        json.dumps(
            {
                "dynamics": dyn,
                "seed": int(seed),
                "train_episodes": int(train_eps),
                "checkpoints": list(checkpoints),
                "train_summary": train_summ,
                "wall_seconds": round(elapsed, 2),
                "checkpoint_rows": ckpt_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"skipped": False, "dyn": dyn, "seed": seed, "rows": ckpt_rows, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        ckpts = (0, 300, 600)
        jobs = [(d, 71, 600, ckpts, 100, 100, str(out_root)) for d in DYNAMICS]
        workers = 3
    else:
        out_root = OUT_DIR
        ckpts = CHECKPOINTS
        jobs = [(d, s, 100_000, ckpts, 10_000, 2_000, str(out_root)) for d in DYNAMICS for s in SEEDS]
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 09: Dynamics Ablation ({len(jobs)} jobs, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            all_rows.extend(res["rows"])
            last = res["rows"][-1]
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']:.1f}s)"
            print(
                f"[{done:2d}/{len(jobs)}] {tag:13s} | {res['dyn']:6s} seed={res['seed']:3d} | "
                f"F={last['fraudster_catch_rate']*100:5.2f}% TO={last['timeout_rate']*100:5.2f}% "
                f"CondF={last['conditional_fraudster_rate']*100:5.2f}% Rew={last['mean_reward']:+6.3f} "
                f"MI_Y={last['mi_role_market_bin_bits']:.4f}",
                flush=True,
            )

    all_rows.sort(key=lambda x: (x["dynamics"], x["checkpoint"], x["seed"]))
    _write_csv(out_root / "new_09_dynamics_ablation_per_seed.csv", all_rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_focuses", "mean_accusations", "accuse_to_vote_rate",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
        "js_frd_vs_inn_mrk_bits", "js_frd_vs_inn_soc_rel_bits",
    ]
    by_dyn_ckpt = {}
    for d in DYNAMICS:
        by_dyn_ckpt[d] = {
            str(cp): {m: summarize_seeds([r[m] for r in all_rows if r["dynamics"] == d and r["checkpoint"] == cp]) for m in key_metrics}
            for cp in ckpts
        }

    final_cp = ckpts[-1]
    ou_map = {r["seed"]: r for r in all_rows if r["dynamics"] == "OU" and r["checkpoint"] == final_cp}
    paired_vs_ou = {}
    for d in ("IID", "STATIC"):
        d_map = {r["seed"]: r for r in all_rows if r["dynamics"] == d and r["checkpoint"] == final_cp}
        shared = sorted(set(ou_map) & set(d_map))
        paired_vs_ou[f"{d}_minus_OU"] = {
            m: summarize_seeds([d_map[s][m] - ou_map[s][m] for s in shared])
            for m in ("fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward", "mi_role_market_bin_bits")
        }

    (out_root / "new_09_summary.json").write_text(
        json.dumps({"by_dynamics_and_checkpoint": by_dyn_ckpt, "paired_final_vs_OU": paired_vs_ou}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 09 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
