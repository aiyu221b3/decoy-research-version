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

from decoy.environment import Role
from decoy.multi_training import tr_multi
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import (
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

OUT_DIR = RESULTS_ROOT / "new_03_main_joint"
CHECKPOINTS = (0, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _eval_and_pack_checkpoint(cp, seed, inv, mrk, soc, reg, eval_eps, info_eps, ckpt_dir, kwargs):
    eval_seed = 300_000_000 + seed * 1_000_000 + cp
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
    if cp > 0:
        save_joint_checkpoint(ckpt_dir, inv, mrk, soc, reg)

    reg_snap = snapshot_register(reg)
    flat_row = {
        "experiment": "new_03_main_joint",
        "seed": int(seed),
        "checkpoint": int(cp),
        "alpha_inv": float(inv.alpha),
        "wr_episodes_seen": reg_snap["episodes_seen"],
        "wr_decisive_eps": reg_snap["decisive_episodes"],
        "wr_pred_winner": reg_snap["predicted_winner"],
        "wr_pred_prob": reg_snap["predicted_prob"],
        "wr_commit_stationary": reg_snap["commit_stationary"],
        **{k: v for k, v in eval_summ.items() if not isinstance(v, dict)},
        **info_summ,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "summary.json").write_text(
        json.dumps(
            {
                "checkpoint": int(cp),
                "seed": int(seed),
                "eval_summary": eval_summ,
                "info_pooling": info_summ,
                "win_register": {
                    k: v for k, v in reg_snap.items()
                    if k not in ("all_history", "recent_history", "entropy_history")
                },
                "flat_row": flat_row,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return flat_row


def _run_one_seed(job):
    seed, train_eps, checkpoints, eval_eps, info_eps, out_root = job
    seed_dir = Path(out_root) / f"seed_{seed}"
    done_marker = seed_dir / "seed_done.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "seed": seed, "rows": payload["checkpoint_rows"], "first_commit": payload["first_commit"]}

    t0 = time.perf_counter()
    seed_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(MAIN_KWARGS)
    ckpt_set = set(checkpoints)
    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)

    ckpt_rows = []
    trace_rows = []
    first_commit = {"episode": None, "side": None, "pred_prob": None}

    if 0 in ckpt_set:
        inv0 = QLearning(inv_action_space(), alpha=kwargs["alpha_inv"], gamma=kwargs["gamma"], epsilon=0.0)
        mrk0 = {r: QLearning(trd_space(), alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"], epsilon=0.0) for r in Role}
        soc0 = {r: QLearning(SOCIAL_ACTIONS, alpha=kwargs["alpha_trd"], gamma=kwargs["gamma"], epsilon=0.0) for r in Role}
        reg0 = WinRegister()
        r0 = _eval_and_pack_checkpoint(0, seed, inv0, mrk0, soc0, reg0, eval_eps, info_eps, seed_dir / "checkpoint_000000", kwargs)
        ckpt_rows.append(r0)

    def on_episode(ep, env, inv, mrk, soc, reg, hist):
        if first_commit["episode"] is None and ep >= reg.min_episodes:
            side = reg.should_commit(ep - 1, train_eps)
            if side is not None:
                _, p = reg.predict()
                first_commit["episode"] = int(ep)
                first_commit["side"] = side
                first_commit["pred_prob"] = None if p is None else float(p)

        if ep % bin_size == 0 or ep == train_eps:
            w, p = reg.predict()
            trace_rows.append({
                "episode": int(ep),
                "inv_alpha": float(inv.alpha),
                "inv_epsilon": float(inv.epsilon),
                "wr_decisive": int(reg.decisive_episodes),
                "wr_pred_winner": w,
                "wr_pred_prob": None if p is None else float(p),
                "inv_q_size": len(inv.q),
            })

        if ep in ckpt_set:
            row = _eval_and_pack_checkpoint(
                ep, seed, inv, mrk, soc, reg, eval_eps, info_eps,
                seed_dir / f"checkpoint_{ep:06d}", kwargs,
            )
            ckpt_rows.append(row)
            print(
                f"  [seed={seed:3d} ep={ep:6,d}] F={row['fraudster_catch_rate']*100:5.2f}% "
                f"TO={row['timeout_rate']*100:5.2f}% CondF={row['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={row['mean_reward']:+6.3f} alpha={row['alpha_inv']:.3f} "
                f"JS_soc={row['js_frd_vs_inn_soc_rel_bits']:.3f}",
                flush=True,
            )

    _, _, _, hist, train_summ, reg = tr_multi(
        n_eps=train_eps,
        seed=seed,
        checkpoint_callback=on_episode,
        **kwargs,
    )

    bins = bin_training_history(hist, bin_size=bin_size)
    _write_csv(seed_dir / "training_bins.csv", bins)
    _write_csv(seed_dir / "alpha_and_register_trace.csv", trace_rows)

    elapsed = time.perf_counter() - t0
    done_payload = {
        "seed": int(seed),
        "train_episodes": int(train_eps),
        "checkpoints": list(checkpoints),
        "config": kwargs,
        "first_commit": first_commit,
        "train_summary": train_summ,
        "wall_seconds": round(elapsed, 2),
        "checkpoint_rows": ckpt_rows,
    }
    done_marker.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    return {"skipped": False, "seed": seed, "rows": ckpt_rows, "first_commit": first_commit, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        ckpts = (0, 300, 600)
        jobs = [(s, 600, ckpts, 100, 100, str(out_root)) for s in (71, 74)]
        workers = 2
    else:
        out_root = OUT_DIR
        ckpts = CHECKPOINTS
        jobs = [(s, 500_000, ckpts, 10_000, 2_000, str(out_root)) for s in SEEDS]
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 03: Main Joint 500k ({len(jobs)} seeds, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    commit_log = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_seed, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res["rows"])
            commit_log[str(res["seed"])] = res["first_commit"]
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']/60:.1f}m)"
            last = res["rows"][-1]
            print(
                f"==> {tag} seed={res['seed']:3d} | 500k F={last['fraudster_catch_rate']*100:5.2f}% "
                f"TO={last['timeout_rate']*100:5.2f}% CondF={last['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={last['mean_reward']:+6.3f} | commit={res['first_commit']}",
                flush=True,
            )

    all_rows.sort(key=lambda x: (x["checkpoint"], x["seed"]))
    _write_csv(out_root / "new_03_main_joint_per_seed.csv", all_rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_observations", "mean_accusations", "mean_votes", "mean_focuses",
        "accuse_to_vote_rate", "acc_target_FRAUDSTER", "foc_target_FRAUDSTER",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
        "js_frd_vs_inn_mrk_bits", "js_frd_vs_inn_soc_rel_bits",
    ]
    summary_by_ckpt = {}
    for cp in ckpts:
        sub = [r for r in all_rows if r["checkpoint"] == cp]
        if sub:
            summary_by_ckpt[str(cp)] = {m: summarize_seeds([r[m] for r in sub]) for m in key_metrics}

    (out_root / "new_03_summary.json").write_text(
        json.dumps({"by_checkpoint": summary_by_ckpt, "first_commits": commit_log}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 03 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
