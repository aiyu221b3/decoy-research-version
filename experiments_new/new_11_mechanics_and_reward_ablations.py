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
    bin_training_history,
    evaluate_info_and_pooling,
    evaluate_joint_rich,
    save_joint_checkpoint,
    snapshot_register,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_11_mechanics_and_reward_ablations"
REF_09_CSV = RESULTS_ROOT / "new_09_dynamics_ablation" / "new_09_dynamics_ablation_per_seed.csv"

ABLATIONS = {
    "focus_cost_1": {"focus_cost": 1},
    "oracle_targets_true": {"oracle_targets": True},
    "fraud_stealth_scale_0": {"fraud_profit_scale": 0.0},
    "fraud_greedy_scale_2": {"fraud_profit_scale": 2.0},
    "inv_rew_asymmetric_high_risk": {
        "inv_rewards": {
            "fraudster_caught": 10,
            "innocent_caught": -20,
            "trickster_caught": -3,
            None: -1,
        }
    },
    "inv_rew_aggressive_low_pen": {
        "inv_rewards": {
            "fraudster_caught": 10,
            "innocent_caught": -5,
            "trickster_caught": -2,
            None: -2,
        }
    },
    "inv_rew_step_cost_020": {"step_cost": 0.20},
}


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _run_one_job(job):
    ab_idx, ab_name, seed, train_eps, eval_eps, info_eps, out_root = job
    job_dir = Path(out_root) / ab_name / f"seed_{seed}"
    done_marker = job_dir / "summary.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "ablation": ab_name, "seed": seed, "row": payload["flat_row"]}

    t0 = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(MAIN_KWARGS)
    kwargs.update(ABLATIONS[ab_name])

    inv, mrk, soc, hist, train_summ, reg = tr_multi(
        n_eps=train_eps,
        seed=seed,
        **kwargs,
    )

    eval_seed = 110_000_000 + ab_idx * 10_000_000 + seed * 1_000
    eval_summ = evaluate_joint_rich(
        inv, mrk, soc,
        n_eps=eval_eps,
        seed=eval_seed,
        win_register=reg,
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        oracle_targets=kwargs["oracle_targets"],
        fraud_mu=kwargs["fraud_mu"],
        fraud_profit_scale=kwargs["fraud_profit_scale"],
        inv_rewards=kwargs["inv_rewards"],
        step_cost=kwargs["step_cost"],
    )
    info_summ = evaluate_info_and_pooling(
        inv, mrk, soc,
        n_eps=info_eps,
        seed=eval_seed + 500,
        win_register=reg,
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        oracle_targets=kwargs["oracle_targets"],
        fraud_mu=kwargs["fraud_mu"],
        fraud_profit_scale=kwargs["fraud_profit_scale"],
        inv_rewards=kwargs["inv_rewards"],
        step_cost=kwargs["step_cost"],
    )

    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)
    _write_csv(job_dir / "training_bins.csv", bin_training_history(hist, bin_size=bin_size))
    save_joint_checkpoint(job_dir / "checkpoint_final", inv, mrk, soc, reg)

    reg_snap = snapshot_register(reg)
    elapsed = time.perf_counter() - t0
    flat_row = {
        "ablation": ab_name,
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

    done_marker.write_text(
        json.dumps(
            {
                "ablation": ab_name,
                "overrides": {k: (str(v) if isinstance(v, dict) else v) for k, v in ABLATIONS[ab_name].items()},
                "train_summary": train_summ,
                "eval_summary": eval_summ,
                "info_pooling": info_summ,
                "flat_row": flat_row,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"skipped": False, "ablation": ab_name, "seed": seed, "row": flat_row, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--only", nargs="+", choices=list(ABLATIONS.keys()), default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    selected = args.only if args.only is not None else list(ABLATIONS.keys())
    ab_order = list(ABLATIONS.keys())

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        jobs = [(ab_order.index(name), name, 71, 400, 100, 100, str(out_root)) for name in selected]
        workers = min(4, len(jobs))
    else:
        out_root = OUT_DIR
        jobs = [
            (ab_order.index(name), name, s, 100_000, 10_000, 2_000, str(out_root))
            for name in selected
            for s in SEEDS
        ]
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 11: Mechanics & Reward Ablations ({len(selected)} ablations, {len(jobs)} jobs, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_one_job, j) for j in jobs]):
            res = fut.result()
            done += 1
            rows.append(res["row"])
            r = res["row"]
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']:.1f}s)"
            print(
                f"[{done:2d}/{len(jobs)}] {tag:13s} | {res['ablation']:28s} seed={res['seed']:3d} | "
                f"F={r['fraudster_catch_rate']*100:5.2f}% TO={r['timeout_rate']*100:5.2f}% "
                f"CondF={r['conditional_fraudster_rate']*100:5.2f}% Rew={r['mean_reward']:+6.3f} "
                f"FrdC={r['mrk_FRAUDSTER_CONCEAL']:.2f} MI_Y={r['mi_role_market_bin_bits']:.3f}",
                flush=True,
            )

    rows.sort(key=lambda r: (ab_order.index(r["ablation"]), r["seed"]))
    _write_csv(out_root / "new_11_ablations_per_seed.csv", rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "fraud_rew", "trick_rew", "mean_focuses", "mean_accusations",
        "mrk_FRAUDSTER_CONCEAL", "mrk_FRAUDSTER_NORMAL", "mrk_FRAUDSTER_SIGNAL",
        "mi_role_market_bin_bits", "mi_role_soc_rel_bits",
        "js_frd_vs_inn_mrk_bits", "js_frd_vs_inn_soc_rel_bits",
    ]
    summary = {
        name: {m: summarize_seeds([r[m] for r in rows if r["ablation"] == name]) for m in key_metrics}
        for name in selected
    }

    paired_vs_ou = {}
    if not args.smoke and REF_09_CSV.exists():
        with REF_09_CSV.open("r", encoding="utf-8") as f:
            ou_map = {
                int(r["seed"]): r
                for r in csv.DictReader(f)
                if r["dynamics"] == "OU" and int(r["checkpoint"]) == 100_000
            }
        for name in selected:
            a_map = {r["seed"]: r for r in rows if r["ablation"] == name}
            shared = sorted(set(ou_map) & set(a_map))
            if not shared:
                continue
            paired_vs_ou[f"{name}__minus__OU_100k"] = {
                m: summarize_seeds([float(a_map[s][m]) - float(ou_map[s][m]) for s in shared])
                for m in (
                    "fraudster_catch_rate", "innocent_catch_rate", "timeout_rate",
                    "conditional_fraudster_rate", "mean_reward", "mean_focuses",
                    "mrk_FRAUDSTER_CONCEAL", "mi_role_market_bin_bits",
                )
            }

    (out_root / "new_11_summary.json").write_text(
        json.dumps({"by_ablation": summary, "paired_vs_new_09_OU_100k": paired_vs_ou}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 11 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
