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

from experiments_new._common import (
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    evaluate_joint_rich,
    load_joint_checkpoint,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_05_crossplay_10x10"
SOURCE_DIR = RESULTS_ROOT / "new_03_main_joint"


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _write_square_matrix(path, seeds, rows, metric):
    lookup = {(r["inv_seed"], r["trd_seed"]): r[metric] for r in rows}
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["inv_seed"] + [f"trd_{s}" for s in seeds])
        for si in seeds:
            w.writerow([si] + [lookup[(si, sj)] for sj in seeds])


def _run_one_pair(job):
    inv_seed, trd_seed, inv_ckpt_dir, trd_ckpt_dir, eval_eps, out_root = job
    pair_dir = Path(out_root) / "pairs"
    pair_file = pair_dir / f"inv_{inv_seed}__trd_{trd_seed}.json"

    if pair_file.exists():
        return {"skipped": True, "row": json.loads(pair_file.read_text(encoding="utf-8"))}

    t0 = time.perf_counter()
    pair_dir.mkdir(parents=True, exist_ok=True)

    inv, _, _, _ = load_joint_checkpoint(inv_ckpt_dir, seed=0)
    _, mrk, soc, reg = load_joint_checkpoint(trd_ckpt_dir, seed=0)

    eval_seed = 500_000_000 + inv_seed * 100_000 + trd_seed * 100
    ev = evaluate_joint_rich(
        inv, mrk, soc,
        n_eps=eval_eps,
        seed=eval_seed,
        win_register=reg,
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )

    row = {
        "inv_seed": int(inv_seed),
        "trd_seed": int(trd_seed),
        "is_self_play": bool(inv_seed == trd_seed),
        "eval_episodes": int(eval_eps),
        **{k: v for k, v in ev.items() if not isinstance(v, dict)},
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    pair_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return {"skipped": False, "row": row}


def _decompose_matrix(seeds, rows, metric):
    n = len(seeds)
    mat = np.zeros((n, n), dtype=float)
    idx = {s: k for k, s in enumerate(seeds)}
    for r in rows:
        mat[idx[r["inv_seed"]], idx[r["trd_seed"]]] = float(r[metric])

    diag = np.diag(mat)
    off_mask = ~np.eye(n, dtype=bool)
    off_vals = mat[off_mask]

    row_off_means = np.array([mat[i, off_mask[i]].mean() for i in range(n)])
    col_off_means = np.array([mat[off_mask[:, j], j].mean() for j in range(n)])

    grand = float(mat.mean())
    row_eff = mat.mean(axis=1, keepdims=True) - grand
    col_eff = mat.mean(axis=0, keepdims=True) - grand
    resid = mat - (grand + row_eff + col_eff)

    return {
        "diagonal": summarize_seeds(diag),
        "off_diagonal_all_pairs": {
            "n": int(len(off_vals)),
            "mean": float(np.mean(off_vals)),
            "sd": float(np.std(off_vals, ddof=1)) if len(off_vals) > 1 else 0.0,
        },
        "paired_diag_minus_inv_offdiag": summarize_seeds(diag - row_off_means),
        "paired_diag_minus_trd_offdiag": summarize_seeds(diag - col_off_means),
        "variance_decomposition": {
            "grand_mean": grand,
            "inv_row_sd": float(np.std(row_eff.ravel(), ddof=1)) if n > 1 else 0.0,
            "trd_col_sd": float(np.std(col_eff.ravel(), ddof=1)) if n > 1 else 0.0,
            "interaction_residual_sd": float(np.std(resid.ravel(), ddof=1)) if resid.size > 1 else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        src_root = SOURCE_DIR / "_smoke_test"
        out_root = OUT_DIR / "_smoke_test"
        seeds = (71, 74)
        ckpt_name = "checkpoint_000600"
        eval_eps = 100
        workers = 2
    else:
        src_root = SOURCE_DIR
        out_root = OUT_DIR
        seeds = SEEDS
        ckpt_name = "checkpoint_500000"
        eval_eps = 5_000
        workers = args.workers

    for s in seeds:
        p = src_root / f"seed_{s}" / ckpt_name
        if not p.exists():
            raise FileNotFoundError(f"Missing new_03 checkpoint: {p} — run new_03_main_joint.py first.")

    jobs = [
        (
            si,
            sj,
            str(src_root / f"seed_{si}" / ckpt_name),
            str(src_root / f"seed_{sj}" / ckpt_name),
            eval_eps,
            str(out_root),
        )
        for si in seeds
        for sj in seeds
    ]
    workers = min(workers, len(jobs))
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"=== NEW EXP 05: {len(seeds)}x{len(seeds)} Cross-Play ({len(jobs)} pairs x {eval_eps:,} eps, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_pair, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            rows.append(res["row"])
            if done % 10 == 0 or done == len(jobs):
                r = res["row"]
                print(
                    f"[{done:3d}/{len(jobs)}] (Inv {r['inv_seed']:3d} vs Trd {r['trd_seed']:3d}) "
                    f"F={r['fraudster_catch_rate']*100:5.2f}% TO={r['timeout_rate']*100:5.2f}% "
                    f"Rew={r['mean_reward']:+6.3f}",
                    flush=True,
                )

    rows.sort(key=lambda r: (r["inv_seed"], r["trd_seed"]))
    _write_csv(out_root / "new_05_crossplay_10x10_pairs.csv", rows)

    matrix_metrics = (
        "fraudster_catch_rate",
        "mean_reward",
        "timeout_rate",
        "conditional_fraudster_rate",
    )
    summary = {}
    for m in matrix_metrics:
        _write_square_matrix(out_root / f"matrix_{m}.csv", seeds, rows, m)
        summary[m] = _decompose_matrix(seeds, rows, m)

    (out_root / "new_05_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    f_dec = summary["fraudster_catch_rate"]
    r_dec = summary["mean_reward"]
    print(
        f"\nCross-Play Summary (Fraudster catch): "
        f"Diag={f_dec['diagonal']['mean']*100:.2f}% ± {f_dec['diagonal']['t_hw']*100:.2f}% | "
        f"OffDiag={f_dec['off_diagonal_all_pairs']['mean']*100:.2f}% | "
        f"InvRowSD={f_dec['variance_decomposition']['inv_row_sd']*100:.2f}% vs "
        f"TrdColSD={f_dec['variance_decomposition']['trd_col_sd']*100:.2f}%"
    )
    print(
        f"Cross-Play Summary (Mean reward):     "
        f"Diag={r_dec['diagonal']['mean']:+.3f} ± {r_dec['diagonal']['t_hw']:.3f} | "
        f"OffDiag={r_dec['off_diagonal_all_pairs']['mean']:+.3f}"
    )
    print(f"NEW EXP 05 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
