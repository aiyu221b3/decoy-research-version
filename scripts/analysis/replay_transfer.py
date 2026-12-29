import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from experiments_new._common import (
    RESULTS_ROOT, SEEDS, evaluate_joint_rich, load_joint_checkpoint,
)
from scripts.analysis.study_06_timeout_forensics_and_lesions import load_fresh_inv


def evaluate_seed(seed):
    directory = Path(f"seed_{seed}/checkpoint_500000")
    joint, *joint_traders = load_joint_checkpoint(
        RESULTS_ROOT / "new_03_main_joint" / directory, seed=seed + 6100
    )
    mc, *mc_traders = load_joint_checkpoint(
        RESULTS_ROOT / "new_18_final_polish_mc_500k/mc_inv__q_trd_500k" / directory
    )
    rows = []
    for name, agent in (("Fresh", load_fresh_inv(seed)), ("MC", mc), ("Joint", joint)):
        for run, (market, replies, register) in (("03", joint_traders), ("18", mc_traders)):
            scores = evaluate_joint_rich(
                agent, market, replies, n_eps=5000, seed=817_000_000 + seed,
                win_register=register,
            )
            scalars = {k: v for k, v in scores.items() if not isinstance(v, dict)}
            rows.append(dict(seed=seed, match=name + run, **scalars))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Replay six frozen policy combinations at 500k.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT.parent / "deep_studies/transfer_500k.csv")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out path for the replay.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(evaluate_seed, SEEDS) for r in group]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, mode="x")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
