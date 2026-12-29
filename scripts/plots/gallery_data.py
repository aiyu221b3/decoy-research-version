import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (71, 74, 77, 101, 104, 107, 131, 134, 137, 149)
JOINT = "new_03_main_joint"
SOURCES = {
    "register.csv": (
        (JOINT,), "alpha_and_register_trace.csv", ("episode", "inv_alpha", "wr_pred_prob")
    ),
    "catch_rates.csv": (
        ("new_01_frozen_q", JOINT, "new_04_fresh_inv_500k"),
        "training_bins.csv", ("bin_end", "fraudster_catch_rate")
    ),
}


def extract(runs, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, (experiments, source, columns) in SOURCES.items():
        rows = []
        for experiment in experiments:
            for seed in SEEDS:
                path = runs / experiment / f"seed_{seed}" / source
                with path.open(newline="", encoding="utf-8") as file:
                    records = list(csv.DictReader(file))
                if [int(row[columns[0]]) for row in records] != list(range(1000, 500001, 1000)):
                    raise ValueError(f"Expected 500 ordered samples at 1,000-episode intervals in {path}")
                # keep raw decimals
                rows.extend((experiment, seed, *(row[k] for k in columns)) for row in records)
        with (destination / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("experiment", "seed", *columns))
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows in {destination / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract training traces for graphs 17 and 23.")
    parser.add_argument("--runs", type=Path, default=ROOT / "results/new_runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results/figure_data")
    args = parser.parse_args()
    extract(args.runs, args.out)
