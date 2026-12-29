import argparse
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments_new import c_budget as runner
from decoy.win_register import INVESTIGATOR, CRIMINAL
from scripts.analysis._exact_wilcoxon import exact_wilcoxon_p
import numpy as np
from scipy import stats

BUDGETS = ("clipped", "exact")
PAIRS = tuple(runner.SOURCES)
SEEDS = runner.SEEDS
RATES = ("fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate",
         "miss_rate", "mrk_FRAUDSTER_CONCEAL")
METRICS = RATES + ("mean_reward", "mean_accusations", "mean_observations", "inv_q_size")


def load_exact(path):
    model = runner.train("QQ", 0, True, steps=0, fast=False)
    with np.load(path, allow_pickle=False) as checkpoint:
        for name, q in runner.tables(model):
            keys = checkpoint[name + "_keys"]
            values = checkpoint[name + "_values"]
            q.update((tuple(map(int, k)), v) for k, v in zip(keys, values, strict=True))
            if len(q) != len(keys) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in {path}")
        reg = model[-1]
        reg.episodes_seen = int(checkpoint["episodes_seen"])
        reg.all_history = [INVESTIGATOR if w else CRIMINAL for w in checkpoint["wins"]]
        reg.recent_history.extend(reg.all_history[-reg.recent_size:])
        reg.entropy_history.extend(checkpoint["entropy"])
    return model


def replay(job):
    folder, row = job
    pair, seed = row["pair"], int(row["seed"])
    model = load_exact(folder / f"c_{pair}_{seed}.npz")
    result = runner.evaluate(model, pair, seed, True)
    for k, val in result.items():
        if isinstance(val, str):
            if val != row[k]:
                raise ValueError((pair, seed, k))
        elif not math.isclose(val, float(row[k]), rel_tol=0, abs_tol=1e-12):
            raise ValueError((pair, seed, k, val, row[k]))


def read_rows(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["budget"], r["pair"], int(r["seed"])): r for r in rows}
    expected = {(b, p, s) for b in BUDGETS for p in PAIRS for s in SEEDS}
    if set(by_key) != expected or len(rows) != len(expected):
        raise ValueError("Need exactly one row per budget, learner pairing and seed")
    for (b, p, s), r in by_key.items():
        _, _, offset, stride = runner.SOURCES[p]
        if (int(r["train_episodes"]) != runner.TRAIN or int(r["n_eval_eps"]) != runner.EVAL
                or int(r["eval_seed"]) != offset + stride*s + runner.TRAIN
                or int(r["max_key_budget"]) != (3 if b == "clipped" else 10)):
            raise ValueError((b, p, s, "protocol"))
        f, t, c, miss, _ = (float(r[m]) for m in RATES)
        innocent, trick = float(r["innocent_catch_rate"]), float(r["trickster_catch_rate"])
        np.testing.assert_allclose(
            [f, f + t + innocent + trick, float(r["mean_reward"]), miss],
            [(1-t)*c, 1, 10*f - 10*innocent - 3*trick - t, int(r["missing"])/int(r["lookups"])],
            atol=1e-12, rtol=0)
    return by_key


def estimate(x, paired):
    if len(x) != 10 or not np.isfinite(x).all():
        raise ValueError("Invalid seed vector")
    df = len(x)-1
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    se = sd / math.sqrt(len(x))
    hw = float(stats.t.ppf(.975, df)*se)
    result = dict(n=len(x), mean=m, ci95_half=hw, lower=m-hw, upper=m+hw)
    if paired:
        signs = np.sign(np.round(x, 12))
        result.update(p_t=float(2*stats.t.sf(abs(m/se), df)) if se else None,
                      p_w=exact_wilcoxon_p(x),
                      hedges_gz=(1 - 3/(4*df-1))*m/sd if sd else None,
                      positive=int(sum(signs > 0)), negative=int(sum(signs < 0)),
                      tied=int(sum(signs == 0)))
    return result


def decompose(rows):
    def parts(a, b):
        v0, v1 = 1-float(a["timeout_rate"]), 1-float(b["timeout_rate"])
        c0, c1 = float(a["conditional_fraudster_rate"]), float(b["conditional_fraudster_rate"])
        terms = 100*np.array([(v1-v0)*(c0+c1)/2, (c1-c0)*(v0+v1)/2])
        gap = 100*(float(b["fraudster_catch_rate"])-float(a["fraudster_catch_rate"]))
        if abs(terms.sum()-gap) > 1e-10:
            raise ValueError("Inconsistent voting decomposition")
        return terms

    for label in (*BUDGETS, "Q", "M"):
        by_seed = []
        for s in SEEDS:
            by_trader = []
            for t in ("Q", "M"):
                if label in BUDGETS:
                    a, b = rows[label, "Q"+t, s], rows[label, "M"+t, s]
                    contrast = "MC_minus_Q_" + label
                else:
                    a, b = rows["clipped", label+t, s], rows["exact", label+t, s]
                    contrast = "exact_minus_clipped_" + label
                by_trader.append(parts(a, b))
            by_seed.append(np.mean(by_trader, axis=0))
        for m, x in zip(("voting_part_of_F", "accuracy_part_of_F"), np.asarray(by_seed).T):
            yield dict(contrast=contrast, metric=m, unit="pp", **estimate(x, True),
                       p_holm_interactions=None)


def analyse(rows):
    cells, contrasts = [], []
    for m in METRICS:
        scale = 100 if m in RATES else 1
        def vector(b, pair):
            return scale*np.array([float(rows[b, pair, s][m]) for s in SEEDS])
        z = {b: {p: vector(b, p) for p in PAIRS} for b in BUDGETS}
        for b in BUDGETS:
            # average within seed
            for i in ("Q", "M"):
                z[b][i] = (z[b][i+"Q"] + z[b][i+"M"])/2
            for label, x in z[b].items():
                cells.append(dict(budget=b, pair=label, metric=m,
                                  unit="%" if m in RATES else "raw", **estimate(x, False)))

        def add(name, d):
            contrasts.append(dict(contrast=name, metric=m, unit="pp" if m in RATES else "raw",
                                  **estimate(d, True), p_holm_interactions=None))

        delta = {k: z["exact"][k] - z["clipped"][k] for k in (*PAIRS, "Q", "M")}
        for label, d in delta.items():
            add("exact_minus_clipped_" + label, d)
        add("exact_minus_clipped_average", (delta["Q"]+delta["M"])/2)
        for b in BUDGETS:
            add("MC_minus_Q_" + b, z[b]["M"] - z[b]["Q"])
        add("budget_x_investigator", delta["M"] - delta["Q"])
        add("budget_x_investigator_x_trader", (delta["MM"]-delta["QM"])-(delta["MQ"]-delta["QQ"]))

    contrasts.extend(decompose(rows))
    family = [r for r in contrasts if r["contrast"] == "budget_x_investigator"
              and r["metric"] in RATES[:2]]
    small, large = sorted(family, key=lambda r: r["p_t"])
    small["p_holm_interactions"] = min(1, 2*small["p_t"])
    large["p_holm_interactions"] = max(small["p_holm_interactions"], large["p_t"])
    return cells, contrasts


def main():
    parser = argparse.ArgumentParser(description="Compare clipped and exact budgets.")
    parser.add_argument("--out", type=Path, default=runner.OUT)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    path = args.out / "c_per_seed.csv"
    rows = read_rows(path)
    if args.replay:
        jobs = [(args.out, r) for (b, _, _), r in rows.items() if b == "exact"]
        with mp.get_context("fork").Pool(args.workers) as pool:
            pool.map(replay, jobs)
        print("All 40 exact checkpoint evaluations reproduced.")
    cells, contrasts = analyse(rows)
    for name, vectors in (("c_cells", cells), ("c_contrasts", contrasts)):
        with (args.out / (name+".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=vectors[0].keys())
            w.writeheader()
            w.writerows(vectors)
    report = dict(
        design="Only Investigator key[12] changes. All agents learn jointly. Clipped cells use "
               "replayed new_16–18 checkpoints. Exact cells train from scratch.",
        pairing="Investigator first. Q = Q-learning, M = constant-step MC. Single letters average Trader rules.",
        training=runner.TRAIN, evaluation=runner.EVAL, seeds=SEEDS, alpha=0.1,
        sources=runner.SOURCES, gamma=runner.MAIN_KWARGS["gamma"],
        direction="Interaction = (MC-Q with exact budget) minus (MC-Q with clipped budget).",
        decomposition="For F=V*C, use midpoint C times change in V and midpoint V times change "
                      "in C separately per seed and Trader rule before averaging.",
        inference="Exploratory. Seed-level 95% t intervals. Two-sided paired t and exact signed-rank tests. "
                  "Only the two focal interaction t tests have a Holm-adjusted column.",
        cells=cells, contrasts=contrasts)
    (args.out / "c_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for row in contrasts:
        if row["contrast"] in ("exact_minus_clipped_Q", "exact_minus_clipped_M",
                               "MC_minus_Q_clipped", "MC_minus_Q_exact", "budget_x_investigator"):
            print(f"{row['metric']:26} {row['contrast']:24} {row['mean']:+9.3f} "
                  f"± {row['ci95_half']:7.3f}  p={row['p_t']:.5g} W={row['p_w']:.5g}")


if __name__ == "__main__":
    main()
