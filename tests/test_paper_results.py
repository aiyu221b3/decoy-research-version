from itertools import islice, permutations, product
from math import factorial
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from scripts.analysis.verify_abstract_numbers import F, T, C, ACC, SEEDS, fmt
from scripts.analysis.c_budget_stats import analyse, read_rows

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/new_runs"
DEEP = ROOT / "results/deep_studies"
COUNTS = (70, 70, 70, 70, 100, 70, 70, 80, 120, 40, 70, 10, 60, 80, 40, 30, 60, 90)


def data(number):
    folder, = RUNS.glob(f"new_{number:02}_*")
    if number == 10:
        folder /= "vs_new_03"
    path, = folder.glob("*_pairs.csv" if number == 5 else "*_per_seed.csv")
    return pd.read_csv(path)


@pytest.mark.parametrize("run,rows", list(enumerate(COUNTS, 1)))
def test_experiment_grid_and_outcomes(run, rows):
    df = data(run)
    assert len(df) == rows
    if run == 5:
        assert sorted(zip(df.inv_seed, df.trd_seed)) == list(product(SEEDS, repeat=2))
    else:
        groups = [k for k in ("condition", "checkpoint", "dynamics", "policy", "ablation") if k in df]
        for _, block in df.groupby(groups) if groups else [(None, df)]:
            assert sorted(block.seed) == SEEDS
    if run == 12:
        np.testing.assert_allclose(df.foc_on_F - df.foc_off_F, df.delta_foc_F, atol=1e-12)
        return
    rates = df[[F, "innocent_catch_rate", "trickster_catch_rate", T]]
    assert rates.ge(0).all().all() and rates.le(1).all().all()
    np.testing.assert_allclose(rates.sum(axis=1), 1, rtol=0, atol=1e-12)
    voters = df[T] < 1
    np.testing.assert_allclose(df.loc[voters, F], ((1-df[T]) * df[C])[voters], rtol=0, atol=1e-12)


def test_temporal_crossplay():
    pairs = pd.read_csv(DEEP / "study_05_red_queen_pairs.csv")
    steps = [10000, 25000, 50000, 100000, 250000, 500000]
    assert sorted(zip(pairs.seed, pairs.inv_ckpt, pairs.trd_ckpt)) == list(product(SEEDS, steps, steps))
    assert (pairs.n_eval == 1000).all()


def test_budget_statistics():
    folder = RUNS / "c_budget_100k"
    cells, contrasts = analyse(read_rows(folder / "c_per_seed.csv"))
    for name, values in (("cells", cells), ("contrasts", contrasts)):
        saved = pd.read_csv(folder / f"c_{name}.csv")
        frame = pd.DataFrame(values)[saved.columns]
        pd.testing.assert_frame_equal(frame, saved, check_dtype=False, atol=1e-10, rtol=1e-10)


def test_frozen_transfer():
    df = pd.read_csv(DEEP / "transfer_500k.csv")
    assert sorted(zip(df.seed, df.match)) == sorted(product(
        SEEDS, ["Fresh03", "Fresh18", "MC03", "MC18", "Joint03", "Joint18"]))
    assert (df.n_eval_eps == 5000).all()
    for key, expected in [(F, "2.18"), (T, "-2.39"), (C, "-0.14")]:
        wide = df.pivot(index="seed", columns="match", values=key)
        assert fmt(100 * (wide.MC03 - wide.Fresh03).mean()) == expected


def test_budget_timing():
    timing = pd.read_csv(DEEP / "c_budget_support/c_timing_per_seed.csv")
    for mode, source, metric, expected in [
        ("original", "CCC", "vote_early", "61.81"),
        ("original", "EEE", "vote_early", "85.39"),
        ("swap", "ECC", "timeout", "-10.35"),
    ]:
        rows = timing[timing["mode"] == mode]
        wide = rows.pivot(index=["seed", "pair"], columns="sources", values=metric)
        assert list(wide.index) == list(product(SEEDS, ["QM", "QQ"]))
        values = wide[source] if mode == "original" else wide[source] - wide["CCC"]
        assert fmt(values.groupby(level=0).mean().mean()) == expected


TABLES = {
    "table1_main_500k.tex": [
        (1, 500000, None), (2, 500000, None), (3, 500000, None), (7, 500000, None),
        (4, 500000, None), (10, None, "bayes_sequential"), (18, 500000, "mc_inv__q_trd_500k"),
    ],
    "table2_crossover_100k.tex": [
        (18, 100000, "q_inv__q_trd_100k"), (17, 100000, "q_inv__mc_trd"),
        (13, 100000, "fsp_pool_50"), (13, 100000, "two_timescale_6to1"),
        (17, 100000, "mc_inv__q_trd"), (16, 100000, None),
    ],
}


@pytest.mark.parametrize("filename", TABLES)
def test_manuscript_table(filename):
    tex = (ROOT / "manuscript/tables" / filename).read_text()
    rows = [line for line in tex.splitlines() if "&" in line and r"\pm" in line]
    for line, (run, checkpoint, label) in zip(rows, TABLES[filename], strict=True):
        df = data(run)
        if checkpoint is not None:
            df = df[df.checkpoint == checkpoint]
        if label:
            df = df[df["policy" if run == 10 else "condition"] == label]
        assert sorted(df.seed) == SEEDS
        numbers = re.findall(r"(\d+\.\d+)\s*\\pm\s*(\d+\.\d+)", line)
        for field, observed in zip((F, T, C, ACC), numbers, strict=True):
            x = df[field] * (1 if field == ACC else 100)
            expected = fmt(x.mean()), fmt(t.ppf(.975, len(x) - 1) * x.sem())
            assert observed == expected, (filename, run, label, field, expected, observed)


def test_all_crossplay_assignments():
    pairs = data(5)
    assert (pairs.eval_episodes == 5000).all()
    scores = np.stack([
        pairs.pivot(index="inv_seed", columns="trd_seed", values=metric).loc[SEEDS, SEEDS]
        for metric in (F, T)
    ], axis=-1)
    np.testing.assert_allclose(scores * 5000, np.rint(scores * 5000), atol=1e-9, rtol=0)
    counts = np.rint(scores * 5000).astype(np.int64)
    n = len(SEEDS)
    total = counts.sum(axis=(0, 1))
    original = n * counts.trace(axis1=0, axis2=1) - total
    assert original[0] < 0 < original[1]
    extreme = np.zeros(2, dtype=int)
    assignments = permutations(range(n))
    seen = 0
    while batch := list(islice(assignments, 32768)):
        trace = counts[np.arange(n), np.asarray(batch)].sum(axis=1)
        extreme += (np.abs(n * trace - total) >= np.abs(original)).sum(axis=0)
        seen += len(batch)
    assert seen == factorial(n)
    assert extreme.tolist() == [1, 1]
