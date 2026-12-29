import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis._exact_wilcoxon import exact_wilcoxon_p

STUDIES = ROOT / "results/deep_studies"
SEEDS = (71, 74, 77, 101, 104, 107, 131, 134, 137, 149)
BLOCKS = ("100k_Q", "100k_MC", "500k_Q")
GROUP = ["panel", "seed", "investigator", "traders_trained_with"]
METRICS = ["F", "TO", "C", "reward"]
VALUE = {"F": 10, "I": -10, "T": -3, "X": -1}


def score_cell(df):
    n = len(df)
    assert n == 2000 and np.array_equal(df.episode, np.arange(n))
    roles = np.array([list(x) for x in df.roles])
    assert (np.sort(roles, axis=1) == ["F", "I", "T"]).all()
    out = df.outcome.to_numpy()
    factual = df.reward.to_numpy()
    assert np.array_equal(df.outcome.map(VALUE), factual)
    timed = out == "X"
    vote = df.final_legal_target.to_numpy()
    assert df.final_legal_target.isin([-1, 0, 1, 2]).all()
    legal = vote >= 0
    assert (legal | timed).all()
    assert np.array_equal(roles[~timed, vote[~timed]], out[~timed])
    final = roles[timed & legal, vote[timed & legal]]
    proposal = df.proposal_at_two.to_numpy()
    assert df.proposal_at_two.isin([-1, 0, 1, 2]).all()
    take = proposal >= 0
    bins = df[["bin0", "bin1", "bin2"]].to_numpy()
    assert np.isnan(bins[~take]).all() and np.isin(bins[take], (-1, 0, 1)).all()
    keep = np.eye(3)[proposal[take]]
    top = bins[take] == bins[take].max(axis=1, keepdims=True)
    ties = top.sum(axis=1)
    policies = {"keep": keep, "market": top / ties[:, None],
                "random": np.full_like(keep, 1 / 3)}
    correct = roles[take] == "F"
    utility = np.where(correct, 10, np.where(roles[take] == "I", -10, -3))
    assert np.array_equal(proposal[take & ~timed], vote[take & ~timed])
    row = dict(n=n, trigger=take.sum(), ties=(ties > 1).sum(),
               timeout_removed=(timed & take).sum(), last_legal=len(final),
               last_catch=(final == "F").sum(), last_sum=sum(VALUE[r] for r in final),
               accusations=df.accusations.sum(), timeout_accusations=df.accusations[timed].sum())

    def add(label, catches, timeouts, reward):
        row.update({label + "_F": 100 * catches / n, label + "_TO": 100 * timeouts / n,
                    label + "_C": 100 * catches / (n - timeouts), label + "_reward": reward / n})

    add("base", (out == "F").sum(), timed.sum(), factual.sum())
    for label, weights in policies.items():
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        hit = (weights * correct).sum(axis=1)
        rew = (weights * utility).sum(axis=1)
        add(label, (out[~take] == "F").sum() + hit.sum(), timed[~take].sum(),
            factual[~take].sum() + rew.sum())
        row[label + "_gain_from_timeouts"] = hit[timed[take]].sum()
        row[label + "_gain_from_errors"] = hit[(~timed & (out != "F"))[take]].sum()
        row[label + "_lost_correct"] = (1 - hit[out[take] == "F"]).sum()
        net = (row[label + "_gain_from_timeouts"] + row[label + "_gain_from_errors"]
               - row[label + "_lost_correct"])
        assert abs(100 * net / n - (row[label + "_F"] - row["base_F"])) < 1e-10
    assert row["keep_lost_correct"] == row["keep_gain_from_errors"] == 0
    return row


def per_seed(data):
    assert set(data.panel) == set(BLOCKS) | {"study06", "repeat"}
    assert len(data) == 280_000
    paired = data[data.panel.isin(BLOCKS)]
    groups = paired.groupby(["panel", "seed", "episode"])
    assert groups.size().eq(4).all() and groups.roles.nunique().eq(1).all()
    rows = [dict(**dict(zip(GROUP, key)), **score_cell(sub)) for key, sub in data.groupby(GROUP)]
    cells = pd.DataFrame(rows).set_index(GROUP).sort_index()
    for label in ("study06", "repeat", *BLOCKS):
        rules = ["Q", "MC"] if label in BLOCKS else ["Q"]
        expected = pd.MultiIndex.from_product([SEEDS, rules, rules])
        assert cells.loc[label].index.equals(expected.sort_values())
    original = cells.loc["study06"].droplevel([1, 2])
    path = STUDIES / "study_06_forensics_and_lesions.csv"
    if path.exists():
        saved = pd.read_csv(path)
        intact = saved[(saved.agent_tag == "joint_self") & (saved.lesion == "intact")]
        ref = intact.set_index("seed").loc[list(SEEDS)]
        for key, values in {
            "n": ref.n_eval, "base_F": 100 * ref.fraudster_catch_rate,
            "base_TO": 100 * ref.timeout_rate, "base_reward": ref.mean_reward,
            "timeout_accusations": ref.to_mean_acc * ref.timeout_rate * ref.n_eval,
        }.items():
            np.testing.assert_allclose(original[key], values, atol=1e-9, rtol=0)
    assert original.last_legal.sum() == 3996 and original.last_catch.sum() == 829
    return cells


def estimates(cells):
    results = []

    def interval(panel, contrast, metric, values, test=False):
        assert tuple(values.index) == SEEDS
        x = np.asarray(values, dtype=float)
        assert np.isfinite(x).all()
        mean = x.mean()
        hw = stats.t.ppf(0.975, 9) * stats.sem(x)
        record = dict(panel=panel, contrast=contrast, metric=metric,
                      mean=mean, half_width=hw, lower=mean-hw, upper=mean+hw)
        if test:
            loo = (x.sum() - x) / 9
            d = np.round(x, 12)
            p = stats.ttest_1samp(x, 0).pvalue if np.ptp(d) else np.nan
            record.update(positive=(d > 0).sum(), negative=(d < 0).sum(), ties=(d == 0).sum(),
                          p_t=p, p_W=exact_wilcoxon_p(x), loo_min=loo.min(), loo_max=loo.max())
        results.append(record)

    for panel in ("study06", "repeat"):
        sub = cells.loc[panel].droplevel([1, 2])
        interval(panel, "last_vote", "reward", sub.last_sum / sub.last_legal)
        interval(panel, "last_vote", "F", 100 * sub.last_catch / sub.last_legal)
        for m in METRICS:
            for policy in ("base", "keep", "market", "random"):
                interval(panel, policy, m, sub[policy + "_" + m])
            for a, b in (("keep", "base"), ("market", "base"), ("market", "keep"),
                         ("random", "base"), ("market", "random")):
                interval(panel, a + "-" + b, m, sub[a + "_" + m] - sub[b + "_" + m], True)

    for panel, blocks in [("100k", BLOCKS[:2]), ("500k", BLOCKS[2:]),
                          ("100k_Q", BLOCKS[:1]), ("100k_MC", BLOCKS[1:2])]:
        def block_rows(who, partner):
            return cells.loc[[(b, s, who, partner) for b in blocks for s in SEEDS]].droplevel([2, 3])

        def paired(who, partner):
            return block_rows(who, partner).groupby("seed").mean()

        qq, mq = paired("Q", "Q"), paired("MC", "Q")
        qm, mm = paired("Q", "MC"), paired("MC", "MC")
        for m in METRICS:
            k = "base_" + m
            # investigator first
            inv = ((mq[k]-qq[k]) + (mm[k]-qm[k])) / 2
            partners = ((qm[k]-qq[k]) + (mm[k]-mq[k])) / 2
            np.testing.assert_allclose(inv + partners, mm[k] - qq[k], atol=1e-11, rtol=0)
            for name, x in {"own": mm[k]-qq[k], "vs_Q_partners": mq[k]-qq[k],
                            "vs_MC_partners": mm[k]-qm[k], "common": inv,
                            "partner_change": partners}.items():
                interval(panel, name, m, x, True)
            for name, x in {"Q_Q": qq, "MC_Q": mq, "Q_MC": qm, "MC_MC": mm}.items():
                interval(panel, name, m, x[k])
        parts = []
        for partner in ("Q", "MC"):
            q, m = block_rows("Q", partner), block_rows("MC", partner)
            frequency = (q.base_TO - m.base_TO) * (m.base_C + q.base_C) / 200
            accuracy = (m.base_C - q.base_C) * (1 - (m.base_TO + q.base_TO) / 200)
            np.testing.assert_allclose(frequency + accuracy, m.base_F - q.base_F, atol=1e-11, rtol=0)
            parts.append(pd.DataFrame(dict(frequency=frequency, accuracy=accuracy,
                                           difference=frequency - accuracy)))
        parts = pd.concat(parts).groupby("seed").mean()
        for key in parts.columns:
            interval(panel, "common_" + key, "F", parts[key], True)
        for learner, left, right in (("Q", qq, qm), ("MC", mq, mm)):
            for a, b in (("keep", "base"), ("market", "base"), ("market", "keep")):
                for k in METRICS:
                    ak, bk = a + "_" + k, b + "_" + k
                    effect = ((left[ak] - left[bk]) + (right[ak] - right[bk])) / 2
                    interval(panel, learner + "_" + a + "-" + b, k, effect, True)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Compute paired estimates from archived trajectories.")
    parser.add_argument("--episodes", type=Path, default=STUDIES / "study_09/episodes.csv.gz")
    parser.add_argument("--save-dir", type=Path, help="Write tables to a new directory")
    args = parser.parse_args()
    cells = per_seed(pd.read_csv(args.episodes))
    summary = estimates(cells)
    selected = summary.panel.isin(["study06", "repeat", "100k", "500k"])
    contrasts = ["base", "keep-base", "market-base", "market-keep", "common",
                 "vs_Q_partners", "vs_MC_partners", "own"]
    print(summary[selected & summary.contrast.isin(contrasts)].round(5).to_string(index=False))
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=False)
        cells.to_csv(args.save_dir / "cells.csv")
        summary.to_csv(args.save_dir / "estimates.csv", index=False)


if __name__ == "__main__":
    main()
