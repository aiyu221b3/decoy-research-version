import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis._exact_wilcoxon import exact_wilcoxon_p

RUNS = ROOT / "results/new_runs"
STUDIES = ROOT / "results/deep_studies"
SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
F, T, C = "fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate"
ACC, OBS = "mean_accusations", "mean_observations"
MIXED = "new_18_final_polish_mc_500k"
QQ100, MQ500 = "q_inv__q_trd_100k", "mc_inv__q_trd_500k"


def aligned(rows):
    data = rows.set_index("seed").sort_index()
    if data.index.tolist() != SEEDS:
        raise ValueError(f"Unexpected seeds: {data.index.tolist()}")
    if not data[T].between(0, 1, inclusive="left").all():
        raise ValueError("Invalid timeout rate or undefined accuracy among votes")
    np.testing.assert_allclose(data[F], (1 - data[T]) * data[C], atol=1e-12, rtol=0)
    return data


def cell(run, checkpoint, condition=None):
    (path,) = RUNS.glob(f"new_{run:02d}_*/new_{run:02d}_*_per_seed.csv")
    rows = pd.read_csv(path)
    if condition is not None:
        rows = rows[rows.condition == condition]
    data = aligned(rows[rows.checkpoint == checkpoint])
    np.testing.assert_array_equal(data.n_eval_eps, 5000 if checkpoint == 100_000 else 10000)
    if run in (16, 17, 18):
        np.testing.assert_allclose(data.alpha, 0.10)
    if run == 7:
        np.testing.assert_allclose(data.alpha_inv, 0.10)
    totals = data[F] + data[T] + data.innocent_catch_rate + data.trickster_catch_rate
    np.testing.assert_allclose(totals, 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.mean_votes, 1 - data[T], atol=1e-12, rtol=0)
    return data


def fmt(value):
    return str(Decimal(str(round(float(value), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def report(label, x, scale=100, *, ref=None, paired=False):
    x = np.asarray(x, dtype=float)
    if x.shape != (len(SEEDS),) or not np.isfinite(x).all():
        raise ValueError(label)
    mean = x.mean()
    half = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    if ref is not None:
        np.testing.assert_allclose([mean, half], [ref["mean"], ref["t_hw"]],
                                   rtol=0, atol=1e-10, err_msg=label)
    m, h, lo, hi = (fmt(v * scale) for v in (mean, half, mean - half, mean + half))
    msg = f"{label:35} {m:>7} +/- {h:>5}  [{lo}, {hi}]"
    if paired:
        p = stats.ttest_1samp(x, 0).pvalue
        d = np.round(x, 12)
        msg += (f"  +/−/0={sum(d>0)}/{sum(d<0)}/{sum(d==0)}"
                f"  paired p={p:.5g}  exact W p={exact_wilcoxon_p(d):.9g}")
    print(msg)


def crossover(summary):
    qq = cell(18, 100_000, QQ100)
    qm = cell(17, 100_000, "q_inv__mc_trd")
    mq = cell(17, 100_000, "mc_inv__q_trd")
    mm = cell(16, 100_000)
    print("\n100k, fixed step size 0.10. First letter Investigator, second Traders.")
    for key, metric in [(F, "catch"), (T, "timeout"), (C, "correct among votes"),
                        (ACC, "accusations"), (OBS, "inspections")]:
        scale = 1 if key in (ACC, OBS) else 100
        a, b, c, d = (arm[key] for arm in (qq, qm, mq, mm))
        ref = summary["matched_2x2_100k"].get(key, {})
        if ref:
            for letter, values in zip(("qq", "qm", "mq", "mm"), (a, b, c, d)):
                np.testing.assert_allclose(values.mean(), ref["cell_" + letter]["mean"], atol=1e-12, rtol=0)
        report("Q Investigator, " + metric, (a + b) / 2, scale)
        report("MC Investigator, " + metric, (c + d) / 2, scale)
        report("Investigator change, " + metric, ((c - a) + (d - b)) / 2, scale,
               ref=ref.get("main_inv_mc_minus_q"), paired=True)
    gain = ((mq[F] - qq[F]) + (mm[F] - qm[F])) / 2
    report("Catch change with Q Traders", mq[F] - qq[F], paired=True)
    report("Catch change with MC Traders", mm[F] - qm[F], paired=True)
    report("Trader change, catch", ((qm[F] - qq[F]) + (mm[F] - mq[F])) / 2, paired=True)
    report("Interaction, catch", (mm[F] - qm[F]) - (mq[F] - qq[F]), paired=True)

    def split(q, m):
        frequency = (q[T] - m[T]) * (m[C] + q[C]) / 2
        accuracy = (m[C] - q[C]) * (1 - (m[T] + q[T]) / 2)
        return frequency, accuracy

    freq, acc = np.mean([split(qq, mq), split(qm, mm)], axis=0)
    np.testing.assert_allclose(freq + acc, gain, atol=1e-12, rtol=0)
    report("Voting frequency component", freq, paired=True)
    report("Conditional accuracy component", acc, paired=True)
    print("Frequency share of mean gain:", fmt(100 * freq.mean() / gain.mean()) + "%")
    for name, left, right in [("Q", qq, qm), ("MC", mq, mm)]:
        volume = ((qq[T] - mq[T]) * left[C] + (qm[T] - mm[T]) * right[C]) / 2
        print(f"  Holding accuracy at {name}: {fmt(100 * volume.mean() / gain.mean())}%"
              f" of mean gain, larger component in {sum(volume > gain / 2)}/10 seeds")


def long_runs(summary):
    print("\n500k, separate training schedules. Baseline uses adaptive Investigator steps.")
    joint = cell(3, 500_000)
    reference = json.loads((RUNS / "new_03_main_joint/new_03_summary.json").read_text())["by_checkpoint"]["500000"]
    for key, name in [(F, "catch"), (T, "timeout"), (C, "correct among votes"), (ACC, "accusations")]:
        report("Joint Q, " + name, joint[key], 1 if key == ACC else 100, ref=reference[key])
    report("Wrong votes / all episodes", 1 - joint[T] - joint[F])
    counts = [round((joint.n_eval_eps * x).sum()) for x in
              (joint[F], joint[T], joint.innocent_catch_rate + joint.trickster_catch_rate)]
    print("Pooled counts (caught, timed out, voted incorrectly):", *counts)
    fresh = cell(4, 500_000)
    report("Fresh Q vs frozen joint Traders", fresh[F])
    fixed = cell(7, 500_000)
    mc = cell(18, 500_000, MQ500)
    report("Fixed Q/Q, catch", fixed[F])
    mc_ref = summary["by_condition_and_checkpoint"][MQ500]["500000"]
    report("MC/Q, catch", mc[F], ref=mc_ref[F])
    report("MC/Q, timeout", mc[T], ref=mc_ref[T])
    report("MC/Q minus fixed Q/Q, catch", mc[F] - fixed[F], paired=True,
           ref=summary["matched_500k_contrasts"]["vs_fixed_q_new07_500k"][F])
    transfer = pd.read_csv(STUDIES / "transfer_500k.csv")
    mc03, fresh03 = (aligned(transfer[transfer.match == match]) for match in ("MC03", "Fresh03"))
    report("Post hoc MC vs frozen joint Traders", mc03[F])
    report("Post hoc fresh Q vs same Traders", fresh03[F])
    report("Post hoc MC minus fresh Q, catch", mc03[F] - fresh03[F], paired=True)


def replay(seed):
    from decoy.environment import DecoyEnv, InvAction
    from decoy.multi_runner import run_multi
    from decoy.training import mk_dual_q
    from experiments_new._common import load_joint_checkpoint

    inv, market, social, reg = load_joint_checkpoint(
        RUNS / "new_03_main_joint" / f"seed_{seed}" / "checkpoint_500000", seed=seed + 6100)
    env = DecoyEnv(rng=np.random.default_rng(616_000_000 + seed * 1000))
    traders = mk_dual_q(market, social, eps=0.0, trick_advisor=reg,
                        episode_no=0, total_episodes=reg.episodes_seen, oracle_targets=False)
    tally = Counter()

    def choose(state, legal):
        nonlocal vote
        vote = next((seat for kind, seat in legal if kind == InvAction.VOTE), None)
        return inv.act(state, available_actions=legal, epsilon=0.0)

    for _ in range(2000):
        vote = None
        episode, _, outcome = run_multi(env, choose, traders, env.inv_q_state, env.trd_q_state)
        if outcome is not None:
            tally["caught"] += int(outcome == "fraudster_caught")
            continue
        tally["timeouts"] += 1
        tally["accusations"] += sum(t.action[0] == InvAction.ACCUSE for t in episode.transitions)
        tally[episode.transitions[-1].action[0].name] += 1
        if vote is not None:
            tally["vote_legal"] += 1
            tally[env.roles[vote].name] += 1
            tally["vote_reward"] += env.inv_reward(env.outcome(vote))
            tally["timeout_reward"] += env.inv_reward(None)
    return tally


def forensics(do_replay):
    print("\nStudy 06, separate evaluation of the 500k joint Q checkpoint.")
    data = pd.read_csv(STUDIES / "study_06_forensics_and_lesions.csv")
    data = aligned(data[(data.agent_tag == "joint_self") & (data.lesion == "intact")])
    np.testing.assert_array_equal(data.n_eval, 2000)
    np.testing.assert_allclose(data.to_mean_acc + data.to_mean_obs, 10)
    report("Timeouts, this sample only", data[T])
    report("Accusations per timeout", data.to_mean_acc, 1)
    report("Inspections per timeout", data.to_mean_obs, 1)
    if not do_replay:
        return
    print("Replaying trusted local checkpoints ...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = pd.DataFrame(list(pool.map(replay, SEEDS)), index=SEEDS).fillna(0)
    for counts, expected in [(rows.caught, data.n_eval * data[F]),
                             (rows.timeouts, data.n_eval * data[T]),
                             (rows.accusations, rows.timeouts * data.to_mean_acc)]:
        np.testing.assert_allclose(counts, expected, atol=1e-9, rtol=0)
    print("Post hoc counts pooled over replayed episodes:", rows.sum().to_dict())
    pooled = rows.sum()
    print("Correct legal votes just before timeout, pooled:",
          fmt(100 * pooled.FRAUDSTER / pooled.vote_legal) + "%")
    print("Immediate reward per such vote vs timeout, pooled:",
          fmt(pooled.vote_reward / pooled.vote_legal), "vs", fmt(pooled.timeout_reward / pooled.vote_legal))
    report("Correct legal votes, seed mean", rows.FRAUDSTER / rows.vote_legal)
    report("Last actions ACCUSE, seed mean", rows.ACCUSE / rows.timeouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check abstract results from archived runs.")
    parser.add_argument("--replay", action="store_true", help="Replay Study 06 from trusted local .npy files")
    args = parser.parse_args()
    summary = json.loads((RUNS / MIXED / "new_18_summary.json").read_text())
    print("10 seeds, mean +/- 95% Student-t half-width and [limits].")
    print("Rates in %, differences in percentage points, actions in counts. Raw paired tests.")
    long_runs(summary)
    crossover(summary)
    forensics(args.replay)
