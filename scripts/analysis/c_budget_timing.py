import argparse
import csv
import itertools
import math
import multiprocessing as mp
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.c_budget_stats import runner, load_exact, read_rows, estimate, SEEDS
from scripts.analysis.study_09_frozen_replay import FixedAdvice
from decoy.environment import InvAction, Role
from experiments_new._common import _eval_shell
import numpy as np

PAIRS = ("QQ", "QM")
SWAPS = (*map("".join, itertools.product("CE", repeat=3)),
         "SCC", "CCC_mask", "EEE_mask", "ECC_mask")
MATCHED_N = 2000


def run(models, pair, seed, mode, sources, n):
    code, _, suffix = sources.partition("_")
    early, late, bank = code
    _, _, offset, stride = runner.SOURCES[pair]
    streams = np.random.SeedSequence(offset + stride*seed + runner.TRAIN).spawn(8)
    env = runner.ExactBudget(rng=np.random.default_rng(streams[0]), **runner.ENV)
    rng = np.random.default_rng(streams[1])
    investigators = {key: _eval_shell(m[0], rng) for key, m in models.items()}
    _, markets, replies, reg = models[bank]
    mrk = {r: _eval_shell(markets[r], np.random.default_rng(s)) for r,s in zip(Role, streams[2:5])}
    soc = {r: _eval_shell(replies[r], np.random.default_rng(s)) for r,s in zip(Role, streams[5:8])}
    advice = FixedAdvice(runner.TRAIN, reg.should_commit(0, runner.TRAIN))
    traders = runner.mk_dual_q(mrk, soc, eps=0.0, trick_advisor=advice,
                               episode_no=0, total_episodes=runner.TRAIN, oracle_targets=False)
    total = Counter()
    trail = []

    def policy(z, actions):
        b = z[12]
        key = early if b >= 3 else late
        clipped = z[:12] + (min(b, 3),) + z[13:]
        if key == "S":
            key = "E" if z in investigators["E"].q and clipped in investigators["C"].q else "C"
        obs = z if key == "E" else clipped
        agent = investigators[key]
        if suffix == "mask" and obs not in agent.q:
            actions = [a for a in actions if a[0] != InvAction.VOTE]
        if b == 9 and z[11] >= 0 and not any(x[0] == 9 for x in trail):
            total["legal9"] += 1
            if z in investigators["E"].q and clipped in investigators["C"].q:
                total["shared9"] += 1
                ids = agent._action_ids(actions)
                for label, obs_key in (("C", clipped), ("E", z)):
                    values = investigators[label].q[obs_key][ids]
                    best = np.flatnonzero(values == values.max())
                    for i in best:
                        if actions[i][0] == InvAction.VOTE:
                            total["vote9_"+label] += 1/len(best)
                        if actions[i][0] == InvAction.ACCUSE:
                            total["acc9_"+label] += 1/len(best)
        action = agent.act(obs, available_actions=actions, epsilon=0.0)
        trail.append((b, action[0], obs not in agent.q, z[11] >= 0))
        return action

    for ep in range(n):
        if mode == "swap":
            # align episode starts
            sp = np.random.SeedSequence([482905, PAIRS.index(pair), seed, ep]).spawn(8)
            env.rng = np.random.default_rng(sp[0])
            investigators["E"].rng = investigators["C"].rng = np.random.default_rng(sp[1])
            for agent, s in zip([*mrk.values(), *soc.values()], sp[2:]):
                agent.rng = np.random.default_rng(s)
        trail.clear()
        episode, _, outcome = runner.run_multi(env, policy, traders, env.inv_q_state, env.trd_q_state)
        assert len(episode) == len(trail)
        b, last, miss, legal = trail[-1]
        assert (last == InvAction.VOTE) == (outcome is not None)
        total["steps"] += len(trail)
        total["miss"] += sum(x[2] for x in trail)
        if outcome is None:
            assert b == 1 and env.rem_budget == 0
            total["timeout"] += 1
        else:
            assert legal
            total["vote_"+str(b)] += 1
            total["vote_early" if b >= 3 else "vote_late"] += 1
            total["vote_missing" if miss else "vote_seen"] += 1
            total["vote_missing9"] += miss and b == 9
            total["catch"] += outcome == "fraudster_caught"
            total["vote_clean"] += not any(x[2] for x in trail)
        for j, (budget, act, _, can_vote) in enumerate(trail):
            if act == InvAction.ACCUSE:
                total["acc"] += 1
                total["again"] += j > 0 and trail[j-1][1] == InvAction.ACCUSE
                total["eligible"] += j+1 < len(trail)
                total["acc_early"] += budget >= 3
            if budget >= 3 and can_vote:
                total["can_early"] += 1
    assert total["timeout"] + total["vote_early"] + total["vote_late"] == n
    row = dict(mode=mode, pair=pair, seed=seed, sources=sources, episodes=n)
    for k in ("timeout", "catch", "vote_early", "vote_late", "vote_missing", "vote_missing9", "vote_seen",
              "vote_clean", *("vote_"+str(i) for i in range(1, 11))):
        row[k] = 100*total[k]/n
    for k in ("acc", "again", "acc_early", "eligible", "can_early"):
        row[k] = total[k]/n
    row["again_pct"] = 100*total["again"]/total["eligible"]
    row["early_vote_if_legal_pct"] = 100*total["vote_early"]/total["can_early"]
    row["miss_pct"] = 100*total["miss"]/total["steps"]
    row["steps"], row["miss"] = total["steps"], total["miss"]
    row["timeout_if_reach_two_pct"] = 100*total["timeout"]/(n-total["vote_early"])
    row["legal9"] = total["legal9"]
    row["shared9"] = total["shared9"]
    row["shared9_pct"] = 100*total["shared9"]/total["legal9"]
    for k in ("acc9_C", "acc9_E", "vote9_C", "vote9_E"):
        row[k] = 100*total[k]/total["shared9"]
    if suffix == "mask":
        assert total["vote_missing"] == 0
    return row


def job(spec):
    pair, seed, reference = spec
    models = {"C": runner.archive(pair, seed)[0],
              "E": load_exact(runner.OUT / f"c_{pair}_{seed}.npz")}
    sizes = [len(q) for m in models.values() for _, q in runner.tables(m)]
    rows = []
    for key, ref in zip("CE", reference):
        row = run(models, pair, seed, "original", key*3, runner.EVAL)
        for name, col, scale in (("timeout", "timeout_rate", 100), ("catch", "fraudster_catch_rate", 100),
                                 ("acc", "mean_accusations", 1), ("steps", "lookups", 1),
                                 ("miss", "missing", 1)):
            if not math.isclose(row[name], scale*float(ref[col]), abs_tol=1e-10, rel_tol=0):
                raise ValueError((pair, seed, key, name))
        rows.append(row)
    for sources in SWAPS:
        rows.append(run(models, pair, seed, "swap", sources, MATCHED_N))
    assert sizes == [len(q) for m in models.values() for _, q in runner.tables(m)]
    for a, b in itertools.product("CE", repeat=2):
        early = [r["vote_early"] for r in rows if r["mode"] == "swap" and len(r["sources"]) == 3
                 and r["sources"][0] == a and r["sources"][2] == b]
        assert len(early) == 2 and early[0] == early[1]
    return rows


def summarise(rows):
    data = {(r["mode"],r["sources"],r["seed"],r["pair"]): r for r in rows}
    assert len(data) == len(rows) == len(SEEDS)*len(PAIRS)*(2+len(SWAPS))
    for mode in ("original", "swap"):
        keys = ("CCC", "EEE") if mode == "original" else SWAPS
        for m in ("timeout", "catch", "vote_early", "vote_late", "vote_missing", "vote_seen",
                  "vote_clean", "acc", "acc_early", "again", "again_pct", "early_vote_if_legal_pct",
                  "miss_pct", "timeout_if_reach_two_pct", "vote_missing9", "shared9_pct",
                  "acc9_C", "acc9_E", "vote9_C", "vote9_E", *("vote_"+str(i) for i in range(1, 10))):
            v = {k: np.array([np.mean([data[mode,k,s,p][m] for p in PAIRS]) for s in SEEDS]) for k in keys}
            for label, x in v.items():
                yield dict(mode=mode, contrast=label, metric=m, **estimate(x, False))
            diffs = {"EEE-CCC": v["EEE"]-v["CCC"]}
            if mode == "swap":
                for k in ("ECC", "CEC", "CCE", "EEC", "SCC"):
                    diffs[k+"-CCC"] = v[k]-v["CCC"]
                for k in ("EEE", "ECC"):
                    diffs[k+"_mask-CCC_mask"] = v[k+"_mask"]-v["CCC_mask"]
                diffs["EEE-CCE"] = v["EEE"]-v["CCE"]
                diffs["same_traders"] = (diffs["EEC-CCC"]+diffs["EEE-CCE"])/2
            for label, d in diffs.items():
                yield dict(mode=mode, contrast=label, metric=m, **estimate(d, True))


def main():
    parser = argparse.ArgumentParser(description="Check when budget information affects decisions.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, help="optional new output directory")
    args = parser.parse_args()
    refs = read_rows(runner.OUT/"c_per_seed.csv")
    jobs = [(p,s,[refs[b,p,s] for b in ("clipped","exact")]) for p in PAIRS for s in SEEDS]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = []
        for i, block in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.extend(block)
            print(f"{i}/{len(jobs)} completed", flush=True)
    rows.sort(key=lambda r: (r["mode"],r["sources"],r["seed"],r["pair"]))
    results = list(summarise(rows))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, values in (("c_timing_per_seed",rows),("c_timing_stats",results)):
            with (args.out/(name+".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in values for k in r)))
                writer.writeheader()
                writer.writerows(values)
    for r in results:
        if r["mode"] == "original" or r["metric"] == "timeout":
            print(f"{r['mode']} {r['contrast']:12} {r['metric']:27} {r['mean']:8.3f} ± {r['ci95_half']:.3f}")


if __name__ == "__main__":
    main()
