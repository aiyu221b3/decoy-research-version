import argparse
from copy import copy
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time

START = time.monotonic()
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, Role, StatType, TraderAction
from decoy.episode import Episode
from decoy.monte_carlo import MonteCarlo
from decoy.multi_runner import run_multi
from decoy.multi_training import (_replace_last_reward, compute_trickster_reward,
                                  get_eps, scheduled_epsilon)
from decoy.q_learning import QLearning
from decoy.training import inv_action_space, mk_dual_q, trd_space
from decoy.win_register import WinRegister, INVESTIGATOR
from experiments_new._common import (MAIN_KWARGS, RESULTS_ROOT, SEEDS, SOCIAL_ACTIONS,
                                     evaluate_joint_rich, load_joint_checkpoint)

TRAIN, EVAL = 100_000, 5_000
OUT = RESULTS_ROOT / "c_budget_100k"
# investigator first
SOURCES = {
    "QQ": ("new_18_final_polish_mc_500k", "q_inv__q_trd_100k", 180_000_000, 1_000_000),
    "QM": ("new_17_mc_vs_q_crossover", "q_inv__mc_trd", 180_000_000, 10_000),
    "MQ": ("new_17_mc_vs_q_crossover", "mc_inv__q_trd", 170_000_000, 10_000),
    "MM": ("new_16_joint_mc_const_alpha", "", 160_000_000, 10_000),
}
ENV = {k: MAIN_KWARGS[k] for k in ("max_steps", "budget", "focus_cost", "soc_shaping",
                                   "fraud_mu", "fraud_profit_scale", "step_cost", "inv_rewards")}


class ExactBudget(DecoyEnv):
    def inv_q_state(self, inv_obs):
        z = super().inv_q_state(inv_obs)
        return z[:12] + (inv_obs["budget"],) + z[13:]


class WinHistory(list):
    wins = 0

    def append(self, winner):
        super().append(winner)
        self.wins += winner == INVESTIGATOR

    def count(self, winner):
        return self.wins if winner == INVESTIGATOR else super().count(winner)


class SmallMenu:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.menus = {None: tuple(range(len(self.actions)))}

    def act(self, state, available_actions=None, epsilon=None):
        menu = None if available_actions is None else tuple(available_actions)
        ids = self.menus.get(menu)
        if ids is None:
            ids = tuple(self.actions.index(a) for a in menu)
            self.menus[menu] = ids
        eps = self.epsilon if epsilon is None else epsilon
        if self.rng.random() >= eps and state in self.q:
            values = self.q[state]
            top = max(values[i] for i in ids)
            ids = [i for i in ids if values[i] == top]
        return self.actions[ids[self.rng.integers(len(ids))]]


class FastQ(SmallMenu, QLearning):
    pass


class FastMC(SmallMenu, MonteCarlo):
    pass


def update(agent, transitions):
    if isinstance(agent, MonteCarlo):
        agent.update(Episode(transitions=transitions))
    else:
        for t in transitions:
            agent.update(t.observation, t.action, t.reward, t.next_observation, t.done, t.next_actions)


def train(pair, seed, exact, *, steps=TRAIN, fast=True):
    streams = np.random.SeedSequence(seed).spawn(8)
    env = (ExactBudget if exact else DecoyEnv)(rng=np.random.default_rng(streams[0]), **ENV)
    kinds = {"M": FastMC, "Q": FastQ} if fast else {"M": MonteCarlo, "Q": QLearning}

    def learner(rule, actions, stream):
        return kinds[rule](actions, alpha=0.1, gamma=MAIN_KWARGS["gamma"],
                           rng=np.random.default_rng(stream), epsilon=MAIN_KWARGS["trd_eps"])

    inv = learner(pair[0], inv_action_space(), streams[1])
    mrk = {r: learner(pair[1], trd_space(), s) for r, s in zip(Role, streams[2:5])}
    soc = {r: learner(pair[1], SOCIAL_ACTIONS, s) for r, s in zip(Role, streams[5:8])}
    reg = WinRegister()
    if fast:
        reg.all_history = WinHistory()

    for ep in range(steps):
        inv.epsilon = scheduled_epsilon(MAIN_KWARGS["inv_eps"], MAIN_KWARGS["epsilon_end"], ep, TRAIN)
        eps = scheduled_epsilon(MAIN_KWARGS["epsilon_start"], MAIN_KWARGS["epsilon_end"], ep, TRAIN)
        side = reg.should_commit(ep, TRAIN)
        agents = mk_dual_q(mrk, soc, eps=eps, trick_advisor=reg, episode_no=ep,
                           total_episodes=TRAIN, oracle_targets=MAIN_KWARGS["oracle_targets"])
        trace, traders, outcome = run_multi(env, inv.act, agents, env.inv_q_state, env.trd_q_state)
        reg.record(outcome)
        by_role = get_eps(env, traders)
        trick = by_role[Role.TRICKSTER].transitions
        had_reply = any(is_reply(t.action) for t in trick)
        reward = compute_trickster_reward(env, outcome, side, had_reply, reg, include_confusion=True)
        _replace_last_reward(trick, is_market, reward)
        _replace_last_reward(trick, is_reply, reward)
        update(inv, trace.transitions)
        # keep channel order
        for role, episode in by_role.items():
            update(mrk[role], [t for t in episode.transitions if is_market(t.action)])
            replies = [t for t in episode.transitions if is_reply(t.action)]
            if replies:
                update(soc[role], replies)
    return inv, mrk, soc, reg


def is_reply(a):
    return isinstance(a, tuple) and isinstance(a[0], StatType)


def is_market(a):
    return isinstance(a, TraderAction)


def tables(model):
    inv, mrk, soc, _ = model
    yield "inv", inv.q
    for r in Role:
        yield "market_" + r.name, mrk[r].q
        yield "social_" + r.name, soc[r].q


def compare(left, right):
    for (name, a), (_, b) in zip(tables(left), tables(right)):
        if a.keys() != b.keys() or any(not np.array_equal(v, b[k]) for k, v in a.items()):
            raise ValueError(f"Parity failed for {name}")
    a, b = left[-1], right[-1]
    if (a.episodes_seen != b.episodes_seen or a.all_history != b.all_history or
            a.recent_history != b.recent_history or a.entropy_history != b.entropy_history):
        raise ValueError("Register parity failed")


def archive(pair, seed):
    folder, condition, _, _ = SOURCES[pair]
    base = RESULTS_ROOT / folder
    model = load_joint_checkpoint(base / condition / f"seed_{seed}" / "checkpoint_100000")
    with next(base.glob("*per_seed.csv")).open() as f:
        row, = [r for r in csv.DictReader(f) if int(r["seed"]) == seed
                and int(r["checkpoint"]) == TRAIN and r.get("condition", "") == condition]
    if int(row["n_eval_eps"]) != EVAL or float(row["alpha"]) != 0.1:
        raise ValueError("Unexpected archived protocol")
    return model, row


def evaluate(model, pair, seed, exact):
    inv, mrk, soc, reg = model
    _, _, base, stride = SOURCES[pair]
    ev_seed = base + seed * stride + TRAIN
    counts = [0, 0]

    class Lookups(dict):
        def __contains__(self, z):
            present = super().__contains__(z)
            counts[0] += 1
            counts[1] += not present
            return present

    sizes = [len(q) for _, q in tables(model)]
    env_type = ExactBudget if exact else DecoyEnv
    actor = copy(inv)
    actor.q = Lookups(inv.q)
    res = evaluate_joint_rich(actor, mrk, soc, EVAL, ev_seed, win_register=reg,
                              env_factory=lambda rng: env_type(rng=rng, **ENV),
                              oracle_targets=MAIN_KWARGS["oracle_targets"])
    if sizes != [len(q) for _, q in tables(model)] or reg.episodes_seen != TRAIN:
        raise ValueError("Evaluation mutated a table or register")
    if counts[0] != round(res["mean_episode_length"] * EVAL):
        raise ValueError("Lookup count mismatch")
    budgets = sorted({k[12] for k in inv.q})
    if budgets != list(range(1, 11 if exact else 4)):
        raise ValueError(f"Bad Investigator keys {budgets}")
    if any(k[2] > 3 for r in Role for k in mrk[r].q):
        raise ValueError("Trader key changed")
    return dict(pair=pair, seed=seed, budget="exact" if exact else "clipped",
                train_episodes=TRAIN, eval_seed=ev_seed, max_key_budget=max(budgets),
                lookups=counts[0], missing=counts[1], miss_rate=counts[1]/counts[0],
                **{k: v for k, v in res.items() if not isinstance(v, dict)})


def save_model(path, model):
    reg = model[-1]
    payload = dict(episodes_seen=reg.episodes_seen, entropy=np.array(reg.entropy_history),
                   wins=np.array([w == INVESTIGATOR for w in reg.all_history], dtype=bool))
    for name, q in tables(model):
        payload[name + "_keys"] = np.asarray(list(q), dtype=np.int16)
        payload[name + "_values"] = np.asarray(list(q.values()), dtype=np.float64)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def job(spec):
    pair, seed, folder, digest = spec
    stem = folder / f"c_{pair}_{seed}"
    done = stem.with_suffix(".json")
    policy = stem.with_suffix(".npz")
    if done.exists():
        saved = json.loads(done.read_text())
        if saved["protocol"] != digest or not policy.exists():
            raise ValueError(f"Incompatible output in {folder}, choose a new --out")
        return saved
    start = time.monotonic()
    model, ref = archive(pair, seed)
    clipped = evaluate(model, pair, seed, False)
    for key in clipped.keys() & ref.keys():
        if key != "seed" and abs(float(clipped[key]) - float(ref[key])) > 1e-12:
            raise ValueError(f"Clipped replay mismatch {pair} {seed} {key}")
    if seed == SEEDS[0]:
        compare(train(pair, seed, False), model)
    del model
    model = train(pair, seed, True)
    exact = evaluate(model, pair, seed, True)
    save_model(policy, model)
    result = dict(protocol=digest, rows=[clipped, exact], retrained_control=seed == SEEDS[0],
                  seconds=round(time.monotonic() - start, 3))
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(done)
    return result


def test(pair):
    start = time.monotonic()
    for exact in (False, True):
        compare(train(pair, 71, exact, steps=2400), train(pair, 71, exact, steps=2400, fast=False))
    print(f"{pair} fast/reference exact match in {time.monotonic()-start:.1f}s", flush=True)


def timeout(*_):
    raise TimeoutError("Runtime limit reached. Rerun to reuse the completed pairs.")


def main():
    p = argparse.ArgumentParser(description="Run the exact-budget crossover.")
    p.add_argument("--workers", type=int, default=min(15, os.cpu_count() or 1))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--check", action="store_true", help="short reference parity test only, no files")
    p.add_argument("--seconds", type=int, choices=range(1, 901), metavar="1..900", default=895)
    args = p.parse_args()
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.001, args.seconds - (time.monotonic() - START)))
    if args.check:
        with mp.get_context("fork").Pool(min(args.workers, 4)) as pool:
            pool.map(test, SOURCES)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), ROOT/"experiments_new/_common.py", *sorted((ROOT/"decoy").glob("*.py"))]
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()
    jobs = [(pair, seed, args.out, digest) for seed in SEEDS for pair in SOURCES]
    print(f"{len(jobs)} runs + 4 full clipped validation runs, {args.workers} workers", flush=True)
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.extend(result["rows"])
            r = rows[-1]
            print(f"{time.monotonic()-START:6.1f}s  {i:2}/{len(jobs)} {r['pair']} {r['seed']} "
                  f"F={r['fraudster_catch_rate']:.4f} TO={r['timeout_rate']:.4f}", flush=True)
    rows.sort(key=lambda r: (r["budget"], r["pair"], r["seed"]))
    csv_path = args.out / "c_per_seed.csv"
    with csv_path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    csv_path.with_suffix(".tmp").replace(csv_path)
    print(f"Complete in {time.monotonic()-START:.1f}s. {csv_path}", flush=True)


if __name__ == "__main__":
    main()
