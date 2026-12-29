import argparse
import csv
import gzip
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from decoy.environment import DecoyEnv, InvAction, Role, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.training import mk_dual_q, mk_inv
from experiments_new._common import SEEDS, RESULTS_ROOT, load_joint_checkpoint

DEST = ROOT / "results/deep_studies/study_09"
N = 2_000
Q, MC = "Q", "MC"
PATHS = {
    "study06": ("new_03_main_joint",),
    "repeat": ("new_03_main_joint",),
    "100k_Q": ("new_18_final_polish_mc_500k/q_inv__q_trd_100k",
               "new_17_mc_vs_q_crossover/mc_inv__q_trd"),
    "100k_MC": ("new_17_mc_vs_q_crossover/q_inv__mc_trd",
                "new_16_joint_mc_const_alpha"),
    "500k_Q": ("new_07_fixed_alpha_joint",
               "new_18_final_polish_mc_500k/mc_inv__q_trd_500k"),
}
ROLE = {Role.INNOCENT: "I", Role.FRAUDSTER: "F", Role.TRICKSTER: "T"}
OUTCOME = {None: "X", "fraudster_caught": "F", "innocent_caught": "I", "trickster_caught": "T"}
PAYOFF = {"F": 10, "I": -10, "T": -3, "X": -1}
FIELDS = ("panel", "seed", "investigator", "traders_trained_with", "episode",
          "roles", "outcome", "reward", "accusations", "final_legal_target",
          "proposal_at_two", "bin0", "bin1", "bin2")


class FixedAdvice(NamedTuple):
    horizon: int
    side: str | None

    def should_commit(self, episode_no, total_episodes):
        assert episode_no == 0 and total_episodes == self.horizon
        return self.side


def record(env, episode, outcome):
    ts = episode.transitions
    assert ts and len(ts) <= 12 and ts[-1].done
    assert sum(t.reward for t in ts) == PAYOFF[OUTCOME[outcome]]
    last = ts[-1].observation[11]
    roles = "".join(ROLE[env.roles[i]] for i in TRADER_IDS)
    assert outcome is None or (last >= 0 and roles[last] == OUTCOME[outcome])
    if outcome is None:
        assert ts[-1].observation[12] == 1 and env.rem_budget == 0
    target = -1
    bins = ("", "", "")
    count = 0
    for at, t in enumerate(ts):
        if t.action[0] != InvAction.ACCUSE:
            continue
        count += 1
        if t.observation[12] != 2:
            continue
        assert target == -1 and at > 0 and len(t.observation) == 15
        assert all((InvAction.ACCUSE, i) in ts[at - 1].next_actions for i in TRADER_IDS)
        target = t.action[1]
        bins = t.observation[0:9:3]
        assert t.next_observation[11:13] == (target, 1)
        assert (InvAction.VOTE, target) in t.next_actions
        assert outcome is None or (last == target and env.outcome(target) == outcome)
    return (roles, OUTCOME[outcome], env.inv_reward(outcome), count, last, target, *bins)


def collect(job):
    panel, seed = job
    horizon = 100_000 if panel.startswith("100k") else 500_000
    repeat = int(panel == "repeat")
    root = RESULTS_ROOT
    agents = {}
    for key, name in zip((Q, MC), PATHS[panel]):
        folder = root / name / f"seed_{seed}/checkpoint_{horizon}"
        agents[key] = load_joint_checkpoint(folder, seed=seed + 6100 + 2_000_000 * repeat)
    env = DecoyEnv(rng=np.random.default_rng(616_000_000 + seed * 1000 + 200_000_000 * repeat))
    assert (env.max_steps, env.budget, env.focus_cost, env.focus_charges_max) == (20, 10, 0, 2)
    assert env.inv_rewards is None and env.step_cost == 0
    rows = []
    for bank, (_, mrk, soc, reg) in agents.items():
        assert reg.episodes_seen == horizon
        advice = FixedAdvice(horizon, reg.should_commit(0, horizon))
        traders = mk_dual_q(mrk, soc, eps=0.0, trick_advisor=advice, episode_no=0,
                            total_episodes=horizon, oracle_targets=False)
        for who, (inv, *_) in agents.items():
            pol = mk_inv(inv)
            players = [inv, *(mrk[r] for r in Role), *(soc[r] for r in Role)]
            sizes = [len(a.q) for a in players]
            for ep in range(N):
                if len(agents) == 2:
                    code = {"100k_Q": 1, "100k_MC": 2, "500k_Q": 3}[panel]
                    streams = np.random.SeedSequence([909_020_026, code, seed, ep]).spawn(8)
                    env.rng = np.random.default_rng(streams[0])
                    for agent, stream in zip(players, streams[1:]):
                        agent.rng = np.random.default_rng(stream)
                episode, _, outcome = run_multi(env, pol, traders, env.inv_q_state, env.trd_q_state)
                rows.append((panel, seed, who, bank, ep, *record(env, episode, outcome)))
            assert sizes == [len(a.q) for a in players]
            assert reg.episodes_seen == horizon and reg.should_commit(0, horizon) == advice.side
    return rows


def main():
    parser = argparse.ArgumentParser(description="Collect trajectories from trusted local checkpoints.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=DEST / "episodes.csv.gz")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists. Choose a new --out path for an independent rerun.")
    jobs = [(panel, seed) for panel in PATHS for seed in SEEDS]
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="ascii", newline="") as out, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        for (panel, seed), rows in zip(jobs, pool.map(collect, jobs)):
            assert len(rows) == N * len(PATHS[panel]) ** 2
            writer.writerows(rows)
            print(panel, seed, len(rows), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(compressed.getvalue())
    print("Saved", args.out)


if __name__ == "__main__":
    main()
