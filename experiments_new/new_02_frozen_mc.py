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

from decoy.environment import DecoyEnv, InvAction, Role, TRADER_IDS
from decoy.monte_carlo import MonteCarlo
from decoy.multi_training import scheduled_epsilon
from decoy.runner import run_investigator_episode
from decoy.training import inv_action_space
from experiments_new._common import (
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    bin_training_history,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_02_frozen_mc"
REF_01_CSV = RESULTS_ROOT / "new_01_frozen_q" / "new_01_frozen_q_per_seed.csv"
CHECKPOINTS_500K = (0, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _eval_mc_shell(agent, rng):
    shell = MonteCarlo(
        actions=list(agent.actions),
        gamma=agent.gamma,
        epsilon=0.0,
        alpha=agent.alpha,
        rng=rng,
    )
    shell.q = agent.q
    return shell


def _mc_update(agent, ep):
    if hasattr(agent, "update_episode"):
        return agent.update_episode(ep)
    try:
        return agent.update(ep)
    except (TypeError, AttributeError):
        return agent.update(ep.transitions)


def _mk_frozen_row(ep_no, env, inv_ep, outcome):
    acts = [t.action[0] for t in inv_ep.transitions]
    role_rews = {env.roles[i]: float(env.trd_rew(i, outcome)) for i in TRADER_IDS}
    return {
        "episode": ep_no,
        "outcome": outcome,
        "inv_rew": float(sum(t.reward for t in inv_ep.transitions)),
        "inn_rew": role_rews[Role.INNOCENT],
        "fraud_rew": role_rews[Role.FRAUDSTER],
        "trick_rew": role_rews[Role.TRICKSTER],
        "observations": acts.count(InvAction.OBSERVE),
        "accusations": acts.count(InvAction.ACCUSE),
        "votes": acts.count(InvAction.VOTE),
        "focuses": acts.count(InvAction.FOCUS),
        "length": len(inv_ep),
        "remaining_budget": env.rem_budget,
    }


def _evaluate_frozen_mc(mc, n_eps, eval_seed, soc_noise_prob, kwargs):
    sp = np.random.SeedSequence(eval_seed).spawn(2)
    env = DecoyEnv(
        rng=np.random.default_rng(sp[0]),
        max_steps=kwargs["max_steps"],
        budget=kwargs["budget"],
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        fraud_mu=kwargs["fraud_mu"],
        fraud_profit_scale=kwargs["fraud_profit_scale"],
        inv_rewards=kwargs["inv_rewards"],
        step_cost=kwargs["step_cost"],
    )
    mc_s = _eval_mc_shell(mc, np.random.default_rng(sp[1]))

    def pol(state, acts):
        return mc_s.act(state, epsilon=0.0, available_actions=acts)

    f_cnt = i_cnt = t_cnt = to_cnt = 0
    eps_with_acc = 0
    rews, obs_l, acc_l, vot_l, foc_l, len_l, rem_l = [], [], [], [], [], [], []
    acc_tgt = {r: 0 for r in Role}
    foc_tgt = {r: 0 for r in Role}

    for _ in range(n_eps):
        ep, outcome = run_investigator_episode(
            env, pol, state_fn=env.inv_q_state, soc_noise_prob=soc_noise_prob
        )
        if outcome == "fraudster_caught":
            f_cnt += 1
        elif outcome == "innocent_caught":
            i_cnt += 1
        elif outcome == "trickster_caught":
            t_cnt += 1
        else:
            to_cnt += 1

        rews.append(sum(tr.reward for tr in ep.transitions))
        kinds = [tr.action[0] for tr in ep.transitions]
        n_acc = kinds.count(InvAction.ACCUSE)
        if n_acc > 0:
            eps_with_acc += 1
        obs_l.append(kinds.count(InvAction.OBSERVE))
        acc_l.append(n_acc)
        vot_l.append(kinds.count(InvAction.VOTE))
        foc_l.append(kinds.count(InvAction.FOCUS))
        len_l.append(len(ep))
        rem_l.append(env.rem_budget)

        for tr in ep.transitions:
            kind, tgt = tr.action
            if kind == InvAction.ACCUSE:
                acc_tgt[env.roles[tgt]] += 1
            elif kind == InvAction.FOCUS:
                foc_tgt[env.roles[tgt]] += 1

    dec = f_cnt + i_cnt + t_cnt
    tot_acc = max(sum(acc_tgt.values()), 1)
    tot_foc = max(sum(foc_tgt.values()), 1)
    return {
        "n_eval_eps": int(n_eps),
        "mean_reward": float(np.mean(rews)),
        "fraudster_catch_rate": f_cnt / n_eps,
        "innocent_catch_rate": i_cnt / n_eps,
        "trickster_catch_rate": t_cnt / n_eps,
        "timeout_rate": to_cnt / n_eps,
        "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
        "mean_observations": float(np.mean(obs_l)),
        "mean_accusations": float(np.mean(acc_l)),
        "mean_votes": float(np.mean(vot_l)),
        "mean_focuses": float(np.mean(foc_l)),
        "mean_episode_length": float(np.mean(len_l)),
        "mean_remaining_budget": float(np.mean(rem_l)),
        "accuse_to_vote_rate": (sum(vot_l) / eps_with_acc) if eps_with_acc > 0 else float("nan"),
        "acc_target_INNOCENT": acc_tgt[Role.INNOCENT] / tot_acc,
        "acc_target_FRAUDSTER": acc_tgt[Role.FRAUDSTER] / tot_acc,
        "acc_target_TRICKSTER": acc_tgt[Role.TRICKSTER] / tot_acc,
        "foc_target_INNOCENT": foc_tgt[Role.INNOCENT] / tot_foc,
        "foc_target_FRAUDSTER": foc_tgt[Role.FRAUDSTER] / tot_foc,
        "foc_target_TRICKSTER": foc_tgt[Role.TRICKSTER] / tot_foc,
        "inv_q_size": int(len(mc.q)),
    }


def _run_one_seed(job):
    seed, train_eps, checkpoints, eval_eps, soc_noise, out_root = job
    seed_dir = Path(out_root) / f"seed_{seed}"
    done_marker = seed_dir / "seed_done.json"

    if done_marker.exists():
        payload = json.loads(done_marker.read_text(encoding="utf-8"))
        return {"skipped": True, "seed": seed, "rows": payload["checkpoint_rows"]}

    t0 = time.perf_counter()
    seed_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(MAIN_KWARGS)

    sp = np.random.SeedSequence(seed + 200_000).spawn(2)
    env = DecoyEnv(
        rng=np.random.default_rng(sp[0]),
        max_steps=kwargs["max_steps"],
        budget=kwargs["budget"],
        focus_cost=kwargs["focus_cost"],
        soc_shaping=kwargs["soc_shaping"],
        fraud_mu=kwargs["fraud_mu"],
        fraud_profit_scale=kwargs["fraud_profit_scale"],
        inv_rewards=kwargs["inv_rewards"],
        step_cost=kwargs["step_cost"],
    )
    mc = MonteCarlo(
        actions=inv_action_space(),
        gamma=kwargs["gamma"],
        epsilon=kwargs["inv_eps"],
        alpha=None,
        rng=np.random.default_rng(sp[1]),
    )

    eps_box = {"val": kwargs["inv_eps"]}

    def pol(state, acts):
        return mc.act(state, epsilon=eps_box["val"], available_actions=acts)

    ckpt_set = set(checkpoints)
    final_cp = max(checkpoints)
    bin_size = 1000 if train_eps >= 1000 else max(1, train_eps // 5)
    ckpt_rows = []
    hist = []

    def _record_ckpt(cp):
        eval_seed = 20_000_000 + seed * 1_000_000 + cp
        ev = _evaluate_frozen_mc(mc, eval_eps, eval_seed, soc_noise, kwargs)
        ckpt_dir = seed_dir / f"checkpoint_{cp:06d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if cp == final_cp:
            np.save(ckpt_dir / "investigator_qtable.npy", {k: v.copy() for k, v in mc.q.items()}, allow_pickle=True)
        row = {
            "experiment": "new_02_frozen_mc",
            "seed": int(seed),
            "checkpoint": int(cp),
            "soc_noise_prob": float(soc_noise),
            **ev,
        }
        (ckpt_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        ckpt_rows.append(row)
        if cp > 0:
            print(
                f"  [FRZ-MC seed={seed:3d} ep={cp:6,d}] F={row['fraudster_catch_rate']*100:5.2f}% "
                f"TO={row['timeout_rate']*100:5.2f}% CondF={row['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={row['mean_reward']:+6.3f} q={row['inv_q_size']:,}",
                flush=True,
            )

    if 0 in ckpt_set:
        _record_ckpt(0)

    for ep_no in range(train_eps):
        cur_eps = scheduled_epsilon(kwargs["inv_eps"], kwargs["epsilon_end"], ep_no, train_eps)
        mc.epsilon = cur_eps
        eps_box["val"] = cur_eps

        inv_ep, outcome = run_investigator_episode(
            env, pol, state_fn=env.inv_q_state, soc_noise_prob=soc_noise
        )
        _mc_update(mc, inv_ep)
        hist.append(_mk_frozen_row(ep_no, env, inv_ep, outcome))

        if (ep_no + 1) in ckpt_set:
            _record_ckpt(ep_no + 1)

    _write_csv(seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=bin_size))
    elapsed = time.perf_counter() - t0
    done_marker.write_text(
        json.dumps(
            {
                "seed": int(seed),
                "train_episodes": int(train_eps),
                "checkpoints": list(checkpoints),
                "soc_noise_prob": float(soc_noise),
                "wall_seconds": round(elapsed, 2),
                "checkpoint_rows": ckpt_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"skipped": False, "seed": seed, "rows": ckpt_rows, "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--train-eps", type=int, default=500_000)
    parser.add_argument("--soc-noise", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        out_root = OUT_DIR / "_smoke_test"
        ckpts = (0, 300, 600)
        jobs = [(s, 600, ckpts, 100, args.soc_noise, str(out_root)) for s in (71, 74)]
        workers = 2
    else:
        out_root = OUT_DIR
        ckpts = CHECKPOINTS_500K if args.train_eps == 500_000 else (0, args.train_eps // 4, args.train_eps // 2, args.train_eps)
        jobs = [(s, args.train_eps, ckpts, 10_000, args.soc_noise, str(out_root)) for s in SEEDS]
        workers = min(args.workers, len(jobs))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 02: Frozen MC ({len(jobs)} seeds, eps={jobs[0][1]:,}, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_one_seed, j) for j in jobs]):
            res = fut.result()
            all_rows.extend(res["rows"])
            last = res["rows"][-1]
            tag_s = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']/60:.1f}m)"
            print(
                f"==> {tag_s} FRZ-MC seed={res['seed']:3d} | final F={last['fraudster_catch_rate']*100:5.2f}% "
                f"TO={last['timeout_rate']*100:5.2f}% CondF={last['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={last['mean_reward']:+6.3f}",
                flush=True,
            )

    all_rows.sort(key=lambda r: (r["checkpoint"], r["seed"]))
    _write_csv(out_root / "new_02_frozen_mc_per_seed.csv", all_rows)

    key_metrics = [
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_observations", "mean_accusations", "mean_votes", "mean_focuses",
        "accuse_to_vote_rate", "acc_target_FRAUDSTER", "foc_target_FRAUDSTER", "inv_q_size",
    ]
    summary_by_ckpt = {
        str(cp): {m: summarize_seeds([r[m] for r in all_rows if r["checkpoint"] == cp]) for m in key_metrics}
        for cp in ckpts
    }

    paired_vs_q = {}
    if not args.smoke and REF_01_CSV.exists():
        with REF_01_CSV.open("r", encoding="utf-8") as f:
            q_rows = list(csv.DictReader(f))
        for cp in ckpts:
            q_map = {int(r["seed"]): r for r in q_rows if int(r["checkpoint"]) == cp}
            m_map = {r["seed"]: r for r in all_rows if r["checkpoint"] == cp}
            shared = sorted(set(q_map) & set(m_map))
            if not shared:
                continue
            paired_vs_q[str(cp)] = {
                m: summarize_seeds([float(m_map[s][m]) - float(q_map[s][m]) for s in shared])
                for m in ("fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate", "mean_reward")
            }

    (out_root / "new_02_summary.json").write_text(
        json.dumps({"by_checkpoint": summary_by_ckpt, "paired_mc_minus_q": paired_vs_q}, indent=2),
        encoding="utf-8",
    )
    print(f"\nNEW EXP 02 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
