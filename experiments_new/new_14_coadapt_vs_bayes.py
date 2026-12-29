#!/usr/bin/env python3
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, InvAction, Role, StatType, TraderAction, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.multi_training import (
    _replace_last_reward, compute_trickster_reward, get_eps, mk_row, scheduled_epsilon,
)
from decoy.q_learning import QLearning
from decoy.training import mk_dual_q, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import (
    CHECKPOINTS_100K, MAIN_KWARGS, MATCHED_LATENT_STD, RESULTS_ROOT, SEEDS, SOCIAL_ACTIONS,
    _eval_shell, bin_training_history, js_divergence_bits, mutual_info_bits,
    snapshot_register, summarize_seeds,
)

CONDITIONS = ("vs_bayes_continuous", "vs_bayes_3bin_seq")


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _logsumexp(vals) -> float:
    m = max(vals)
    return float(m + math.log(sum(math.exp(v - m) for v in vals)))


def _log_norm_pdf(x: float, mu: float, var: float) -> float:
    return -0.5 * (math.log(2.0 * math.pi * var) + ((x - mu) ** 2) / var)


def _bin_log_prob_normal(b: int, mu: float, var: float) -> float:
    sd = math.sqrt(var)
    if b == -1:
        p = float(ndtr((-0.4 - mu) / sd))
    elif b == 0:
        p = float(ndtr((0.4 - mu) / sd) - ndtr((-0.4 - mu) / sd))
    elif b == 1:
        p = float(1.0 - ndtr((0.4 - mu) / sd))
    else:
        raise ValueError(b)
    return math.log(max(p, 1e-15))


def make_online_bayes(condition: str, env: DecoyEnv):
    quantized = (condition == "vs_bayes_3bin_seq")
    mu_f = float(env.fraud_mu)
    std_x = float(MATCHED_LATENT_STD)
    scales = (0.5, 1.0, 1.5)
    timeout_rew = float(env.inv_reward(None))
    buf = {"log_post": np.zeros(3, dtype=float), "last_step": 0}

    def reset_fn():
        buf["log_post"] = np.zeros(3, dtype=float)
        buf["last_step"] = 0

    def _update():
        if env.step_count == buf["last_step"]:
            return
        buf["last_step"] = env.step_count
        ll_f = np.zeros(3, dtype=float)
        ll_0 = np.zeros(3, dtype=float)
        for i in TRADER_IDS:
            y = float(env.obs_hist[i][-1])
            obs_sig = env.obs_sig * (env.focus_noise_scale if env.last_focus_target == i else 1.0)
            obs_var = obs_sig ** 2
            if not quantized:
                ll_f[i] = _logsumexp([_log_norm_pdf(y, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0) for sc in scales])
                ll_0[i] = _logsumexp([_log_norm_pdf(y, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0) for sc in scales])
            else:
                b = env.disc_mrk(y)
                ll_f[i] = _logsumexp([_bin_log_prob_normal(b, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0) for sc in scales])
                ll_0[i] = _logsumexp([_bin_log_prob_normal(b, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0) for sc in scales])
        buf["log_post"] += (ll_f - ll_0)
        buf["log_post"] -= _logsumexp(buf["log_post"].tolist())

    def policy(state, acts):
        _update()
        probs = np.exp(buf["log_post"])
        top = int(np.argmax(probs))
        p_top = float(probs[top])
        vote_ev_pos = (10.0 * p_top - 6.5 * (1.0 - p_top)) > timeout_rew

        if p_top >= 0.94:
            if env.accus == top and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            if env.rem_budget >= 2 and (InvAction.ACCUSE, top) in acts:
                return (InvAction.ACCUSE, top)

        if env.focus_charges > 0 and env.rem_budget >= 2 and (InvAction.FOCUS, top) in acts:
            return (InvAction.FOCUS, top)

        if env.rem_budget == 1:
            if env.accus == top and vote_ev_pos and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            return (InvAction.OBSERVE, top)

        if env.rem_budget == 2:
            if env.accus == top and p_top >= 0.85 and (InvAction.VOTE, top) in acts:
                return (InvAction.VOTE, top)
            if vote_ev_pos and (InvAction.ACCUSE, top) in acts:
                return (InvAction.ACCUSE, top)
            return (InvAction.OBSERVE, top)

        return (InvAction.OBSERVE, top)

    return policy, reset_fn


def _eval_vs_bayes(condition, seed, ckpt, mrk, soc, reg, n_eval):
    ev_seed = 140_000_000 + CONDITIONS.index(condition) * 10_000_000 + seed * 10_000 + ckpt
    sp = np.random.SeedSequence(ev_seed).spawn(7)
    env = DecoyEnv(
        rng=np.random.default_rng(sp[0]),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    mrk_s = {r: _eval_shell(mrk[r], np.random.default_rng(s)) for r, s in zip(Role, sp[1:4])}
    soc_s = {r: _eval_shell(soc[r], np.random.default_rng(s)) for r, s in zip(Role, sp[4:7])}
    inv_pol, reset_bayes = make_online_bayes(condition, env)

    total_eps = max(reg.episodes_seen, n_eval) if reg is not None else n_eval
    pred_side = reg.should_commit(0, total_eps) if reg is not None else None

    out_counts = Counter()
    inv_rews, inn_rews, frd_rews, trk_rews = [], [], [], []
    obs_c, acc_c, vot_c, foc_c, lengths = [], [], [], [], []
    mrk_counts = {r: Counter() for r in Role}
    role_mrk_bin = np.zeros((3, 3), dtype=np.int64)
    role_mrk_act = np.zeros((3, 3), dtype=np.int64)
    role_soc_rel = np.zeros((3, 5), dtype=np.int64)

    for ep_no in range(n_eval):
        reset_bayes()
        trd_mk = mk_dual_q(mrk_s, soc_s, eps=0.0, trick_advisor=reg, episode_no=0,
                           total_episodes=total_eps, oracle_targets=MAIN_KWARGS["oracle_targets"])
        inv_ep, trd_eps, outcome = run_multi(env, inv_pol, trd_mk, state_fn=None, trd_state_fn=env.trd_q_state)
        row = mk_row(ep_no, env, inv_ep, trd_eps, outcome)
        role_eps = get_eps(env, trd_eps)
        trick_ep = role_eps[Role.TRICKSTER]
        had_soc = any(isinstance(t.action, tuple) and isinstance(t.action[0], StatType) for t in trick_ep.transitions)
        t_rew = compute_trickster_reward(env, outcome, pred_side, had_soc, reg, include_confusion=False)

        out_counts[outcome] += 1
        inv_rews.append(row["inv_rew"])
        inn_rews.append(row["inn_rew"])
        frd_rews.append(row["fraud_rew"])
        trk_rews.append(t_rew)
        obs_c.append(row["observations"])
        acc_c.append(row["accusations"])
        vot_c.append(row["votes"])
        foc_c.append(row["focuses"])
        lengths.append(row["length"])

        for i in TRADER_IDS:
            r = env.roles[i]
            r_idx = r.value
            for y_val in env.obs_hist[i]:
                role_mrk_bin[r_idx, env.disc_mrk(y_val) + 1] += 1
            for t in trd_eps[i].transitions:
                if isinstance(t.action, TraderAction):
                    mrk_counts[r][t.action.name] += 1
                    role_mrk_act[r_idx, t.action.value] += 1
                elif isinstance(t.action, tuple) and isinstance(t.action[0], StatType):
                    kind, tgt = t.action
                    rel_idx = 0 if kind == StatType.NEUTRAL else (1 if (kind == StatType.DEFEND and tgt == i) else (2 if kind == StatType.DEFEND else (3 if kind == StatType.ACCUSE else 4)))
                    role_soc_rel[r_idx, rel_idx] += 1

    f_cnt, i_cnt, t_cnt, to_cnt = out_counts["fraudster_caught"], out_counts["innocent_caught"], out_counts["trickster_caught"], out_counts[None]
    dec = f_cnt + i_cnt + t_cnt
    res = {
        "experiment": "new_14_coadapt_vs_bayes",
        "condition": condition,
        "seed": int(seed),
        "checkpoint": int(ckpt),
        "n_eval_eps": int(n_eval),
        "mean_reward": float(np.mean(inv_rews)),
        "inn_rew": float(np.mean(inn_rews)),
        "fraud_rew": float(np.mean(frd_rews)),
        "trick_rew": float(np.mean(trk_rews)),
        "fraudster_catch_rate": f_cnt / n_eval,
        "innocent_catch_rate": i_cnt / n_eval,
        "trickster_catch_rate": t_cnt / n_eval,
        "timeout_rate": to_cnt / n_eval,
        "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
        "mean_observations": float(np.mean(obs_c)),
        "mean_accusations": float(np.mean(acc_c)),
        "mean_votes": float(np.mean(vot_c)),
        "mean_focuses": float(np.mean(foc_c)),
        "mean_episode_length": float(np.mean(lengths)),
        "mi_role_market_bin_bits": mutual_info_bits(role_mrk_bin),
        "mi_role_market_act_bits": mutual_info_bits(role_mrk_act),
        "mi_role_soc_rel_bits": mutual_info_bits(role_soc_rel),
        "js_frd_vs_inn_mrk_bits": js_divergence_bits(role_mrk_act[1], role_mrk_act[0]),
    }
    for r in Role:
        tot_m = sum(mrk_counts[r].values()) or 1
        for act in TraderAction:
            res[f"mrk_{r.name}_{act.name}"] = mrk_counts[r][act.name] / tot_m
    return res


def _run_one_job(job):
    condition, seed, n_eps, ckpts, n_eval, out_root, smoke = job
    out_seed_dir = Path(out_root) / condition / f"seed_{seed}"
    done_file = out_seed_dir / "job_done.json"
    if done_file.exists():
        return json.loads(done_file.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    out_seed_dir.mkdir(parents=True, exist_ok=True)
    sp = np.random.SeedSequence(seed + (0 if condition == "vs_bayes_continuous" else 5000)).spawn(7)
    env = DecoyEnv(
        rng=np.random.default_rng(sp[0]),
        max_steps=MAIN_KWARGS["max_steps"],
        budget=MAIN_KWARGS["budget"],
        focus_cost=MAIN_KWARGS["focus_cost"],
        soc_shaping=MAIN_KWARGS["soc_shaping"],
        fraud_mu=MAIN_KWARGS["fraud_mu"],
        fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
        step_cost=MAIN_KWARGS["step_cost"],
    )
    mrk = {r: QLearning(trd_space(), alpha=MAIN_KWARGS["alpha_trd"], gamma=MAIN_KWARGS["gamma"],
                        epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
           for r, s in zip(Role, sp[1:4])}
    soc = {r: QLearning(SOCIAL_ACTIONS, alpha=MAIN_KWARGS["alpha_trd"], gamma=MAIN_KWARGS["gamma"],
                        epsilon=MAIN_KWARGS["trd_eps"], rng=np.random.default_rng(s))
           for r, s in zip(Role, sp[4:7])}
    register = WinRegister()
    inv_pol, reset_bayes = make_online_bayes(condition, env)

    ckpt_rows = [_eval_vs_bayes(condition, seed, 0, mrk, soc, register, n_eval)]
    ckpt_set = set(ckpts)
    hist = []

    for ep_no in range(n_eps):
        cur_trd_eps = scheduled_epsilon(MAIN_KWARGS["epsilon_start"], MAIN_KWARGS["epsilon_end"], ep_no, n_eps)
        predicted_side = register.should_commit(ep_no, n_eps)
        trd_mk = mk_dual_q(mrk, soc, eps=cur_trd_eps, trick_advisor=register,
                           episode_no=ep_no, total_episodes=n_eps,
                           oracle_targets=MAIN_KWARGS["oracle_targets"])
        reset_bayes()
        inv_ep, trd_episodes, outcome = run_multi(env, inv_pol, trd_mk, state_fn=None, trd_state_fn=env.trd_q_state)
        register.record(outcome)

        role_eps = get_eps(env, trd_episodes)
        trick_ep = role_eps[Role.TRICKSTER]
        had_soc = any(isinstance(t.action, tuple) and isinstance(t.action[0], StatType) for t in trick_ep.transitions)
        t_rew = compute_trickster_reward(env, outcome, predicted_side, had_soc, register, include_confusion=True)
        _replace_last_reward(trick_ep.transitions, lambda a: isinstance(a, TraderAction), t_rew)
        _replace_last_reward(trick_ep.transitions, lambda a: isinstance(a, tuple) and isinstance(a[0], StatType), t_rew)

        for role, ep in role_eps.items():
            for trans in ep.transitions:
                if isinstance(trans.action, TraderAction):
                    mrk[role].update(trans.observation, trans.action, trans.reward,
                                     trans.next_observation, trans.done, trans.next_actions)
                elif isinstance(trans.action, tuple) and isinstance(trans.action[0], StatType):
                    soc[role].update(trans.observation, trans.action, trans.reward,
                                     trans.next_observation, trans.done, trans.next_actions)

        hist.append(mk_row(ep_no, env, inv_ep, trd_episodes, outcome))
        step_done = ep_no + 1
        if step_done in ckpt_set:
            row = _eval_vs_bayes(condition, seed, step_done, mrk, soc, register, n_eval)
            ckpt_rows.append(row)
            print(f"  [{condition:19s} seed={seed} ep={step_done:,}] F={100*row['fraudster_catch_rate']:.2f}% "
                  f"TO={100*row['timeout_rate']:.2f}% FrdConceal={100*row['mrk_FRAUDSTER_CONCEAL']:.1f}% "
                  f"MI={row['mi_role_market_bin_bits']:.3f} Len={row['mean_episode_length']:.2f}", flush=True)
            if step_done == n_eps:
                cdir = out_seed_dir / f"checkpoint_{step_done:06d}"
                cdir.mkdir(parents=True, exist_ok=True)
                np.save(cdir / "market_qtables.npy", {r.name: {k: v.copy() for k, v in a.q.items()} for r, a in mrk.items()}, allow_pickle=True)
                np.save(cdir / "social_qtables.npy", {r.name: {k: v.copy() for k, v in a.q.items()} for r, a in soc.items()}, allow_pickle=True)
                (cdir / "win_register.json").write_text(json.dumps(snapshot_register(register), indent=2), encoding="utf-8")

    _write_csv(out_seed_dir / "training_bins.csv", bin_training_history(hist, bin_size=100 if smoke else 1000))
    elapsed = time.perf_counter() - t0
    for r in ckpt_rows:
        r["wall_seconds"] = round(elapsed, 2)
    payload = {"condition": condition, "seed": seed, "elapsed": elapsed, "rows": ckpt_rows}
    done_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"==> DONE ({elapsed/60:.1f}m) {condition} seed={seed} | final F={100*ckpt_rows[-1]['fraudster_catch_rate']:.2f}%", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=2_000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke:
        seeds = (71,)
        n_eps, ckpts, n_eval = 400, (200, 400), 100
        out_root = RESULTS_ROOT / "new_14_coadapt_vs_bayes" / "_smoke_test"
    else:
        seeds = SEEDS
        n_eps, ckpts, n_eval = args.episodes, CHECKPOINTS_100K, args.eval_episodes
        out_root = RESULTS_ROOT / "new_14_coadapt_vs_bayes"

    jobs = [(c, sd, n_eps, ckpts, n_eval, str(out_root), args.smoke) for c in CONDITIONS for sd in seeds]
    all_rows = []
    if args.workers <= 1 or len(jobs) == 1:
        for j in jobs:
            all_rows.extend(_run_one_job(j)["rows"])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_run_one_job, jobs):
                all_rows.extend(res["rows"])

    all_rows.sort(key=lambda r: (r["condition"], r["checkpoint"], r["seed"]))
    _write_csv(out_root / "new_14_coadapt_vs_bayes_per_seed.csv", all_rows)

    df = pd.DataFrame(all_rows)
    summary = {"by_condition_and_checkpoint": {}}
    for cond in CONDITIONS:
        summary["by_condition_and_checkpoint"][cond] = {}
        for ck in (0,) + tuple(ckpts):
            sub = df[(df["condition"] == cond) & (df["checkpoint"] == ck)]
            summary["by_condition_and_checkpoint"][cond][str(ck)] = {
                m: summarize_seeds(sub[m].to_numpy())
                for m in ["fraudster_catch_rate", "timeout_rate", "conditional_fraudster_rate",
                          "mean_reward", "mean_episode_length", "mean_focuses",
                          "mrk_FRAUDSTER_CONCEAL", "mi_role_market_bin_bits"]
            }
    (out_root / "new_14_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNEW EXP 14 COMPLETE in {(time.perf_counter()-t0)/60:.2f} min -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
