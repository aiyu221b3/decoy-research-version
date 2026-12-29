import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, InvAction, Role, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.multi_training import mk_row
from decoy.training import mk_dual_q
from experiments_new._common import (
    MAIN_KWARGS,
    MATCHED_LATENT_STD,
    RESULTS_ROOT,
    SEEDS,
    _eval_shell,
    load_joint_checkpoint,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_10_baselines_and_bayes"
POLICIES = ("random_legal", "always_timeout", "heuristic_max_mean", "bayes_sequential")


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _log_norm_pdf(y, mu, var):
    return -0.5 * (math.log(2.0 * math.pi * var) + ((y - mu) ** 2) / var)


def _logsumexp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _make_baseline_policy(policy_name, env, rng):
    bayes_state = {"log_post": np.zeros(3, dtype=float), "last_step": 0}
    mu_f = float(env.fraud_mu)
    std_x = float(MATCHED_LATENT_STD)
    frd_scales = (0.5, 1.0, 1.5)
    non_scales = (0.5, 1.0, 1.5)

    def _update_bayes():
        if env.step_count <= 1 and bayes_state["last_step"] != 1:
            bayes_state["log_post"] = np.zeros(3, dtype=float)
            bayes_state["last_step"] = 0
        if env.step_count == bayes_state["last_step"]:
            return
        bayes_state["last_step"] = env.step_count

        ll_f = np.zeros(3, dtype=float)
        ll_0 = np.zeros(3, dtype=float)
        for i in TRADER_IDS:
            y = float(env.obs_hist[i][-1])
            obs_sig = env.obs_sig * (env.focus_noise_scale if env.last_focus_target == i else 1.0)
            obs_var = obs_sig ** 2
            ll_f[i] = _logsumexp([
                _log_norm_pdf(y, sc * mu_f, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                for sc in frd_scales
            ])
            ll_0[i] = _logsumexp([
                _log_norm_pdf(y, 0.0, (sc * std_x) ** 2 + obs_var) - math.log(3.0)
                for sc in non_scales
            ])
        bayes_state["log_post"] += (ll_f - ll_0)
        bayes_state["log_post"] -= _logsumexp(bayes_state["log_post"].tolist())

    def policy(state, acts):
        if policy_name == "random_legal":
            return acts[int(rng.integers(len(acts)))]

        if policy_name == "always_timeout":
            obs_acts = [a for a in acts if a[0] == InvAction.OBSERVE]
            return obs_acts[0] if obs_acts else acts[0]

        if policy_name == "heuristic_max_mean":
            means = [float(np.mean(env.obs_hist[i])) for i in TRADER_IDS]
            top = int(np.argmax(means))
            if env.focus_charges > 0 and (InvAction.FOCUS, top) in acts:
                return (InvAction.FOCUS, top)
            if env.rem_budget == 1:
                if (InvAction.VOTE, top) in acts and means[top] > 0.2:
                    return (InvAction.VOTE, top)
                return (InvAction.OBSERVE, top)
            if env.rem_budget == 2:
                if env.accus == top and (InvAction.VOTE, top) in acts and means[top] > 0.2:
                    return (InvAction.VOTE, top)
                if (InvAction.ACCUSE, top) in acts:
                    return (InvAction.ACCUSE, top)
            if env.step_count >= 5 and means[top] > 0.75:
                if env.accus == top and (InvAction.VOTE, top) in acts:
                    return (InvAction.VOTE, top)
                if (InvAction.ACCUSE, top) in acts:
                    return (InvAction.ACCUSE, top)
            return (InvAction.OBSERVE, top)

        if policy_name == "bayes_sequential":
            _update_bayes()
            probs = np.exp(bayes_state["log_post"])
            top = int(np.argmax(probs))
            p_top = float(probs[top])
            # compare with timeout
            vote_ev_positive = (10.0 * p_top - 6.5 * (1.0 - p_top)) > env.inv_reward(None)

            if p_top >= 0.94:
                if env.accus == top and (InvAction.VOTE, top) in acts:
                    return (InvAction.VOTE, top)
                if env.rem_budget >= 2 and (InvAction.ACCUSE, top) in acts:
                    return (InvAction.ACCUSE, top)

            if env.focus_charges > 0 and env.rem_budget >= 2 and (InvAction.FOCUS, top) in acts:
                return (InvAction.FOCUS, top)

            if env.rem_budget == 1:
                if env.accus == top and vote_ev_positive and (InvAction.VOTE, top) in acts:
                    return (InvAction.VOTE, top)
                return (InvAction.OBSERVE, top)
            if env.rem_budget == 2:
                if env.accus == top and p_top >= 0.85 and (InvAction.VOTE, top) in acts:
                    return (InvAction.VOTE, top)
                if vote_ev_positive and (InvAction.ACCUSE, top) in acts:
                    return (InvAction.ACCUSE, top)
                return (InvAction.OBSERVE, top)

            return (InvAction.OBSERVE, top)

        raise ValueError(f"Unknown baseline policy: {policy_name}")

    return policy


def _run_one_seed(job):
    seed, ckpt_dir, eval_eps, source_tag, out_root = job
    seed_file = Path(out_root) / f"seed_{seed}.json"
    if seed_file.exists():
        return {"skipped": True, "seed": seed, "rows": json.loads(seed_file.read_text(encoding="utf-8"))}

    t0 = time.perf_counter()
    _, mrk_loaded, soc_loaded, reg = load_joint_checkpoint(ckpt_dir, seed=0)
    rows = []

    for p_idx, pname in enumerate(POLICIES):
        eval_seed = 100_000_000 + p_idx * 10_000_000 + seed * 1_000
        sp = np.random.SeedSequence(eval_seed).spawn(9)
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
        pol_rng = np.random.default_rng(sp[1])
        mrk_s = {r: _eval_shell(mrk_loaded[r], np.random.default_rng(s)) for r, s in zip(Role, sp[2:5])}
        soc_s = {r: _eval_shell(soc_loaded[r], np.random.default_rng(s)) for r, s in zip(Role, sp[5:8])}

        total_eps = max(reg.episodes_seen, eval_eps) if reg is not None else eval_eps
        trd_mk = mk_dual_q(
            mrk_s, soc_s, eps=0.0, trick_advisor=reg,
            episode_no=0, total_episodes=total_eps,
            oracle_targets=MAIN_KWARGS["oracle_targets"],
        )
        inv_pol = _make_baseline_policy(pname, env, pol_rng)

        hist = []
        for ep_no in range(eval_eps):
            inv_ep, trd_eps, outcome = run_multi(
                env, inv_pol, trd_mk,
                state_fn=None, trd_state_fn=env.trd_q_state,
            )
            hist.append(mk_row(ep_no, env, inv_ep, trd_eps, outcome))

        n = len(hist)
        f_cnt = sum(1 for r in hist if r["outcome"] == "fraudster_caught")
        i_cnt = sum(1 for r in hist if r["outcome"] == "innocent_caught")
        t_cnt = sum(1 for r in hist if r["outcome"] == "trickster_caught")
        to_cnt = sum(1 for r in hist if r["outcome"] is None)
        dec = f_cnt + i_cnt + t_cnt
        rows.append({
            "source": source_tag,
            "policy": pname,
            "seed": int(seed),
            "eval_episodes": int(eval_eps),
            "fraudster_catch_rate": f_cnt / n,
            "innocent_catch_rate": i_cnt / n,
            "trickster_catch_rate": t_cnt / n,
            "timeout_rate": to_cnt / n,
            "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
            "mean_reward": float(np.mean([r["inv_rew"] for r in hist])),
            "mean_observations": float(np.mean([r["observations"] for r in hist])),
            "mean_accusations": float(np.mean([r["accusations"] for r in hist])),
            "mean_votes": float(np.mean([r["votes"] for r in hist])),
            "mean_focuses": float(np.mean([r["focuses"] for r in hist])),
            "mean_episode_length": float(np.mean([r["length"] for r in hist])),
        })

    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"skipped": False, "seed": seed, "rows": rows, "elapsed": time.perf_counter() - t0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("new_03", "new_09"), default="new_03")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.source == "new_03":
        src_base = RESULTS_ROOT / "new_03_main_joint"
        ckpt_name = "checkpoint_000600" if args.smoke else "checkpoint_500000"
    else:
        src_base = RESULTS_ROOT / "new_09_dynamics_ablation" / "OU"
        ckpt_name = "checkpoint_000600" if args.smoke else "checkpoint_100000"

    if args.smoke:
        out_root = OUT_DIR / f"_smoke_{args.source}"
        seeds = (71, 74)
        eval_eps = 200
        if args.source == "new_03":
            src_base = RESULTS_ROOT / "new_03_main_joint" / "_smoke_test"
        else:
            src_base = RESULTS_ROOT / "new_09_dynamics_ablation" / "_smoke_test" / "OU"
            seeds = (71,)
        workers = len(seeds)
    else:
        out_root = OUT_DIR / f"vs_{args.source}"
        seeds = SEEDS
        eval_eps = 10_000
        workers = min(args.workers, len(seeds))

    jobs = []
    for s in seeds:
        cdir = src_base / f"seed_{s}" / ckpt_name
        if not cdir.exists():
            raise FileNotFoundError(f"Missing frozen trader checkpoint: {cdir}")
        jobs.append((s, str(cdir), eval_eps, args.source, str(out_root)))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 10: Baselines & Sequential Bayes vs {args.source} ({len(jobs)} seeds x {eval_eps:,} eps) ===", flush=True)
    t_start = time.perf_counter()

    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_one_seed, j) for j in jobs]):
            res = fut.result()
            all_rows.extend(res["rows"])
            b_row = next(r for r in res["rows"] if r["policy"] == "bayes_sequential")
            tag = "SKIP" if res["skipped"] else f"DONE ({res['elapsed']:.1f}s)"
            print(
                f"  {tag:12s} seed={res['seed']:3d} | Bayes F={b_row['fraudster_catch_rate']*100:5.2f}% "
                f"TO={b_row['timeout_rate']*100:5.2f}% CondF={b_row['conditional_fraudster_rate']*100:5.2f}% "
                f"Rew={b_row['mean_reward']:+6.3f}",
                flush=True,
            )

    all_rows.sort(key=lambda r: (POLICIES.index(r["policy"]), r["seed"]))
    _write_csv(out_root / f"new_10_baselines_vs_{args.source}_per_seed.csv", all_rows)

    metrics = (
        "fraudster_catch_rate", "innocent_catch_rate", "trickster_catch_rate",
        "timeout_rate", "conditional_fraudster_rate", "mean_reward",
        "mean_focuses", "mean_episode_length",
    )
    summary = {
        pname: {m: summarize_seeds([r[m] for r in all_rows if r["policy"] == pname]) for m in metrics}
        for pname in POLICIES
    }
    (out_root / f"new_10_summary_vs_{args.source}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNEW EXP 10 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
