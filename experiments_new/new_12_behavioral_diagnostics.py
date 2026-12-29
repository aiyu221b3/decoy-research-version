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

from decoy.environment import DecoyEnv, Role, StatType, TraderAction, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.training import mk_dual_q
from experiments_new._common import (
    MAIN_KWARGS,
    RESULTS_ROOT,
    SEEDS,
    _eval_shell,
    evaluate_joint_rich,
    js_divergence_bits,
    load_joint_checkpoint,
    summarize_seeds,
)

OUT_DIR = RESULTS_ROOT / "new_12_behavioral_diagnostics_fixed"
SRC_03 = RESULTS_ROOT / "new_03_main_joint"


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _probe_state_conditioned_actions(inv, mrk, soc, reg, n_eps, seed):
    sp = np.random.SeedSequence(seed).spawn(8)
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
    inv_s = _eval_shell(inv, np.random.default_rng(sp[1]))
    mrk_s = {r: _eval_shell(mrk[r], np.random.default_rng(s)) for r, s in zip(Role, sp[2:5])}
    soc_s = {r: _eval_shell(soc[r], np.random.default_rng(s)) for r, s in zip(Role, sp[5:8])}

    total_eps = max(reg.episodes_seen, n_eps) if reg is not None else n_eps
    trd_mk = mk_dual_q(
        mrk_s, soc_s, eps=0.0, trick_advisor=reg,
        episode_no=0, total_episodes=total_eps,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    def inv_pol(state, acts):
        return inv_s.act(state, epsilon=0.0, available_actions=acts)

    counts = np.zeros((3, 2, 3), dtype=np.int64)
    trk_soc = np.zeros(5, dtype=np.int64)

    for _ in range(n_eps):
        _, trd_eps, _ = run_multi(
            env, inv_pol, trd_mk,
            state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
        )
        for i in TRADER_IDS:
            r_idx = env.roles[i].value
            for t in trd_eps[i].transitions:
                if isinstance(t.action, TraderAction):
                    # 2 means self accused
                    is_accused = 1 if t.observation[1] == 2 else 0
                    counts[r_idx, is_accused, t.action.value] += 1
                elif r_idx == Role.TRICKSTER.value and isinstance(t.action, tuple) and isinstance(t.action[0], StatType):
                    kind, tgt = t.action
                    if kind == StatType.NEUTRAL:
                        trk_soc[0] += 1
                    elif kind == StatType.DEFEND:
                        trk_soc[1 if tgt == i else 2] += 1
                    elif kind == StatType.ACCUSE:
                        trk_soc[3] += 1
                    else:
                        trk_soc[4] += 1

    out = {}
    for role in Role:
        r_idx = role.value
        for acc_flag, tag in ((0, "unaccused"), (1, "accused")):
            vec = counts[r_idx, acc_flag]
            tot = max(int(vec.sum()), 1)
            for act in TraderAction:
                out[f"{role.name}_{tag}_{act.name}"] = float(vec[act.value] / tot)
        out[f"{role.name}_js_acc_vs_unacc_mrk"] = js_divergence_bits(counts[r_idx, 1], counts[r_idx, 0])
    out["trk_soc_vec"] = trk_soc.tolist()
    return out


def _run_one_seed(job):
    seed, ckpt_dir, eval_eps, out_root = job
    seed_file = Path(out_root) / f"seed_{seed}.json"
    if seed_file.exists():
        return {"skipped": True, "seed": seed, "row": json.loads(seed_file.read_text(encoding="utf-8"))}

    t0 = time.perf_counter()
    inv, mrk, soc, reg = load_joint_checkpoint(ckpt_dir, seed=0)
    base_seed = 120_000_000 + seed * 10_000

    ev_foc_on = evaluate_joint_rich(
        inv, mrk, soc, n_eps=eval_eps, seed=base_seed,
        win_register=reg, disable_focus=False,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )
    ev_foc_off = evaluate_joint_rich(
        inv, mrk, soc, n_eps=eval_eps, seed=base_seed,
        win_register=reg, disable_focus=True,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )

    ev_wr_off_cf = evaluate_joint_rich(
        inv, mrk, soc, n_eps=eval_eps, seed=base_seed,
        win_register=None, disable_focus=False,
        oracle_targets=MAIN_KWARGS["oracle_targets"],
    )

    cond_on = _probe_state_conditioned_actions(inv, mrk, soc, reg, n_eps=eval_eps, seed=base_seed + 100)
    cond_off = _probe_state_conditioned_actions(inv, mrk, soc, None, n_eps=eval_eps, seed=base_seed + 100)
    trk_soc_shift_js = js_divergence_bits(cond_on["trk_soc_vec"], cond_off["trk_soc_vec"])

    row = {
        "seed": int(seed),
        "eval_episodes": int(eval_eps),
        "foc_on_F": ev_foc_on["fraudster_catch_rate"],
        "foc_off_F": ev_foc_off["fraudster_catch_rate"],
        "delta_foc_F": ev_foc_on["fraudster_catch_rate"] - ev_foc_off["fraudster_catch_rate"],
        "foc_on_CondF": ev_foc_on["conditional_fraudster_rate"],
        "foc_off_CondF": ev_foc_off["conditional_fraudster_rate"],
        "delta_foc_CondF": ev_foc_on["conditional_fraudster_rate"] - ev_foc_off["conditional_fraudster_rate"],
        "foc_on_Rew": ev_foc_on["mean_reward"],
        "foc_off_Rew": ev_foc_off["mean_reward"],
        "delta_foc_Rew": ev_foc_on["mean_reward"] - ev_foc_off["mean_reward"],
        "foc_on_TO": ev_foc_on["timeout_rate"],
        "foc_off_TO": ev_foc_off["timeout_rate"],
        "foc_on_mean_focuses": ev_foc_on["mean_focuses"],
        "wr_cf_delta_F": ev_foc_on["fraudster_catch_rate"] - ev_wr_off_cf["fraudster_catch_rate"],
        "wr_cf_delta_Rew": ev_foc_on["mean_reward"] - ev_wr_off_cf["mean_reward"],
        "wr_cf_trk_soc_shift_js_bits": trk_soc_shift_js,
        "frd_unaccused_CONCEAL": cond_on["FRAUDSTER_unaccused_CONCEAL"],
        "frd_accused_CONCEAL": cond_on["FRAUDSTER_accused_CONCEAL"],
        "frd_stealth_shift_CONCEAL": cond_on["FRAUDSTER_accused_CONCEAL"] - cond_on["FRAUDSTER_unaccused_CONCEAL"],
        "frd_unaccused_SIGNAL": cond_on["FRAUDSTER_unaccused_SIGNAL"],
        "frd_accused_SIGNAL": cond_on["FRAUDSTER_accused_SIGNAL"],
        "frd_js_acc_vs_unacc_mrk": cond_on["FRAUDSTER_js_acc_vs_unacc_mrk"],
        "inn_unaccused_CONCEAL": cond_on["INNOCENT_unaccused_CONCEAL"],
        "inn_accused_CONCEAL": cond_on["INNOCENT_accused_CONCEAL"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }

    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return {"skipped": False, "seed": seed, "row": row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        src_base = SRC_03 / "_smoke_test"
        out_root = OUT_DIR / "_smoke_test"
        seeds = (71, 74)
        ckpt_name = "checkpoint_000600"
        eval_eps = 200
        workers = 2
    else:
        src_base = SRC_03
        out_root = OUT_DIR
        seeds = SEEDS
        ckpt_name = "checkpoint_500000"
        eval_eps = 10_000
        workers = min(args.workers, len(seeds))

    jobs = []
    for s in seeds:
        cdir = src_base / f"seed_{s}" / ckpt_name
        if not cdir.exists():
            raise FileNotFoundError(f"Missing new_03 checkpoint: {cdir}")
        jobs.append((s, str(cdir), eval_eps, str(out_root)))

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== NEW EXP 12: Behavioral & Counterfactual Diagnostics ({len(jobs)} seeds x {eval_eps:,} eps) ===", flush=True)
    t_start = time.perf_counter()

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_one_seed, j) for j in jobs]):
            res = fut.result()
            r = res["row"]
            rows.append(r)
            tag = "SKIP" if res["skipped"] else f"DONE ({r['wall_seconds']:.1f}s)"
            print(
                f"  {tag:12s} seed={r['seed']:3d} | dFoc_F={r['delta_foc_F']*100:+5.2f}pp "
                f"dFoc_Rew={r['delta_foc_Rew']:+5.2f} | FrdStealth(acc-unacc)={r['frd_stealth_shift_CONCEAL']*100:+5.2f}pp "
                f"| TrkShift_JS={r['wr_cf_trk_soc_shift_js_bits']:.4f}b",
                flush=True,
            )

    rows.sort(key=lambda r: r["seed"])
    _write_csv(out_root / "new_12_behavioral_diagnostics_per_seed.csv", rows)

    summary_keys = [k for k in rows[0].keys() if k not in ("seed", "eval_episodes", "wall_seconds")]
    summary = {k: summarize_seeds([r[k] for r in rows]) for k in summary_keys}
    (out_root / "new_12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNEW EXP 12 COMPLETE in {(time.perf_counter() - t_start)/60:.2f} min -> {out_root}")


if __name__ == "__main__":
    main()
