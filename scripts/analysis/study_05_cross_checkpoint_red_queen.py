#!/usr/bin/env python3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv
from decoy.multi_runner import run_multi
from decoy.multi_training import mk_row
from decoy.training import mk_dual_q, mk_inv
from experiments_new._common import MAIN_KWARGS, load_joint_checkpoint

RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
N_EVAL = 1000


def discover_joint_checkpoints(seed_dir: Path) -> dict[int, Path]:
    found = {}
    for p in seed_dir.glob("checkpoint_*"):
        m = re.match(r"checkpoint_(\d+)$", p.name)
        if m and (p / "investigator_qtable.npy").exists() and (p / "market_qtables.npy").exists():
            found[int(m.group(1))] = p
    return dict(sorted(found.items()))


def _run_seed(args) -> list[dict]:
    sd, common_ckpts = args
    ckpt_map = discover_joint_checkpoints(RUNS / "new_03_main_joint" / f"seed_{sd}")
    loaded = {
        ck: load_joint_checkpoint(ckpt_map[ck], seed=sd + ck // 1000)
        for ck in common_ckpts
    }

    rows = []
    for i_ck, t_inv in enumerate(common_ckpts):
        inv, _, _, _ = loaded[t_inv]
        inv_pol = mk_inv(inv)
        for j_ck, t_trd in enumerate(common_ckpts):
            _, mrk, soc, reg = loaded[t_trd]
            total_eps = max(reg.episodes_seen, N_EVAL) if reg is not None else N_EVAL
            trd_mk = mk_dual_q(
                mrk, soc, eps=0.0, trick_advisor=reg,
                episode_no=0, total_episodes=total_eps,
                oracle_targets=MAIN_KWARGS["oracle_targets"],
            )
            env = DecoyEnv(
                rng=np.random.default_rng(505_000_000 + sd * 100_000 + i_ck * 1_000 + j_ck * 10),
                max_steps=MAIN_KWARGS["max_steps"],
                budget=MAIN_KWARGS["budget"],
                focus_cost=MAIN_KWARGS["focus_cost"],
                soc_shaping=MAIN_KWARGS["soc_shaping"],
                fraud_mu=MAIN_KWARGS["fraud_mu"],
                fraud_profit_scale=MAIN_KWARGS["fraud_profit_scale"],
                step_cost=MAIN_KWARGS["step_cost"],
            )
            hist = []
            for ep_no in range(N_EVAL):
                inv_ep, trd_eps, outcome = run_multi(
                    env, inv_pol, trd_mk,
                    state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
                )
                hist.append(mk_row(ep_no, env, inv_ep, trd_eps, outcome))

            n = len(hist)
            f_cnt = sum(1 for r in hist if r["outcome"] == "fraudster_caught")
            i_cnt = sum(1 for r in hist if r["outcome"] == "innocent_caught")
            t_cnt = sum(1 for r in hist if r["outcome"] == "trickster_caught")
            to_cnt = sum(1 for r in hist if r["outcome"] is None)
            dec = f_cnt + i_cnt + t_cnt
            rows.append({
                "seed": sd,
                "inv_ckpt": t_inv,
                "trd_ckpt": t_trd,
                "n_eval": n,
                "fraudster_catch_rate": f_cnt / n,
                "innocent_catch_rate": i_cnt / n,
                "trickster_catch_rate": t_cnt / n,
                "timeout_rate": to_cnt / n,
                "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
                "mean_reward": float(np.mean([r["inv_rew"] for r in hist])),
                "mean_focuses": float(np.mean([r["focuses"] for r in hist])),
                "mean_accusations": float(np.mean([r["accusations"] for r in hist])),
            })
    return rows


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    ci = float(stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
    t_val, p_val = stats.ttest_rel(a, b) if sd > 0 else (float("nan"), 1.0)
    return {
        "mean_diff": mean, "ci95": ci,
        "t": float(t_val), "p": float(p_val),
        "pos": int(np.sum(d > 0)), "neg": int(np.sum(d < 0)),
    }


def main():
    ckpt_maps = {sd: discover_joint_checkpoints(RUNS / "new_03_main_joint" / f"seed_{sd}") for sd in SEEDS}
    common_ckpts = sorted(set.intersection(*(set(m.keys()) for m in ckpt_maps.values())))
    assert common_ckpts, "No common joint checkpoints found"
    print("Discovered common new_03 checkpoints:", common_ckpts)

    n_workers = min(len(SEEDS), os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed_rows in ex.map(_run_seed, [(sd, common_ckpts) for sd in SEEDS]):
            rows.extend(seed_rows)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "study_05_red_queen_pairs.csv", index=False)

    mat_F = df.pivot_table(index="inv_ckpt", columns="trd_ckpt", values="fraudster_catch_rate", aggfunc="mean").loc[common_ckpts, common_ckpts]
    mat_TO = df.pivot_table(index="inv_ckpt", columns="trd_ckpt", values="timeout_rate", aggfunc="mean").loc[common_ckpts, common_ckpts]
    mat_CondF = df.pivot_table(index="inv_ckpt", columns="trd_ckpt", values="conditional_fraudster_rate", aggfunc="mean").loc[common_ckpts, common_ckpts]
    mat_F.to_csv(OUT / "study_05_matrix_F.csv")
    mat_TO.to_csv(OUT / "study_05_matrix_TO.csv")
    mat_CondF.to_csv(OUT / "study_05_matrix_CondF.csv")

    df3 = pd.read_csv(RUNS / "new_03_main_joint/new_03_main_joint_per_seed.csv")
    t_first, t_last = common_ckpts[0], common_ckpts[-1]
    c_last = df3[df3["checkpoint"] == t_last].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    r_last = df[(df["inv_ckpt"] == t_last) & (df["trd_ckpt"] == t_last)].set_index("seed").loc[SEEDS, "fraudster_catch_rate"].to_numpy()
    mean_align_diff = float(np.mean(r_last - c_last))
    assert abs(mean_align_diff) < 0.015, f"Alignment mismatch! mean_align_diff={mean_align_diff}"

    def cell(t_i, t_t, col="fraudster_catch_rate"):
        return df[(df["inv_ckpt"] == t_i) & (df["trd_ckpt"] == t_t)].set_index("seed").loc[SEEDS, col].to_numpy()

    contrasts = {
        "common_checkpoints": common_ckpts,
        "alignment_final_vs_new03_mean_diff": mean_align_diff,
        "forward_inv_skill_vs_10k_trd (Inv500 - Inv10)": paired_test(cell(t_last, t_first), cell(t_first, t_first)),
        "forward_inv_skill_vs_500k_trd (Inv500 - Inv10)": paired_test(cell(t_last, t_last), cell(t_first, t_last)),
        "red_queen_trd_erosion_10k_to_500k_on_Inv500": paired_test(cell(t_last, t_last), cell(t_last, t_first)),
        "red_queen_trd_erosion_50k_to_500k_on_Inv500": paired_test(cell(500000, 500000), cell(500000, 50000)),
        "late_red_queen_250k_to_500k_on_Inv500": paired_test(cell(500000, 500000), cell(500000, 250000)),
        "late_red_queen_250k_to_500k_on_Inv250": paired_test(cell(250000, 500000), cell(250000, 250000)),
        "same_step_diag_gain_10k_to_500k": paired_test(cell(t_last, t_last), cell(t_first, t_first)),
        "red_queen_TO_shift_10k_to_500k_on_Inv500": paired_test(cell(t_last, t_last, "timeout_rate"), cell(t_last, t_first, "timeout_rate")),
        "red_queen_CondF_shift_10k_to_500k_on_Inv500": paired_test(cell(t_last, t_last, "conditional_fraudster_rate"), cell(t_last, t_first, "conditional_fraudster_rate")),
    }
    (OUT / "study_05_red_queen_summary.json").write_text(json.dumps(contrasts, indent=2))

    print("\n=== STUDY 05: 6x6 CROSS-CHECKPOINT RED QUEEN MATRIX COMPLETE ===")
    print(f"Alignment check ({t_last},{t_last} vs new_03@{t_last}): mean diff = {100*mean_align_diff:+.2f} pp (PASSED)")
    print("\n--- Mean 6x6 Fraudster Catch Rate Matrix (Rows=Inv@t, Cols=Trd@t') ---")
    print(mat_F.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n--- Mean 6x6 Timeout Rate Matrix (Rows=Inv@t, Cols=Trd@t') ---")
    print(mat_TO.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n--- Mean 6x6 Conditional Accuracy Matrix (Rows=Inv@t, Cols=Trd@t') ---")
    print(mat_CondF.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n--- Paired Historical Contrasts (10 Seeds) ---")
    for k, v in contrasts.items():
        if isinstance(v, dict):
            print(f"{k:54s} | {100*v['mean_diff']:+6.2f} +/- {100*v['ci95']:.2f} pp (t={v['t']:+6.2f}, p={v['p']:.3g}, {v['pos']}+/{v['neg']}-)")


if __name__ == "__main__":
    main()
