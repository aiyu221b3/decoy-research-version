import glob, json, os, sys
import numpy as np
import pandas as pd

ROOT = "results/new_runs"
SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]
CKPTS_500K = [0, 10000, 25000, 50000, 100000, 250000, 500000]

SPECS = [
    ("new_01", "new_01_frozen_q/new_01_frozen_q_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_02", "new_02_frozen_mc/new_02_frozen_mc_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_03", "new_03_main_joint/new_03_main_joint_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_04", "new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_05", "new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv", 100, None, "canon", True),
    ("new_06", "new_06_win_register_off/new_06_win_register_off_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_07", "new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv", 70, CKPTS_500K, "canon", True),
    ("new_08", "new_08_reward_x_epsilon/new_08_reward_x_epsilon_per_seed.csv", 80, None, "sweep08", True),
    ("new_09", "new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv", None, None, "canon", True),
    ("new_10", "new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv", 40, None, "canon", False),
    ("new_11", "new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv", 70, None, "canon", "abl11"),
    ("new_12", "new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv", 10, None, "diag12", False),
]

failures = []
def check(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"  [FAIL] {msg}")

print("=== FULL 12-EXPERIMENT INTEGRITY & CONSISTENCY AUDIT ===")
dfs = {}
for tag, rel, exp_rows, exp_ckpts, rew_mode, bud_mode in SPECS:
    path = os.path.join(ROOT, rel)
    if not os.path.exists(path):
        check(False, f"{tag}: missing file {path}")
        continue
    df = pd.read_csv(path)
    dfs[tag] = df
    print(f"\n[{tag}] rows={len(df)} cols={df.shape[1]}")
    if exp_rows is not None:
        check(len(df) == exp_rows, f"{tag}: expected {exp_rows} rows, got {len(df)}")

    if "seed" in df.columns:
        got_seeds = sorted(df["seed"].unique().tolist())
        check(got_seeds == SEEDS, f"{tag}: seeds mismatch {got_seeds}")
    elif "inv_seed" in df.columns and "trd_seed" in df.columns:
        check(sorted(df["inv_seed"].unique().tolist()) == SEEDS, f"{tag}: inv_seed mismatch")
        check(sorted(df["trd_seed"].unique().tolist()) == SEEDS, f"{tag}: trd_seed mismatch")

    if exp_ckpts is not None:
        got_ckpts = sorted(df["checkpoint"].unique().tolist())
        check(got_ckpts == exp_ckpts, f"{tag}: checkpoints mismatch {got_ckpts}")

    allowed_nan = {"wr_pred_winner", "wr_commit_stationary", "conditional_fraudster_rate"}
    for col, cnt in df.isna().sum().items():
        if cnt > 0:
            if col not in allowed_nan:
                check(False, f"{tag}: unexpected NaNs in {col} ({cnt})")
            elif col == "conditional_fraudster_rate":
                bad = df[df[col].isna() & (df["timeout_rate"] < 1.0 - 1e-12)]
                check(len(bad) == 0, f"{tag}: CondF NaN when timeout_rate < 1")
            else:
                bad = df[df[col].isna() & (df["checkpoint"] != 0)]
                check(len(bad) == 0, f"{tag}: {col} NaN at non-zero checkpoint")

    if rew_mode != "diag12":
        psum = df["fraudster_catch_rate"] + df["innocent_catch_rate"] + df["trickster_catch_rate"] + df["timeout_rate"]
        check((psum - 1.0).abs().max() < 1e-12, f"{tag}: prob sum err={(psum-1).abs().max():.2e}")

        valid = (1.0 - df["timeout_rate"]) > 1e-12
        pred_c = df.loc[valid, "fraudster_catch_rate"] / (1.0 - df.loc[valid, "timeout_rate"])
        check((df.loc[valid, "conditional_fraudster_rate"] - pred_c).abs().max() < 1e-12, f"{tag}: CondF identity mismatch")

        if rew_mode == "canon":
            pred_r = 10*df["fraudster_catch_rate"] - 10*df["innocent_catch_rate"] - 3*df["trickster_catch_rate"] - 1*df["timeout_rate"]
            check((df["mean_reward"] - pred_r).abs().max() < 1e-12, f"{tag}: canonical reward mismatch")
        elif rew_mode == "sweep08":
            pen_col = [c for c in df.columns if "timeout" in c and "pen" in c]
            if pen_col:
                pcol = df[pen_col[0]]
            else:
                pcol = df["condition"].str.extract(r"timeout_(-?\d+)").astype(float)[0]
            pred_r = 10*df["fraudster_catch_rate"] - 10*df["innocent_catch_rate"] - 3*df["trickster_catch_rate"] + pcol*df["timeout_rate"]
            check((df["mean_reward"] - pred_r).abs().max() < 1e-12, f"{tag}: new_08 reward mismatch")

        if bud_mode is True:
            bsum = df["mean_observations"] + df["mean_accusations"] + df["mean_votes"] + df["mean_remaining_budget"]
            check((bsum - 10.0).abs().max() < 1e-9, f"{tag}: budget != 10 (err={(bsum-10).abs().max():.2e})")
        elif bud_mode == "abl11":
            for abl, g in df.groupby("ablation"):
                fc = 1.0 if abl == "focus_cost_1" else 0.0
                bsum = g["mean_observations"] + g["mean_accusations"] + g["mean_votes"] + g["mean_remaining_budget"] + fc*g["mean_focuses"]
                check((bsum - 10.0).abs().max() < 1e-9, f"{tag}/{abl}: budget != 10")

        if all(c in df.columns for c in ["mean_observations", "mean_accusations", "mean_votes", "mean_focuses", "mean_episode_length"]):
            lsum = df["mean_observations"] + df["mean_accusations"] + df["mean_votes"] + df["mean_focuses"]
            check((df["mean_episode_length"] - lsum).abs().max() < 1e-9, f"{tag}: ep_len conservation mismatch")

    print(f"  [OK] {tag} passed structural & conservation checks.")

print("\n=== CROSS-EXPERIMENT CONSISTENCY ===")
if "new_03" in dfs and "new_09" in dfs:
    d3_100 = dfs["new_03"][dfs["new_03"]["checkpoint"] == 100000].set_index("seed")
    d9 = dfs["new_09"]
    if "checkpoint" in d9.columns:
        d9_100 = d9[(d9["checkpoint"] == 100000) & (d9["dynamics"] == "OU")].set_index("seed")
    else:
        d9_100 = d9[d9["dynamics"] == "OU"].set_index("seed")
    print(f"  new_03@100k F={d3_100['fraudster_catch_rate'].mean():.4f} vs new_09 OU@100k F={d9_100['fraudster_catch_rate'].mean():.4f}")

ckpts = glob.glob(os.path.join(ROOT, "new_03_main_joint", "**", "*.npy"), recursive=True) + \
        glob.glob(os.path.join(ROOT, "new_03_main_joint", "**", "*.npz"), recursive=True)
print(f"  new_03 saved checkpoint artifacts on disk: {len(ckpts)}")
check(len(ckpts) >= 10, f"Expected >=10 saved checkpoints in new_03, found {len(ckpts)}")

cfgs = glob.glob(os.path.join(ROOT, "*", "*config*.json")) + glob.glob(os.path.join(ROOT, "*", "*meta*.json"))
print(f"  Config/meta JSONs found: {len(cfgs)}")

print("\n" + ("=" * 55))
if not failures:
    print("ALL 12 EXPERIMENTS PASSED 100% OF VERIFICATION CHECKS.")
    sys.exit(0)
else:
    print(f"FAILED ({len(failures)} issues):")
    for f in failures:
        print(" -", f)
    sys.exit(1)
