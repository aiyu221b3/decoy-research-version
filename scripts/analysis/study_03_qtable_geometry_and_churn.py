#!/usr/bin/env python3
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoy.training import inv_action_space

RUNS = ROOT / "results" / "new_runs"
OUT = ROOT / "results" / "deep_studies"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [71, 74, 77, 101, 104, 107, 131, 134, 137, 149]


def build_action_meta():
    acts = inv_action_space()
    meta = []
    for idx, act in enumerate(acts):
        kind = act[0].name if hasattr(act[0], "name") else str(act[0])
        tgt = int(act[1])
        meta.append((idx, kind, tgt))
    return meta


ACTION_META = build_action_meta()
ACTION_FAM = {idx: kind for idx, kind, _ in ACTION_META}

LEGAL_LUT = {}
for acc in (-1, 0, 1, 2):
    for has_foc in (False, True):
        legal = []
        for idx, kind, tgt in ACTION_META:
            if kind == "OBSERVE":
                legal.append(idx)
            elif kind == "ACCUSE":
                legal.append(idx)
            elif kind == "FOCUS":
                if has_foc:
                    legal.append(idx)
            elif kind == "VOTE":
                if acc != -1 and tgt == acc:
                    legal.append(idx)
        LEGAL_LUT[(acc, has_foc)] = np.array(legal, dtype=int)


def legal_indices_for_state(state_tuple: tuple) -> np.ndarray:
    acc = int(state_tuple[11])
    has_foc = int(state_tuple[13]) > 0
    return LEGAL_LUT[(acc, has_foc)]


def load_qtable(path: Path) -> dict:
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        obj = obj.item()
    assert isinstance(obj, dict), f"Expected dict at {path}"
    return obj


def discover_checkpoints(seed_dir: Path) -> list[tuple[int, Path]]:
    ckpts = []
    for p in seed_dir.glob("checkpoint_*"):
        m = re.match(r"checkpoint_(\d+)$", p.name)
        if m and (p / "investigator_qtable.npy").exists():
            ckpts.append((int(m.group(1)), p))
    return sorted(ckpts, key=lambda x: x[0])


def masked_margin_stats(qdict: dict) -> dict:
    n_all = len(qdict)
    all_margins = np.empty(n_all, dtype=float)
    updated_margins = []
    n_pos_best = 0
    n_illegal_argmax_bug = 0

    for i, (k, v) in enumerate(qdict.items()):
        arr = np.asarray(v, dtype=float).ravel()
        leg = legal_indices_for_state(k)
        lvals = arr[leg]
        if int(np.argmax(arr)) not in leg:
            n_illegal_argmax_bug += 1
        part = np.partition(lvals, -2)
        margin = float(part[-1] - part[-2])
        all_margins[i] = margin
        nz_legal = int(np.sum(np.abs(lvals) > 1e-12))
        if nz_legal >= 2:
            updated_margins.append(margin)
        if part[-1] > 1e-12:
            n_pos_best += 1

    upd = np.asarray(updated_margins, dtype=float)
    return {
        "n_states": n_all,
        "n_updated_2plus_legal": len(upd),
        "frac_updated_2plus": float(len(upd) / n_all) if n_all else np.nan,
        "frac_pos_best_legal": float(n_pos_best / n_all) if n_all else np.nan,
        "frac_unmasked_illegal": float(n_illegal_argmax_bug / n_all) if n_all else np.nan,
        "mean_margin_all_legal": float(np.mean(all_margins)),
        "mean_margin_updated": float(np.mean(upd)) if len(upd) else np.nan,
        "median_margin_updated": float(np.median(upd)) if len(upd) else np.nan,
        "q25_margin_updated": float(np.percentile(upd, 25)) if len(upd) else np.nan,
        "q75_margin_updated": float(np.percentile(upd, 75)) if len(upd) else np.nan,
    }


def compare_two_qtables_masked(qa: dict, qb: dict) -> dict:
    ka, kb = set(qa.keys()), set(qb.keys())
    shared = ka & kb
    union = ka | kb
    jaccard = len(shared) / len(union) if union else 0.0

    flips_all, fam_flips_all = 0, 0
    flips_upd, fam_flips_upd, n_upd = 0, 0, 0
    l1_upd, linf_upd = [], []
    fam_a_upd = {f: 0 for f in set(ACTION_FAM.values())}
    fam_b_upd = {f: 0 for f in set(ACTION_FAM.values())}

    for k in shared:
        va = np.asarray(qa[k], dtype=float).ravel()
        vb = np.asarray(qb[k], dtype=float).ravel()
        leg = legal_indices_for_state(k)
        la, lb = va[leg], vb[leg]
        aa = int(leg[int(np.argmax(la))])
        ab = int(leg[int(np.argmax(lb))])
        fa, fb = ACTION_FAM[aa], ACTION_FAM[ab]

        if aa != ab:
            flips_all += 1
        if fa != fb:
            fam_flips_all += 1

        # two nonzero legal values each
        if np.sum(np.abs(la) > 1e-12) >= 2 and np.sum(np.abs(lb) > 1e-12) >= 2:
            n_upd += 1
            if aa != ab:
                flips_upd += 1
            if fa != fb:
                fam_flips_upd += 1
            diff = np.abs(la - lb)
            l1_upd.append(float(np.mean(diff)))
            linf_upd.append(float(np.max(diff)))
            fam_a_upd[fa] += 1
            fam_b_upd[fb] += 1

    n_s = len(shared)
    out = {
        "n_a": len(ka),
        "n_b": len(kb),
        "n_shared": n_s,
        "jaccard": float(jaccard),
        "masked_flip_all": float(flips_all / n_s) if n_s else np.nan,
        "masked_fam_flip_all": float(fam_flips_all / n_s) if n_s else np.nan,
        "n_shared_updated_both": n_upd,
        "masked_flip_updated": float(flips_upd / n_upd) if n_upd else np.nan,
        "masked_fam_flip_updated": float(fam_flips_upd / n_upd) if n_upd else np.nan,
        "mean_abs_q_diff_updated": float(np.mean(l1_upd)) if n_upd else np.nan,
        "mean_linf_q_diff_updated": float(np.mean(linf_upd)) if n_upd else np.nan,
    }
    for fam in sorted(fam_a_upd.keys()):
        out[f"upd_frac_a_{fam}"] = float(fam_a_upd[fam] / n_upd) if n_upd else np.nan
        out[f"upd_frac_b_{fam}"] = float(fam_b_upd[fam] / n_upd) if n_upd else np.nan
    return out


def analyze_plateau_oscillations(exp_dir: Path, exp_name: str) -> list[dict]:
    rows = []
    for sd in SEEDS:
        p = exp_dir / f"seed_{sd}" / "training_bins.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        cand_f = [c for c in df.columns if "fraud" in c.lower() and ("catch" in c.lower() or "rate" in c.lower())]
        cand_rew = [c for c in df.columns if "reward" in c.lower() or "inv_rew" in c.lower()]
        col = cand_f[0] if cand_f else (cand_rew[0] if cand_rew else df.select_dtypes(include=[np.number]).columns[-1])
        vals = df[col].dropna().to_numpy(dtype=float)

        start_idx = int(round(0.80 * len(vals)))
        plat = vals[start_idx:]
        if len(plat) < 10:
            continue
        slope = float(np.polyfit(np.arange(len(plat)), plat, 1)[0])
        detr = signal.detrend(plat, type="linear")
        sd_detr = float(np.std(detr, ddof=1))
        ac1 = float(np.corrcoef(detr[:-1], detr[1:])[0, 1]) if sd_detr > 1e-12 else 0.0
        ac2 = float(np.corrcoef(detr[:-2], detr[2:])[0, 1]) if sd_detr > 1e-12 else 0.0
        ac5 = float(np.corrcoef(detr[:-5], detr[5:])[0, 1]) if sd_detr > 1e-12 else 0.0
        fft_pow = np.abs(np.fft.rfft(detr)) ** 2
        fft_pow[0] = 0.0
        dom_ratio = float(np.max(fft_pow) / np.sum(fft_pow)) if np.sum(fft_pow) > 0 else 0.0

        rows.append({
            "experiment": exp_name,
            "seed": sd,
            "metric_col": col,
            "n_bins_total": len(vals),
            "n_bins_plateau": len(plat),
            "plateau_mean": float(np.mean(plat)),
            "plateau_linear_slope_per_bin": slope,
            "plateau_detrended_sd": sd_detr,
            "detrended_lag1_ac": ac1,
            "detrended_lag2_ac": ac2,
            "detrended_lag5_ac": ac5,
            "detrended_dom_fft_frac": dom_ratio,
        })
    return rows


def audit_alpha_and_exact_winregister() -> tuple[list[dict], dict]:
    rows = []
    wr_exact = {}

    for exp_name, summ_name in [
        ("new_03_main_joint", "new_03_summary.json"),
        ("new_07_fixed_alpha_joint", "new_07_summary.json"),
    ]:
        sp = RUNS / exp_name / summ_name
        if sp.exists():
            data = json.loads(sp.read_text())
            wr_exact[exp_name] = {
                "summary_first_commits": data.get("first_commits", None),
                "win_register_500k_by_seed": {},
            }
            for sd in SEEDS:
                wp = RUNS / exp_name / f"seed_{sd}" / "checkpoint_500000" / "win_register.json"
                if wp.exists():
                    wr_exact[exp_name]["win_register_500k_by_seed"][str(sd)] = json.loads(wp.read_text())

    for exp_name, fname in [
        ("new_03_main_joint", "alpha_and_register_trace.csv"),
        ("new_07_fixed_alpha_joint", "alpha_and_register_trace.csv"),
        ("new_04_fresh_inv_500k", "alpha_trace.csv"),
        ("new_06_win_register_off", "alpha_trace.csv"),
    ]:
        for sd in SEEDS:
            p = RUNS / exp_name / f"seed_{sd}" / fname
            if not p.exists():
                continue
            df = pd.read_csv(p)
            alpha = df["inv_alpha"].to_numpy(dtype=float)
            rec = {
                "experiment": exp_name,
                "seed": sd,
                "alpha_mean": float(np.mean(alpha)),
                "alpha_sd": float(np.std(alpha, ddof=1)),
                "alpha_frac_at_min_003": float(np.mean(alpha <= 0.0301)),
                "alpha_frac_at_max_012": float(np.mean(alpha >= 0.1199)),
                "alpha_final": float(alpha[-1]),
                "final_inv_q_size": int(df["inv_q_size"].iloc[-1]),
            }
            if "wr_pred_prob" in df.columns:
                ep = df["episode"].to_numpy(dtype=float)
                prob = df["wr_pred_prob"].to_numpy(dtype=float)
                rem = 500000.0 - ep
                elig = (ep >= 2000.0) & (prob >= 0.6) & (np.abs(prob - 0.5) * rem >= 10.0)
                if elig.any():
                    i0 = int(np.argmax(elig))
                    rec["wr_first_commit_ep_trace"] = int(ep[i0])
                    rec["wr_first_commit_side_trace"] = str(df["wr_pred_winner"].iloc[i0])
                    w_post = df["wr_pred_winner"].astype(str).iloc[i0:].to_numpy()
                    rec["wr_n_flips_post_commit"] = int(np.sum(w_post[1:] != w_post[:-1]))
                else:
                    rec["wr_first_commit_ep_trace"] = -1
                    rec["wr_first_commit_side_trace"] = "NEVER"
                    rec["wr_n_flips_post_commit"] = 0
                rec["wr_final_pred_prob"] = float(prob[-1])
                rec["wr_final_pred_winner"] = str(df["wr_pred_winner"].iloc[-1])
            rows.append(rec)
    return rows, wr_exact


def main():
    margin_rows, churn_rows, cross_rows = [], [], []

    for exp_name in ["new_01_frozen_q", "new_03_main_joint", "new_04_fresh_inv_500k",
                     "new_06_win_register_off", "new_07_fixed_alpha_joint"]:
        exp_dir = RUNS / exp_name
        for sd in SEEDS:
            ckpts = discover_checkpoints(exp_dir / f"seed_{sd}")
            if not ckpts:
                continue
            last_step, last_dir = ckpts[-1]
            q_last = load_qtable(last_dir / "investigator_qtable.npy")
            m_info = masked_margin_stats(q_last)
            m_info.update({"experiment": exp_name, "seed": sd, "checkpoint": last_step})
            margin_rows.append(m_info)

            for (s1, d1), (s2, d2) in zip(ckpts[:-1], ckpts[1:]):
                q1 = load_qtable(d1 / "investigator_qtable.npy")
                q2 = load_qtable(d2 / "investigator_qtable.npy")
                cmp_d = compare_two_qtables_masked(q1, q2)
                cmp_d.update({"experiment": exp_name, "seed": sd, "ckpt_from": s1, "ckpt_to": s2})
                churn_rows.append(cmp_d)

    for sd in SEEDS:
        q_j = load_qtable(RUNS / "new_03_main_joint" / f"seed_{sd}" / "checkpoint_500000" / "investigator_qtable.npy")
        q_f = load_qtable(RUNS / "new_04_fresh_inv_500k" / f"seed_{sd}" / "checkpoint_500000" / "investigator_qtable.npy")
        q_frz = load_qtable(RUNS / "new_01_frozen_q" / f"seed_{sd}" / "checkpoint_500000" / "investigator_qtable.npy")

        c_jf = compare_two_qtables_masked(q_j, q_f)
        c_jf.update({"comparison": "new_03_Joint_vs_new_04_FreshBR_500k", "seed": sd})
        cross_rows.append(c_jf)

        c_jfrz = compare_two_qtables_masked(q_j, q_frz)
        c_jfrz.update({"comparison": "new_03_Joint_vs_new_01_FrozenQ_500k", "seed": sd})
        cross_rows.append(c_jfrz)

    bin_rows = []
    for exp_name in ["new_01_frozen_q", "new_02_frozen_mc", "new_03_main_joint",
                     "new_04_fresh_inv_500k", "new_06_win_register_off", "new_07_fixed_alpha_joint"]:
        bin_rows.extend(analyze_plateau_oscillations(RUNS / exp_name, exp_name))

    trace_rows, wr_exact = audit_alpha_and_exact_winregister()

    df_margin = pd.DataFrame(margin_rows)
    df_churn = pd.DataFrame(churn_rows)
    df_cross = pd.DataFrame(cross_rows)
    df_bins = pd.DataFrame(bin_rows)
    df_traces = pd.DataFrame(trace_rows)

    df_margin.to_csv(OUT / "study_03_q_margins_masked.csv", index=False)
    df_churn.to_csv(OUT / "study_03_policy_churn_masked.csv", index=False)
    df_cross.to_csv(OUT / "study_03_identical_state_masked.csv", index=False)
    df_bins.to_csv(OUT / "study_03_plateau_oscillations_detrended.csv", index=False)
    df_traces.to_csv(OUT / "study_03_alpha_register_traces_exact.csv", index=False)
    (OUT / "study_03_winregister_exact.json").write_text(json.dumps(wr_exact, indent=2))

    print("\n=== STUDY 03 (CORRECTED): LEGALLY-MASKED Q-TABLE & DETRENDED PLATEAU AUDIT ===")
    print("\n--- Final 500k Q-Table Margins (Legally Masked, >=2 Updated Legal Actions) ---")
    cols_m = ["n_states", "n_updated_2plus_legal", "frac_unmasked_illegal", "mean_margin_updated", "median_margin_updated"]
    print(df_margin.groupby("experiment")[cols_m].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Late-Training Policy Churn (250k -> 500k, Legally Masked on Updated States) ---")
    late = df_churn[(df_churn["ckpt_from"] == 250000) & (df_churn["ckpt_to"] == 500000)]
    cols_c = ["jaccard", "n_shared_updated_both", "masked_flip_updated", "masked_fam_flip_updated", "mean_abs_q_diff_updated"]
    print(late.groupby("experiment")[cols_c].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Identical-State Disagreement at 500k (Legally Masked, Updated in Both) ---")
    cols_x = ["n_shared_updated_both", "masked_flip_updated", "masked_fam_flip_updated",
              "upd_frac_a_OBSERVE", "upd_frac_b_OBSERVE", "upd_frac_a_ACCUSE", "upd_frac_b_ACCUSE",
              "upd_frac_a_FOCUS", "upd_frac_b_FOCUS", "upd_frac_a_VOTE", "upd_frac_b_VOTE"]
    print(df_cross.groupby("comparison")[cols_x].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Post-Decay Plateau (400k-500k, Linearly Detrended) Oscillations ---")
    cols_b = ["plateau_mean", "plateau_detrended_sd", "detrended_lag1_ac", "detrended_lag5_ac", "detrended_dom_fft_frac"]
    print(df_bins.groupby("experiment")[cols_b].mean().to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Exact WinRegister Commit Timing & Alpha Saturation ---")
    cols_t = ["alpha_mean", "alpha_frac_at_min_003", "alpha_frac_at_max_012", "wr_first_commit_ep_trace", "wr_n_flips_post_commit", "wr_final_pred_prob"]
    print(df_traces.groupby("experiment")[cols_t].mean(numeric_only=True).to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nnew_03_summary.json first_commits:", wr_exact.get("new_03_main_joint", {}).get("summary_first_commits"))


if __name__ == "__main__":
    main()
