from collections import Counter
import json
import math
from pathlib import Path
import numpy as np

from decoy.environment import DecoyEnv, InvAction, Role, StatType, TraderAction, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.multi_training import compute_trickster_reward, get_eps, mk_row
from decoy.q_learning import QLearning
from decoy.runner import available_inv_actions
from decoy.training import inv_action_space, mk_dual_q, mk_inv, trd_space
from decoy.win_register import WinRegister

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "results" / "new_runs"

SEEDS = (71, 74, 77, 101, 104, 107, 131, 134, 137, 149)
CHECKPOINTS_500K = (50_000, 100_000, 250_000, 500_000)
CHECKPOINTS_100K = (25_000, 50_000, 100_000)

SOCIAL_ACTIONS = [
    (StatType.NEUTRAL, None),
    (StatType.DEFEND, 0), (StatType.DEFEND, 1), (StatType.DEFEND, 2),
    (StatType.ACCUSE, 0), (StatType.ACCUSE, 1), (StatType.ACCUSE, 2),
    (StatType.SUPPORT, 0), (StatType.SUPPORT, 1), (StatType.SUPPORT, 2),
]

MAIN_KWARGS = dict(
    max_steps=20,
    budget=10,
    alpha=0.10,
    alpha_inv=0.10,
    alpha_trd=0.10,
    gamma=0.99,
    inv_eps=0.10,
    trd_eps=0.20,
    epsilon_decay=True,
    epsilon_start=0.20,
    epsilon_end=0.02,
    adaptive_inv_alpha=True,
    alpha_inv_min=0.03,
    alpha_inv_max=0.12,
    alpha_inv_step=0.005,
    performance_window=100,
    performance_tolerance=0.1,
    warmup_episodes=0,
    focus_cost=0,
    soc_shaping=False,
    use_win_register=True,
    oracle_targets=False,
    fraud_mu=1.0,
    fraud_profit_scale=1.0,
    inv_rewards=None,
    step_cost=0.0,
)

# ten paid and two free ticks
OU_AR = 1.0 - 0.3 * 0.01
OU_INNOV_VAR = (1.0 ** 2) * 0.01
REACHABLE_HORIZON = 12
OU_REACHABLE_VARS = np.array(
    [OU_INNOV_VAR * (1.0 - OU_AR ** (2 * t)) / (1.0 - OU_AR ** 2) for t in range(1, REACHABLE_HORIZON + 1)],
    dtype=float,
)
MATCHED_LATENT_VAR = float(np.mean(OU_REACHABLE_VARS))
MATCHED_LATENT_STD = math.sqrt(MATCHED_LATENT_VAR)


class TimeoutRewardDecoyEnv(DecoyEnv):
    def __init__(self, timeout_reward=-1.0, **kwargs):
        super().__init__(**kwargs)
        self.timeout_reward = float(timeout_reward)

    def inv_reward(self, outcome):
        if outcome is None:
            return self.timeout_reward
        return super().inv_reward(outcome)


class DynamicsDecoyEnv(DecoyEnv):
    def __init__(self, dynamics="OU", matched_std=MATCHED_LATENT_STD, **kwargs):
        if dynamics not in ("OU", "IID", "STATIC"):
            raise ValueError(f"Unknown dynamics: {dynamics}")
        super().__init__(**kwargs)
        self.dynamics = dynamics
        self.matched_std = float(matched_std)

    def _role_mu(self, i):
        return self.fraud_mu if self.roles[i] == Role.FRAUDSTER else 0.0

    def reset(self):
        roles = super().reset()
        if self.dynamics == "OU":
            return roles
        self.ou = None
        if self.dynamics == "IID":
            self.x = {i: self._role_mu(i) for i in TRADER_IDS}
        elif self.dynamics == "STATIC":
            self.x = {
                i: float(self._role_mu(i) + self.rng.normal(0.0, self.matched_std))
                for i in TRADER_IDS
            }
        return roles

    def _advance_latent(self):
        if self.dynamics == "OU":
            for i in TRADER_IDS:
                self.x[i] = self.ou[i].step(self.x[i])
        elif self.dynamics == "IID":
            for i in TRADER_IDS:
                self.x[i] = float(self._role_mu(i) + self.rng.normal(0.0, self.matched_std))
        elif self.dynamics == "STATIC":
            return

    def step(self, actions):
        if self.done:
            raise RuntimeError("episode is donee")
        focused_target = self.focus_target
        self._advance_latent()
        observ = {
            i: self.observe(i, actions[i], focused=(i == focused_target))
            for i in TRADER_IDS
        }
        self.last_focus_target = focused_target
        self.focus_target = None
        self.pub_obs = observ.copy()
        for i in TRADER_IDS:
            self.obs_hist[i].append(observ[i])
        self.step_count += 1
        if self.step_count >= self.max_steps:
            self.done = True
        inv_obs = self.get_inv_obs(observ)
        return inv_obs, self.done


def snapshot_register(reg):
    if reg is None:
        return None
    winner, prob = reg.predict()
    return {
        "episodes_seen": int(reg.episodes_seen),
        "decisive_episodes": int(reg.decisive_episodes),
        "all_history": list(reg.all_history),
        "recent_history": list(reg.recent_history),
        "entropy_history": list(reg.entropy_history),
        "predicted_winner": winner,
        "predicted_prob": None if prob is None else float(prob),
        "commit_stationary": reg.should_commit(0, max(reg.episodes_seen, 10_000)),
    }


def restore_register(snap):
    if snap is None:
        return None
    r = WinRegister()
    r.episodes_seen = int(snap["episodes_seen"])
    r.all_history = list(snap["all_history"])
    r.recent_history.extend(snap["recent_history"])
    r.entropy_history.extend(snap["entropy_history"])
    return r


def clone_q(agent, seed=0):
    out = QLearning(
        actions=list(agent.actions),
        alpha=agent.alpha,
        gamma=agent.gamma,
        epsilon=0.0,
        rng=np.random.default_rng(seed),
    )
    for k, v in agent.q.items():
        out.q[k] = np.array(v, dtype=float, copy=True)
    return out


def save_joint_checkpoint(out_dir, inv, mrk, soc, reg):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "investigator_qtable.npy", {k: v.copy() for k, v in inv.q.items()}, allow_pickle=True)
    np.save(out_dir / "market_qtables.npy", {r.name: {k: v.copy() for k, v in a.q.items()} for r, a in mrk.items()}, allow_pickle=True)
    np.save(out_dir / "social_qtables.npy", {r.name: {k: v.copy() for k, v in a.q.items()} for r, a in soc.items()}, allow_pickle=True)
    if reg is not None:
        (out_dir / "win_register.json").write_text(json.dumps(snapshot_register(reg), indent=2), encoding="utf-8")


def load_joint_checkpoint(ckpt_dir, seed=0):
    ckpt_dir = Path(ckpt_dir)
    inv_raw = np.load(ckpt_dir / "investigator_qtable.npy", allow_pickle=True).item()
    mrk_raw = np.load(ckpt_dir / "market_qtables.npy", allow_pickle=True).item()
    soc_raw = np.load(ckpt_dir / "social_qtables.npy", allow_pickle=True).item()

    inv = QLearning(actions=inv_action_space(), epsilon=0.0, rng=np.random.default_rng(seed))
    inv.q.update(inv_raw)
    mrk = {}
    for idx, r in enumerate(Role):
        a = QLearning(actions=trd_space(), epsilon=0.0, rng=np.random.default_rng(seed + 10 + idx))
        a.q.update(mrk_raw[r.name])
        mrk[r] = a
    soc = {}
    for idx, r in enumerate(Role):
        a = QLearning(actions=SOCIAL_ACTIONS, epsilon=0.0, rng=np.random.default_rng(seed + 20 + idx))
        a.q.update(soc_raw[r.name])
        soc[r] = a
    reg_path = ckpt_dir / "win_register.json"
    reg = restore_register(json.loads(reg_path.read_text(encoding="utf-8"))) if reg_path.exists() else None
    return inv, mrk, soc, reg


def save_compact_history(path, hist):
    dtype = np.dtype([
        ("episode", np.int32),
        ("outcome_code", np.int8),
        ("inv_rew", np.float32),
        ("inn_rew", np.float32),
        ("fraud_rew", np.float32),
        ("trick_rew", np.float32),
        ("observations", np.int16),
        ("accusations", np.int16),
        ("votes", np.int16),
        ("length", np.int16),
        ("remaining_budget", np.int16),
        ("focuses", np.int16),
    ])
    codes = {None: 0, "fraudster_caught": 1, "innocent_caught": 2, "trickster_caught": 3}
    arr = np.empty(len(hist), dtype=dtype)
    for j, r in enumerate(hist):
        arr[j] = (
            r["episode"], codes[r["outcome"]], r["inv_rew"], r["inn_rew"],
            r["fraud_rew"], r["trick_rew"], r["observations"], r["accusations"],
            r["votes"], r["length"], r["remaining_budget"], r["focuses"],
        )
    np.save(path, arr, allow_pickle=False)


def _eval_shell(agent, rng):
    shell = QLearning(
        actions=list(agent.actions),
        alpha=agent.alpha,
        gamma=agent.gamma,
        epsilon=0.0,
        rng=rng,
    )
    shell.q = agent.q
    return shell

def evaluate_joint_rich(
    inv,
    mrk,
    soc,
    n_eps,
    seed,
    win_register=None,
    focus_cost=0,
    soc_shaping=False,
    oracle_targets=False,
    env_factory=None,
    disable_focus=False,
    fraud_mu=1.0, fraud_profit_scale=1.0, inv_rewards=None, step_cost=0.0,
):
    eval_seeds = np.random.SeedSequence(seed).spawn(8)
    rng = np.random.default_rng(eval_seeds[0])
    env = (
        env_factory(rng)
        if env_factory is not None
        else DecoyEnv(rng=rng, max_steps=20, budget=10, focus_cost=focus_cost, soc_shaping=soc_shaping, fraud_mu=fraud_mu, fraud_profit_scale=fraud_profit_scale, inv_rewards=inv_rewards, step_cost=step_cost)
    )
    inv = _eval_shell(inv, np.random.default_rng(eval_seeds[1]))
    mrk = {r: _eval_shell(mrk[r], np.random.default_rng(s)) for r, s in zip(Role, eval_seeds[2:5])}
    soc = {r: _eval_shell(soc[r], np.random.default_rng(s)) for r, s in zip(Role, eval_seeds[5:8])}

    if win_register is None:
        advisor = None
        predicted_side = None
        total_eps = n_eps
    else:
        advisor = win_register
        total_eps = max(win_register.episodes_seen, n_eps)
        predicted_side = win_register.should_commit(0, total_eps)

    def inv_pol(state, acts):
        if disable_focus:
            filtered = [a for a in acts if a[0] != InvAction.FOCUS]
            acts = filtered if filtered else acts
        return inv.act(state, epsilon=0.0, available_actions=acts)

    out_counts = Counter()
    inv_rews, inn_rews, frd_rews, trk_rews = [], [], [], []
    obs_c, acc_c, vot_c, foc_c, lengths, rem_b = [], [], [], [], [], []

    mrk_counts = {r: Counter() for r in Role}
    soc_kind_counts = {r: Counter() for r in Role}
    soc_self_def = {r: 0 for r in Role}
    soc_total = {r: 0 for r in Role}
    acc_target_roles = Counter()
    foc_target_roles = Counter()
    acc_followed_by_vote = 0
    total_acc_episodes = 0

    for ep_no in range(n_eps):
        trd_mk = mk_dual_q(
            mrk, soc, eps=0.0,
            trick_advisor=advisor,
            episode_no=0,
            total_episodes=total_eps,
            oracle_targets=oracle_targets,
        )
        inv_ep, trd_eps, outcome = run_multi(
            env, inv_pol, trd_mk,
            state_fn=env.inv_q_state,
            trd_state_fn=env.trd_q_state,
        )
        role_eps = get_eps(env, trd_eps)

        if win_register is not None:
            trick_ep = role_eps[Role.TRICKSTER]
            had_soc = any(isinstance(t.action, tuple) and isinstance(t.action[0], StatType) for t in trick_ep.transitions)
            t_rew = compute_trickster_reward(env, outcome, predicted_side, had_soc, win_register, include_confusion=False)
        else:
            t_rew = sum(t.reward for t in role_eps[Role.TRICKSTER].transitions if isinstance(t.action, TraderAction))

        row = mk_row(ep_no, env, inv_ep, trd_eps, outcome)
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
        rem_b.append(row["remaining_budget"])

        if row["accusations"] > 0:
            total_acc_episodes += 1
            if row["votes"] > 0:
                acc_followed_by_vote += 1

        for t in inv_ep.transitions:
            kind, target = t.action
            if kind == InvAction.ACCUSE:
                acc_target_roles[env.roles[target].name] += 1
            elif kind == InvAction.FOCUS:
                foc_target_roles[env.roles[target].name] += 1

        for i in TRADER_IDS:
            r = env.roles[i]
            for t in trd_eps[i].transitions:
                if isinstance(t.action, TraderAction):
                    mrk_counts[r][t.action.name] += 1
                elif isinstance(t.action, tuple) and isinstance(t.action[0], StatType):
                    st_kind, st_tgt = t.action
                    soc_kind_counts[r][st_kind.name] += 1
                    soc_total[r] += 1
                    if st_kind == StatType.DEFEND and st_tgt == i:
                        soc_self_def[r] += 1

    f_cnt = out_counts["fraudster_caught"]
    i_cnt = out_counts["innocent_caught"]
    t_cnt = out_counts["trickster_caught"]
    to_cnt = out_counts[None]
    decisive = f_cnt + i_cnt + t_cnt

    summary = {
        "n_eval_eps": int(n_eps),
        "mean_reward": float(np.mean(inv_rews)),
        "inn_rew": float(np.mean(inn_rews)),
        "fraud_rew": float(np.mean(frd_rews)),
        "trick_rew": float(np.mean(trk_rews)),
        "fraudster_catch_rate": f_cnt / n_eps,
        "innocent_catch_rate": i_cnt / n_eps,
        "trickster_catch_rate": t_cnt / n_eps,
        "timeout_rate": to_cnt / n_eps,
        "conditional_fraudster_rate": (f_cnt / decisive) if decisive > 0 else float("nan"),
        "mean_observations": float(np.mean(obs_c)),
        "mean_accusations": float(np.mean(acc_c)),
        "mean_votes": float(np.mean(vot_c)),
        "mean_focuses": float(np.mean(foc_c)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_remaining_budget": float(np.mean(rem_b)),
        "accuse_to_vote_rate": (acc_followed_by_vote / total_acc_episodes) if total_acc_episodes else 0.0,
        "inv_q_size": len(inv.q),
        "mrk_q_sizes": {r.name: len(mrk[r].q) for r in Role},
        "soc_q_sizes": {r.name: len(soc[r].q) for r in Role},
    }

    for r in Role:
        tot_m = sum(mrk_counts[r].values()) or 1
        for act in TraderAction:
            summary[f"mrk_{r.name}_{act.name}"] = mrk_counts[r][act.name] / tot_m
        tot_s = soc_total[r] or 1
        for st in StatType:
            summary[f"soc_{r.name}_{st.name}"] = soc_kind_counts[r][st.name] / tot_s
        summary[f"soc_{r.name}_SELF_DEFEND"] = soc_self_def[r] / tot_s

    tot_acc_t = sum(acc_target_roles.values()) or 1
    tot_foc_t = sum(foc_target_roles.values()) or 1
    for r in Role:
        summary[f"acc_target_{r.name}"] = acc_target_roles[r.name] / tot_acc_t
        summary[f"foc_target_{r.name}"] = foc_target_roles[r.name] / tot_foc_t

    return summary


T_CRIT_9 = 2.2621571627409915


def summarize_seeds(values):
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "t_hw": float("nan"), "iqm": float("nan")}
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    t_hw = float(T_CRIT_9 * sd / math.sqrt(n)) if n == 10 else float(1.96 * sd / math.sqrt(n))
    xs = np.sort(x)
    q = max(1, n // 4)
    iqm = float(np.mean(xs[q : n - q])) if n >= 4 else mean
    return {"n": n, "mean": mean, "sd": sd, "t_hw": t_hw, "iqm": iqm}

def bin_training_history(hist, bin_size=1000):
    rows = []
    n = len(hist)
    for start in range(0, n, bin_size):
        chunk = hist[start : start + bin_size]
        if not chunk:
            continue
        m = len(chunk)
        f_cnt = sum(1 for r in chunk if r["outcome"] == "fraudster_caught")
        i_cnt = sum(1 for r in chunk if r["outcome"] == "innocent_caught")
        t_cnt = sum(1 for r in chunk if r["outcome"] == "trickster_caught")
        to_cnt = sum(1 for r in chunk if r["outcome"] is None)
        dec = f_cnt + i_cnt + t_cnt
        rows.append({
            "bin_start": int(chunk[0]["episode"]),
            "bin_end": int(chunk[-1]["episode"] + 1),
            "n_eps": m,
            "inv_rew": float(np.mean([r["inv_rew"] for r in chunk])),
            "inn_rew": float(np.mean([r["inn_rew"] for r in chunk])),
            "fraud_rew": float(np.mean([r["fraud_rew"] for r in chunk])),
            "trick_rew": float(np.mean([r["trick_rew"] for r in chunk])),
            "fraudster_catch_rate": f_cnt / m,
            "innocent_catch_rate": i_cnt / m,
            "trickster_catch_rate": t_cnt / m,
            "timeout_rate": to_cnt / m,
            "conditional_fraudster_rate": (f_cnt / dec) if dec > 0 else float("nan"),
            "mean_observations": float(np.mean([r["observations"] for r in chunk])),
            "mean_accusations": float(np.mean([r["accusations"] for r in chunk])),
            "mean_votes": float(np.mean([r["votes"] for r in chunk])),
            "mean_focuses": float(np.mean([r["focuses"] for r in chunk])),
            "mean_length": float(np.mean([r["length"] for r in chunk])),
            "mean_remaining_budget": float(np.mean([r["remaining_budget"] for r in chunk])),
        })
    return rows


def js_divergence_bits(p, q, eps=1e-12):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > 0, p * np.log2((p + eps) / (m + eps)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log2((q + eps) / (m + eps)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def mutual_info_bits(joint_counts):
    c = np.asarray(joint_counts, dtype=float)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    pxy = c / tot
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    denom = px @ py
    mask = (pxy > 0) & (denom > 0)
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / denom[mask])))


def evaluate_info_and_pooling(
    inv,
    mrk,
    soc,
    n_eps,
    seed,
    win_register=None,
    focus_cost=0,
    soc_shaping=False,
    oracle_targets=False,
    env_factory=None,
    fraud_mu=1.0, fraud_profit_scale=1.0, inv_rewards=None, step_cost=0.0,
):
    eval_seeds = np.random.SeedSequence(seed).spawn(8)
    rng = np.random.default_rng(eval_seeds[0])
    env = (
        env_factory(rng)
        if env_factory is not None
        else DecoyEnv(rng=rng, max_steps=20, budget=10, focus_cost=focus_cost, soc_shaping=soc_shaping, fraud_mu=fraud_mu, fraud_profit_scale=fraud_profit_scale, inv_rewards=inv_rewards, step_cost=step_cost)
    )
    inv_s = _eval_shell(inv, np.random.default_rng(eval_seeds[1]))
    mrk_s = {r: _eval_shell(mrk[r], np.random.default_rng(s)) for r, s in zip(Role, eval_seeds[2:5])}
    soc_s = {r: _eval_shell(soc[r], np.random.default_rng(s)) for r, s in zip(Role, eval_seeds[5:8])}

    advisor = win_register
    total_eps = max(win_register.episodes_seen, n_eps) if win_register is not None else n_eps

    role_mrk_bin = np.zeros((3, 3), dtype=np.int64)
    role_mrk_act = np.zeros((3, 3), dtype=np.int64)
    role_soc_kind = np.zeros((3, 4), dtype=np.int64)
    role_soc_rel = np.zeros((3, 5), dtype=np.int64)

    def inv_pol(state, acts):
        return inv_s.act(state, epsilon=0.0, available_actions=acts)

    for _ in range(n_eps):
        trd_mk = mk_dual_q(
            mrk_s, soc_s, eps=0.0, trick_advisor=advisor,
            episode_no=0, total_episodes=total_eps, oracle_targets=oracle_targets,
        )
        _, trd_eps, _ = run_multi(
            env, inv_pol, trd_mk,
            state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
        )
        for i in TRADER_IDS:
            r_idx = env.roles[i].value
            for y_val in env.obs_hist[i]:
                role_mrk_bin[r_idx, env.disc_mrk(y_val) + 1] += 1
            for t in trd_eps[i].transitions:
                if isinstance(t.action, TraderAction):
                    role_mrk_act[r_idx, t.action.value] += 1
                elif isinstance(t.action, tuple) and isinstance(t.action[0], StatType):
                    kind, tgt = t.action
                    role_soc_kind[r_idx, kind.value] += 1
                    if kind == StatType.NEUTRAL:
                        rel_idx = 0
                    elif kind == StatType.DEFEND:
                        rel_idx = 1 if tgt == i else 2
                    elif kind == StatType.ACCUSE:
                        rel_idx = 3
                    else:
                        rel_idx = 4
                    role_soc_rel[r_idx, rel_idx] += 1

    return {
        "mi_role_market_bin_bits": mutual_info_bits(role_mrk_bin),
        "mi_role_market_act_bits": mutual_info_bits(role_mrk_act),
        "mi_role_soc_kind_bits": mutual_info_bits(role_soc_kind),
        "mi_role_soc_rel_bits": mutual_info_bits(role_soc_rel),
        "js_frd_vs_inn_mrk_bits": js_divergence_bits(role_mrk_act[1], role_mrk_act[0]),
        "js_frd_vs_inn_soc_kind_bits": js_divergence_bits(role_soc_kind[1], role_soc_kind[0]),
        "js_frd_vs_inn_soc_rel_bits": js_divergence_bits(role_soc_rel[1], role_soc_rel[0]),
        "js_trk_vs_inn_soc_rel_bits": js_divergence_bits(role_soc_rel[2], role_soc_rel[0]),
    }
