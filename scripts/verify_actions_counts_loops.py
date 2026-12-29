import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decoy.environment import DecoyEnv, InvAction, Role, StatType, TraderAction, TRADER_IDS
from decoy.multi_runner import run_multi
from decoy.q_learning import QLearning
from decoy.runner import available_inv_actions
from decoy.training import inv_action_space, mk_dual_q, trd_space
from decoy.win_register import WinRegister
from experiments_new._common import SOCIAL_ACTIONS


def verify_all_actions_mechanically():
    rng = np.random.default_rng(2026)
    env = DecoyEnv(rng=rng, max_steps=20, budget=10, focus_cost=0, soc_shaping=False)
    env.reset()
    norm = {0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL}

    obs0, done0 = env.step(norm)
    assert not done0 and env.step_count == 1
    acts0 = available_inv_actions(env)
    assert len(acts0) == 9
    assert all(a[0] != InvAction.VOTE for a in acts0)

    env.inv_act((InvAction.OBSERVE, 1))
    assert env.rem_budget == 9 and env.inspections[1]["seen"] is True
    obs1, _ = env.step(norm)
    s1 = env.inv_q_state(obs1)
    assert s1[4] == 1
    assert s1[1] == 0 and s1[7] == 0

    env.inv_act((InvAction.FOCUS, 2))
    assert env.rem_budget == 9 and env.focus_charges == 1 and env.focus_target == 2
    obs2, _ = env.step(norm)
    assert env.inv_q_state(obs2)[-1] == 2 and env.inv_q_state(obs2)[-2] == 1
    obs3, _ = env.step(norm)
    assert env.inv_q_state(obs3)[-1] == -1

    env.inv_act((InvAction.ACCUSE, 0))
    assert env.rem_budget == 8 and env.accus == 0
    acts_after_acc = available_inv_actions(env)
    votes = [a for a in acts_after_acc if a[0] == InvAction.VOTE]
    assert votes == [(InvAction.VOTE, 0)] and len(acts_after_acc) == 10

    space0 = env.soc_space(0)
    assert len(space0) == 8
    for act in space0:
        st = env.do_soc(0, act)
        assert st.speaker == 0 and st.kind == act[0] and st.target == act[1]
        assert env.soc_rew(0, st) == 0.0
    for illegal in [(StatType.ACCUSE, 0), (StatType.SUPPORT, 0), (StatType.NEUTRAL, 1)]:
        try:
            env.do_soc(0, illegal)
            raise AssertionError(f"Illegal social action allowed: {illegal}")
        except ValueError:
            pass

    out = env.inv_act((InvAction.VOTE, 0))
    assert env.done is True and env.rem_budget == 7
    expected = {
        Role.FRAUDSTER: "fraudster_caught",
        Role.INNOCENT: "innocent_caught",
        Role.TRICKSTER: "trickster_caught",
    }[env.roles[0]]
    assert out == expected

    env_m = DecoyEnv(rng=np.random.default_rng(77))
    env_m.reset()
    env_m.x = {0: 4.0, 1: 4.0, 2: 4.0}
    for act, target_mean in [(TraderAction.CONCEAL, 2.0), (TraderAction.NORMAL, 4.0), (TraderAction.SIGNAL, 6.0)]:
        vals = np.array([env_m.observe(0, act, focused=False) for _ in range(15_000)])
        assert abs(vals.mean() - target_mean) < 0.02
    print("[PASS] All 12 Investigator, 3 Trader-market, and 8 legal Trader-social actions behave as specified.")


def verify_counts_and_loops(focus_cost=0, n_eps=500):
    rng = np.random.default_rng(100 + focus_cost)
    env = DecoyEnv(rng=rng, max_steps=20, budget=10, focus_cost=focus_cost, soc_shaping=False)
    inv = QLearning(inv_action_space(), epsilon=0.5, rng=np.random.default_rng(1))
    mrk = {r: QLearning(trd_space(), epsilon=0.5, rng=np.random.default_rng(10 + i)) for i, r in enumerate(Role)}
    soc = {r: QLearning(SOCIAL_ACTIONS, epsilon=0.5, rng=np.random.default_rng(20 + i)) for i, r in enumerate(Role)}
    reg = WinRegister(min_episodes=50, min_probability=0.55, min_expected_margin=5.0)

    role_perm_counts = Counter()
    inv_act_kinds = Counter()
    mrk_act_counts = Counter()
    soc_act_kinds = Counter()
    outcomes = Counter()
    lengths = []

    for ep in range(n_eps):
        trd_mk = mk_dual_q(mrk, soc, eps=0.5, trick_advisor=reg, episode_no=ep, total_episodes=n_eps, oracle_targets=False)
        inv_ep, trd_eps, outcome = run_multi(
            env,
            lambda s, acts: inv.act(s, available_actions=acts),
            trd_mk,
            state_fn=env.inv_q_state,
            trd_state_fn=env.trd_q_state,
        )
        reg.record(outcome)

        role_perm_counts[tuple(env.roles[i].name for i in TRADER_IDS)] += 1
        outcomes[outcome] += 1

        kinds = [t.action[0] for t in inv_ep.transitions]
        n_obs = kinds.count(InvAction.OBSERVE)
        n_foc = kinds.count(InvAction.FOCUS)
        n_acc = kinds.count(InvAction.ACCUSE)
        n_vot = kinds.count(InvAction.VOTE)
        for k in kinds:
            inv_act_kinds[k.name] += 1

        assert n_obs + n_foc + n_acc + n_vot == len(inv_ep)
        spent_budget = n_obs + n_acc + n_vot + focus_cost * n_foc
        assert spent_budget == env.budget - env.rem_budget, f"Budget leak: {spent_budget} != {env.budget - env.rem_budget}"
        assert 0 <= env.rem_budget <= env.budget
        assert 0 <= n_foc <= 2 and env.focus_charges == 2 - n_foc
        assert n_vot in (0, 1)
        assert (n_vot == 1) == (outcome is not None)
        max_len = 12 if focus_cost == 0 else 10
        assert 2 <= len(inv_ep) <= max_len
        lengths.append(len(inv_ep))

        assert inv_ep.transitions[-1].done is True
        assert inv_ep.transitions[-1].next_observation is None
        assert inv_ep.transitions[-1].next_actions == ()
        assert all(not t.done and t.next_observation is not None and len(t.next_actions) > 0 for t in inv_ep.transitions[:-1])
        assert sum(t.reward for t in inv_ep.transitions) == env.inv_reward(outcome)

        total_soc_ts = 0
        for i in TRADER_IDS:
            mrk_ts = [t for t in trd_eps[i].transitions if isinstance(t.action, TraderAction)]
            soc_ts = [t for t in trd_eps[i].transitions if isinstance(t.action, tuple)]
            total_soc_ts += len(soc_ts)

            assert len(mrk_ts) == len(inv_ep) == env.step_count
            assert mrk_ts[-1].done is True and mrk_ts[-1].next_observation is None
            assert all(not t.done and t.next_observation is not None and len(t.next_actions) == 3 for t in mrk_ts[:-1])
            mrk_ts[-1].reward == env.trd_rew(i, outcome) + env.mrk_step_rew(i, mrk_ts[-1].action)

            expected_mrk_dim = 7 if env.roles[i] == Role.TRICKSTER else 6
            expected_soc_dim = 8 if env.roles[i] == Role.TRICKSTER else 7
            assert all(len(t.observation) == expected_mrk_dim for t in mrk_ts)

            for t in mrk_ts:
                mrk_act_counts[t.action.name] += 1

            if soc_ts:
                assert soc_ts[-1].done is True and soc_ts[-1].next_observation is None
                assert soc_ts[-1].reward == env.trd_rew(i, outcome)
                assert all(not t.done and t.next_observation is not None and len(t.next_actions) == 8 for t in soc_ts[:-1])
                assert all(len(t.observation) == expected_soc_dim for t in soc_ts)
                for t in soc_ts:
                    soc_act_kinds[t.action[0].name] += 1

        assert total_soc_ts == n_acc == len(env.history), f"Social mismatch: {total_soc_ts} vs {n_acc} vs {len(env.history)}"

    assert len(role_perm_counts) == 6, f"Missing role permutations: {role_perm_counts}"
    assert set(inv_act_kinds.keys()) == {"OBSERVE", "FOCUS", "ACCUSE", "VOTE"}
    assert set(mrk_act_counts.keys()) == {"NORMAL", "CONCEAL", "SIGNAL"}
    assert set(soc_act_kinds.keys()) == {"NEUTRAL", "DEFEND", "ACCUSE", "SUPPORT"}
    print(f"[PASS] focus_cost={focus_cost} ({n_eps} eps): 0 conservation errors | "
          f"len=[{min(lengths)}, {max(lengths)}] mean={np.mean(lengths):.2f} | "
          f"role_perms={len(role_perm_counts)}/6 | outcomes={dict(outcomes)}")


if __name__ == "__main__":
    verify_all_actions_mechanically()
    verify_counts_and_loops(focus_cost=0, n_eps=500)
    verify_counts_and_loops(focus_cost=1, n_eps=500)
    print("\nALL COUNT, LOOP, AND ACTION INVARIANTS VERIFIED.")
