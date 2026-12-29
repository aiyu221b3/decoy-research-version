import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decoy.environment import DecoyEnv, InvAction, Role, StatType, TraderAction, TRADER_IDS
from decoy.q_learning import QLearning
from decoy.monte_carlo import MonteCarlo
from decoy.runner import available_inv_actions, run_investigator_episode
from decoy.multi_runner import run_multi
from decoy.multi_training import tr_multi, ev_multi
from decoy.training import inv_action_space, trd_space, mk_dual_q
from decoy.win_register import WinRegister


SOCIAL_ACTIONS = [
    (StatType.NEUTRAL, None),
    (StatType.DEFEND, 0), (StatType.DEFEND, 1), (StatType.DEFEND, 2),
    (StatType.ACCUSE, 0), (StatType.ACCUSE, 1), (StatType.ACCUSE, 2),
    (StatType.SUPPORT, 0), (StatType.SUPPORT, 1), (StatType.SUPPORT, 2),
]


def test_01_read_only_greedy_act():
    ql = QLearning(inv_action_space(), epsilon=0.0, rng=np.random.default_rng(0))
    mc = MonteCarlo(inv_action_space(), rng=np.random.default_rng(0))
    _ = ql.act(("unseen",), epsilon=0.0)
    _ = mc.act(("unseen",), epsilon=0.0)
    assert len(ql.q) == 0 and len(mc.q) == 0


def test_02_runner_focus_cost_and_stochastic_soc():
    env = DecoyEnv(rng=np.random.default_rng(3), budget=1, focus_cost=1)
    env.reset()
    env.step({0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL})
    assert any(a[0] == InvAction.FOCUS for a in available_inv_actions(env))
    env.inv_act((InvAction.FOCUS, 0))
    assert env.rem_budget == 0
    assert available_inv_actions(env) == []

    env2 = DecoyEnv(rng=np.random.default_rng(4), budget=10)
    ep, out = run_investigator_episode(
        env2,
        lambda s, acts: acts[0],
        state_fn=env2.inv_q_state,
        soc_noise_prob=0.3,
    )
    assert len(ep) > 0


def test_03_option_a_only_accused_speaks_and_chaining():
    env = DecoyEnv(rng=np.random.default_rng(17), budget=10)
    mrk = {r: QLearning(trd_space(), rng=np.random.default_rng(i)) for i, r in enumerate(Role)}
    soc = {r: QLearning(SOCIAL_ACTIONS, rng=np.random.default_rng(10 + i)) for i, r in enumerate(Role)}

    plan = [(InvAction.ACCUSE, 0), (InvAction.ACCUSE, 0), (InvAction.VOTE, 0)]
    k = {"i": 0}
    def pol(s, acts):
        a = plan[k["i"]]
        k["i"] += 1
        return a

    _, trd_eps, outcome = run_multi(
        env, pol, mk_dual_q(mrk, soc, eps=0.0),
        state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
    )
    assert len(env.history) == 2
    assert all(st.speaker == 0 for st in env.history)

    soc0 = [t for t in trd_eps[0].transitions if isinstance(t.action, tuple)]
    soc1 = [t for t in trd_eps[1].transitions if isinstance(t.action, tuple)]
    soc2 = [t for t in trd_eps[2].transitions if isinstance(t.action, tuple)]
    assert len(soc0) == 2 and len(soc1) == 0 and len(soc2) == 0
    assert soc0[0].done is False and soc0[0].next_observation is not None and soc0[0].reward == 0.0
    assert soc0[1].done is True and soc0[1].next_observation is None
    assert math.isclose(soc0[1].reward, env.trd_rew(0, outcome))


def test_04_final_budget_accuse_flushes_social_transition():
    env = DecoyEnv(rng=np.random.default_rng(29), budget=1)
    mrk = {r: QLearning(trd_space(), rng=np.random.default_rng(i)) for i, r in enumerate(Role)}
    soc = {r: QLearning(SOCIAL_ACTIONS, rng=np.random.default_rng(10 + i)) for i, r in enumerate(Role)}

    _, trd_eps, outcome = run_multi(
        env, lambda s, acts: (InvAction.ACCUSE, 1), mk_dual_q(mrk, soc, eps=0.0),
        state_fn=env.inv_q_state, trd_state_fn=env.trd_q_state,
    )
    assert outcome is None
    soc1 = [t for t in trd_eps[1].transitions if isinstance(t.action, tuple)]
    assert len(soc1) == 1 and soc1[0].done is True
    assert math.isclose(soc1[0].reward, env.trd_rew(1, None))


def test_05_no_double_counting_in_mk_row_and_both_trickster_tables_learn():
    inv, mrk, soc, hist, summ, reg = tr_multi(
        n_eps=300, seed=71, use_win_register=True, oracle_targets=False
    )
    inn_vals = {round(row["inn_rew"], 6) for row in hist}
    assert inn_vals.issubset({-10.0, 0.0, 1.0, 5.0}), f"Double-counted inn_rew: {inn_vals}"

    frd_vals = {round(row["fraud_rew"], 6) for row in hist}
    assert all(-10.0 <= v <= 18.4 for v in frd_vals), f"Out-of-range fraud_rew: {frd_vals}"

    _, _, _, hist_noprofit, _, _ = tr_multi(
        n_eps=150, seed=71, use_win_register=True, oracle_targets=False, fraud_profit_scale=0.0
    )
    frd_np = {round(row["fraud_rew"], 6) for row in hist_noprofit}
    assert frd_np.issubset({-10.0, 1.0, 2.0, 10.0}), f"Double-counted fraud_rew: {frd_np}"

    trick_soc = soc[Role.TRICKSTER]
    assert len(trick_soc.q) > 0
    assert max(float(np.max(np.abs(v))) for v in trick_soc.q.values()) > 0.0


def test_06_win_register_off_and_oracle_targets_off_ablations():
    _, _, _, hist_off, _, _ = tr_multi(
        n_eps=200, seed=74, use_win_register=False
    )
    trk_vals = {round(row["trick_rew"], 6) for row in hist_off}
    assert trk_vals.issubset({-10.0, -3.0, 1.0, 5.0}), f"Unexpected trick_rew with WinReg OFF: {trk_vals}"

    env = DecoyEnv(rng=np.random.default_rng(10))
    env.reset()
    mrk = {r: QLearning(trd_space(), rng=np.random.default_rng(i)) for i, r in enumerate(Role)}
    soc = {r: QLearning(SOCIAL_ACTIONS, rng=np.random.default_rng(10 + i)) for i, r in enumerate(Role)}
    reg = WinRegister(min_episodes=1, min_probability=0.55, min_expected_margin=1.0)
    for _ in range(10):
        reg.record("fraudster_caught")
    agents = mk_dual_q(mrk, soc, eps=0.0, trick_advisor=reg, episode_no=0, total_episodes=100, oracle_targets=False)(env)
    trick_id = next(i for i in TRADER_IDS if env.roles[i] == Role.TRICKSTER)
    trick_agent = agents[trick_id]
    assert trick_agent.faction_targets == {}
    act = trick_agent.soc_act(env.soc_state(trick_id), env.soc_space(trick_id))
    assert trick_agent.side == "investigator"
    assert act in env.soc_space(trick_id)


def test_07_ev_multi_strict_freeze_and_stationary_commitment():
    inv, mrk, soc, _, _, reg = tr_multi(n_eps=250, seed=77, use_win_register=True)
    for _ in range(2500):
        reg.record("fraudster_caught")

    inv_n = len(inv.q)
    mrk_n = {r: len(a.q) for r, a in mrk.items()}
    soc_n = {r: len(a.q) for r, a in soc.items()}
    seen_before = reg.episodes_seen
    dec_before = reg.decisive_episodes

    hist, summ = ev_multi(inv, mrk, soc=soc, n_eps=50, seed=999, win_register=reg)

    assert len(inv.q) == inv_n
    assert {r: len(a.q) for r, a in mrk.items()} == mrk_n
    assert {r: len(a.q) for r, a in soc.items()} == soc_n
    assert reg.episodes_seen == seen_before
    assert reg.decisive_episodes == dec_before

    s = summ["fraudster_catch_rate"] + summ["innocent_catch_rate"] + summ["trickster_catch_rate"] + summ["timeout_rate"]
    assert math.isclose(s, 1.0, abs_tol=1e-12)


def main():
    tests = [
        test_01_read_only_greedy_act,
        test_02_runner_focus_cost_and_stochastic_soc,
        test_03_option_a_only_accused_speaks_and_chaining,
        test_04_final_budget_accuse_flushes_social_transition,
        test_05_no_double_counting_in_mk_row_and_both_trickster_tables_learn,
        test_06_win_register_off_and_oracle_targets_off_ablations,
        test_07_ev_multi_strict_freeze_and_stationary_commitment,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} full-pipeline audit checks PASSED.")


if __name__ == "__main__":
    main()
