import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decoy.environment import (
    DecoyEnv,
    InvAction,
    Role,
    StatType,
    Statement,
    TraderAction,
    TRADER_IDS,
)


def expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}{args}")


def test_01_init_and_reset_invariants():
    expect_raises(ValueError, DecoyEnv, focus_cost=-1)

    env = DecoyEnv(rng=np.random.default_rng(7), max_steps=12, budget=8, focus_cost=1, soc_shaping=True)
    roles = env.reset()

    assert env.max_steps == 12
    assert env.budget == 8
    assert env.rem_budget == 8
    assert env.focus_cost == 1
    assert env.soc_shaping is True
    assert env.focus_charges == 2
    assert env.focus_target is None
    assert env.last_focus_target is None
    assert env.step_count == 0
    assert env.done is False
    assert env.accus is None
    assert env.acc_hist == []
    assert env.history == []

    assert set(roles.keys()) == set(TRADER_IDS)
    assert set(roles.values()) == set(Role)

    expected_x = {
    i: (env.fraud_mu if env.roles[i] == Role.FRAUDSTER else 0.0)
    for i in TRADER_IDS
    }
    assert env.x == expected_x
    for i in TRADER_IDS:
        assert env.ou[i].theta == 0.3
        assert env.ou[i].mu == expected_x[i]
        assert env.ou[i].sigma == 1.0
        assert env.ou[i].dt == 0.01
        assert env.obs_hist[i] == []
        assert env.inspections[i] == {"seen": False, "mean": 0.0, "trend": 0.0}


def test_02_step_ou_and_horizon():
    env = DecoyEnv(rng=np.random.default_rng(11), max_steps=3, budget=10)
    env.reset()
    norm_acts = {0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL}

    obs1, done1 = env.step(norm_acts)
    assert env.step_count == 1 and done1 is False
    assert len(env.obs_hist[0]) == 1
    assert obs1["market"] == env.pub_obs
    assert any(env.x[i] != 0.0 for i in TRADER_IDS)

    _, done2 = env.step(norm_acts)
    assert env.step_count == 2 and done2 is False

    _, done3 = env.step(norm_acts)
    assert env.step_count == 3 and done3 is True and env.done is True

    expect_raises(RuntimeError, env.step, norm_acts)


def test_03_observe_scaling_and_focus_noise_math():
    env = DecoyEnv(rng=np.random.default_rng(123))
    env.reset()
    N = 30_000

    env.x = {0: 2.0, 1: 2.0, 2: 2.0}
    for act, expected_mean in [
        (TraderAction.CONCEAL, 1.0),
        (TraderAction.NORMAL, 2.0),
        (TraderAction.SIGNAL, 3.0),
    ]:
        samples = np.array([env.observe(0, act, focused=False) for _ in range(N)])
        assert abs(samples.mean() - expected_mean) < 0.015, f"{act} mean={samples.mean()}"
        assert abs(samples.std() - 0.50) < 0.010, f"{act} unfocused std={samples.std()}"

    env.x = {0: 0.0, 1: 0.0, 2: 0.0}
    foc_samples = np.array([env.observe(0, TraderAction.NORMAL, focused=True) for _ in range(N)])
    assert abs(foc_samples.mean()) < 0.010
    assert abs(foc_samples.std() - 0.25) < 0.008

    expect_raises(ValueError, env.observe, 0, "INVALID")


def test_04_focus_state_visibility_and_costs():
    env0 = DecoyEnv(rng=np.random.default_rng(5), budget=10, focus_cost=0)
    env0.reset()
    acts = {0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL}

    obs0, _ = env0.step(acts)
    assert obs0["focus_target"] is None
    assert env0.inv_q_state(obs0)[-1] == -1
    assert env0.inv_state(obs0)[-1] == -1

    env0.inv_act((InvAction.FOCUS, 2))
    assert env0.rem_budget == 10
    assert env0.focus_charges == 1
    assert env0.focus_target == 2

    obs1, _ = env0.step(acts)
    assert obs1["focus_target"] == 2
    assert env0.inv_q_state(obs1)[-1] == 2
    assert env0.inv_state(obs1)[-1] == 2
    assert env0.focus_target is None

    obs2, _ = env0.step(acts)
    assert obs2["focus_target"] is None
    assert env0.inv_q_state(obs2)[-1] == -1

    env0.inv_act((InvAction.FOCUS, 0))
    assert env0.focus_charges == 0
    expect_raises(RuntimeError, env0.inv_act, (InvAction.FOCUS, 1))
    assert env0.focus_charges == 0 and env0.focus_target == 0

    env1 = DecoyEnv(rng=np.random.default_rng(5), budget=1, focus_cost=1)
    env1.reset()
    env1.step(acts)
    env1.inv_act((InvAction.FOCUS, 1))
    assert env1.rem_budget == 0 and env1.focus_charges == 1 and env1.focus_target == 1

    expect_raises(RuntimeError, env1.inv_act, (InvAction.FOCUS, 2))
    assert env1.rem_budget == 0 and env1.focus_charges == 1 and env1.focus_target == 1


def test_05_inv_observe_accuse_vote_and_rewards():
    env = DecoyEnv(rng=np.random.default_rng(19), budget=10)
    env.reset()
    acts = {0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL}

    expect_raises(RuntimeError, env.inv_observe, 0)
    expect_raises(RuntimeError, env.vote, 0)
    expect_raises(NotImplementedError, env.inv_act, (InvAction.STATEMENT, 0))

    for _ in range(6):
        env.step(acts)
    hist = env.inv_act((InvAction.OBSERVE, 1))
    assert len(hist) == 5
    assert env.rem_budget == 9
    assert env.inspections[1]["seen"] is True
    assert math.isclose(env.inspections[1]["mean"], float(np.mean(hist)), rel_tol=1e-12)
    assert math.isclose(env.inspections[1]["trend"], float(hist[-1] - hist[0]), rel_tol=1e-12)

    env.inv_act((InvAction.ACCUSE, 2))
    assert env.accus == 2 and env.acc_hist == [2] and env.rem_budget == 8
    expect_raises(ValueError, env.inv_act, (InvAction.VOTE, 1))

    outcome = env.inv_act((InvAction.VOTE, 2))
    assert env.done is True and env.rem_budget == 7
    expected_outcome = {
        Role.FRAUDSTER: "fraudster_caught",
        Role.INNOCENT: "innocent_caught",
        Role.TRICKSTER: "trickster_caught",
    }[env.roles[2]]
    assert outcome == expected_outcome

    assert env.inv_reward("fraudster_caught") == 10
    assert env.inv_reward("innocent_caught") == -10
    assert env.inv_reward("trickster_caught") == -3
    assert env.inv_reward(None) == -1
    expect_raises(ValueError, env.inv_reward, "bogus")


def test_06_discretization_and_state_shapes():
    env = DecoyEnv(rng=np.random.default_rng(31))
    env.reset()

    assert env.disc_mrk(-1.0) == -1
    assert env.disc_mrk(-0.4001) == -1
    assert env.disc_mrk(-0.4) == 0
    assert env.disc_mrk(0.0) == 0
    assert env.disc_mrk(0.4) == 0
    assert env.disc_mrk(0.4001) == 1
    assert env.disc_mrk(1.0) == 1

    assert env.disc_prof(0.0) == 0
    assert env.disc_prof(0.2499) == 0
    assert env.disc_prof(0.25) == 1
    assert env.disc_prof(0.5999) == 1
    assert env.disc_prof(0.6) == 2

    obs, _ = env.step({0: TraderAction.NORMAL, 1: TraderAction.NORMAL, 2: TraderAction.NORMAL})
    assert len(env.inv_state(obs)) == 32
    assert len(env.inv_q_state(obs)) == 15
    for i in TRADER_IDS:
        assert len(env.trd_state(i)) == 15
        assert len(env.trd_q_state(i)) == 6
        assert len(env.soc_state(i)) == 7


def test_07_social_space_do_soc_profiles_and_soc_reac():
    env = DecoyEnv(rng=np.random.default_rng(42), soc_shaping=False)
    env.reset()

    for tid in TRADER_IDS:
        space = env.soc_space(tid)
        assert len(space) == 8
        assert len(set(space)) == 8
        assert (StatType.NEUTRAL, None) in space
        assert (StatType.DEFEND, tid) in space
        assert (StatType.ACCUSE, tid) not in space
        assert (StatType.SUPPORT, tid) not in space

        st = env.do_soc(tid, (StatType.DEFEND, tid))
        assert st == Statement(speaker=tid, kind=StatType.DEFEND, target=tid)

        expect_raises(ValueError, env.do_soc, tid, (StatType.ACCUSE, tid))
        expect_raises(ValueError, env.do_soc, tid, (StatType.SUPPORT, tid))
        expect_raises(ValueError, env.do_soc, tid, (StatType.NEUTRAL, tid))

    env.reset()
    env.do_soc(0, (StatType.DEFEND, 0))
    env.do_soc(0, (StatType.ACCUSE, 1))
    env.do_soc(0, (StatType.SUPPORT, 2))
    prof = env.get_prof(0)
    assert math.isclose(prof["defen"], 1 / 3)
    assert math.isclose(prof["acc_rate"], 1 / 3)
    assert math.isclose(prof["supp_rt"], 1 / 3)
    assert math.isclose(prof["target_sw_rt"], 2 / 2)

    env.reset()
    expect_raises(RuntimeError, env.soc_reac)
    env.accuse(1)
    expect_raises(ValueError, env.soc_reac, -0.1)
    expect_raises(ValueError, env.soc_reac, 1.1)

    expected_kind = {
        Role.INNOCENT: StatType.DEFEND,
        Role.FRAUDSTER: StatType.ACCUSE,
        Role.TRICKSTER: StatType.SUPPORT,
    }[env.roles[1]]
    det = [env.soc_reac(noise_prob=0.0).kind for _ in range(30)]
    assert all(k == expected_kind for k in det)

    noisy = [env.soc_reac(noise_prob=0.5).kind for _ in range(200)]
    assert len(set(noisy)) >= 3


def test_08_soc_rew_and_trd_rew_tables():
    env0 = DecoyEnv(rng=np.random.default_rng(1), soc_shaping=False)
    env0.reset()
    for tid in TRADER_IDS:
        for act in env0.soc_space(tid):
            st = env0.do_soc(tid, act)
            assert env0.soc_rew(tid, st) == 0.0

    env1 = DecoyEnv(rng=np.random.default_rng(1), soc_shaping=True)
    env1.reset()
    role_to_id = {r: i for i, r in env1.roles.items()}
    inn, frd, trk = role_to_id[Role.INNOCENT], role_to_id[Role.FRAUDSTER], role_to_id[Role.TRICKSTER]
    other_inn = env1.soc_targets(inn)[0]
    other_frd = env1.soc_targets(frd)[0]
    other_trk = env1.soc_targets(trk)[0]

    assert env1.soc_rew(inn, Statement(inn, StatType.NEUTRAL, None)) == 0.0
    assert env1.soc_rew(inn, Statement(inn, StatType.DEFEND, inn)) == 1.0
    assert env1.soc_rew(inn, Statement(inn, StatType.ACCUSE, other_inn)) == 0.0
    assert env1.soc_rew(inn, Statement(inn, StatType.DEFEND, other_inn)) == -1.0
    assert env1.soc_rew(inn, Statement(inn, StatType.SUPPORT, other_inn)) == -1.0

    assert env1.soc_rew(frd, Statement(frd, StatType.NEUTRAL, None)) == 0.0
    assert env1.soc_rew(frd, Statement(frd, StatType.DEFEND, frd)) == 1.0
    assert env1.soc_rew(frd, Statement(frd, StatType.ACCUSE, other_frd)) == 1.0
    assert env1.soc_rew(frd, Statement(frd, StatType.DEFEND, other_frd)) == 0.0
    assert env1.soc_rew(frd, Statement(frd, StatType.SUPPORT, other_frd)) == 0.0

    assert env1.soc_rew(trk, Statement(trk, StatType.NEUTRAL, None)) == 0.0
    assert env1.soc_rew(trk, Statement(trk, StatType.DEFEND, trk)) == 0.0
    assert env1.soc_rew(trk, Statement(trk, StatType.ACCUSE, other_trk)) == 1.0
    assert env1.soc_rew(trk, Statement(trk, StatType.SUPPORT, other_trk)) == 1.0

    expected_trd = {
        Role.INNOCENT:  {"fraudster_caught": 5, "innocent_caught": -10, "trickster_caught": 1, None: 0},
        Role.FRAUDSTER: {"fraudster_caught": -10, "innocent_caught": 10, "trickster_caught": 2, None: 1},
        Role.TRICKSTER: {"fraudster_caught": -3, "innocent_caught": 5, "trickster_caught": -10, None: 1},
    }
    for r, table in expected_trd.items():
        tid = role_to_id[r]
        for out, val in table.items():
            assert env1.trd_rew(tid, out) == val
    expect_raises(ValueError, env1.trd_rew, 0, "bogus")


def test_09_determinism_same_seed():
    acts = {0: TraderAction.NORMAL, 1: TraderAction.CONCEAL, 2: TraderAction.SIGNAL}
    e1 = DecoyEnv(rng=np.random.default_rng(2026), focus_cost=1)
    e2 = DecoyEnv(rng=np.random.default_rng(2026), focus_cost=1)
    assert e1.reset() == e2.reset()
    for step in range(5):
        o1, d1 = e1.step(acts)
        o2, d2 = e2.step(acts)
        assert d1 == d2
        assert o1["market"] == o2["market"]
        assert e1.inv_q_state(o1) == e2.inv_q_state(o2)
        if step == 1:
            e1.inv_act((InvAction.FOCUS, 1))
            e2.inv_act((InvAction.FOCUS, 1))
        if step == 2:
            e1.inv_act((InvAction.ACCUSE, 2))
            e2.inv_act((InvAction.ACCUSE, 2))
            s1 = e1.soc_reac(noise_prob=0.3)
            s2 = e2.soc_reac(noise_prob=0.3)
            assert s1 == s2


def main():
    tests = [
        test_01_init_and_reset_invariants,
        test_02_step_ou_and_horizon,
        test_03_observe_scaling_and_focus_noise_math,
        test_04_focus_state_visibility_and_costs,
        test_05_inv_observe_accuse_vote_and_rewards,
        test_06_discretization_and_state_shapes,
        test_07_social_space_do_soc_profiles_and_soc_reac,
        test_08_soc_rew_and_trd_rew_tables,
        test_09_determinism_same_seed,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} environment audit checks PASSED.")


if __name__ == "__main__":
    main()
