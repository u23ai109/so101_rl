"""Seed, effect lifetime, actuator and observation tests for B2.3."""

import numpy as np
from scripts.train_b2_dr import RandomizedTracking, GRID, DEV, make_env
from envs.tracking_env import TrackingEnv


def check_control():
    # The branches must see the same initial poses, paths and penalty.
    with make_env(True, False) as control, make_env(True, True) as randomized:
        a, b = control.unwrapped, randomized.unwrapped
        assert a.velocity_penalty and b.velocity_penalty
        assert not a.randomize and b.randomize
        matched = 0
        for i in range(64):
            seed = 900138 if i == 0 else None
            left, info = control.reset(seed=seed)
            right, _ = randomized.reset(seed=seed)
            assert info["domain_id"] == 0 and a.effects == GRID[0]
            assert a.index == b.index and not a.delay and a.half_width == 0
            np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(a.gain_factors, np.ones_like(a.gain_factors))

            # When DR draws nominal servos, an identical command sequence must agree exactly.
            if b.effects == GRID[0]:
                matched += 1
                for value in (0.6, -0.4, 0.1):
                    action = np.full(5, value)
                    x = control.step(action)
                    y = randomized.step(action)
                    np.testing.assert_array_equal(x[0], y[0])
                    assert x[1:4] == y[1:4] and x[4]["reward_terms"] == y[4]["reward_terms"]
        assert 0 < matched < 64
    print("PASS nominal control, paired resets and identical reward under identical dynamics")


def main():
    check_control()
    assert len(set(GRID)) == 16 and all(e.gain_fraction == 0 for e in (*GRID, *DEV.values()))
    with RandomizedTracking() as sim, TrackingEnv("train") as base:
        seen = []
        for n in range(200):
            seed = 900138 if n == 0 else None
            obs, info = sim.reset(seed=seed)
            ref, _ = base.reset(seed=seed)
            seen.append(info["domain_id"])

            np.testing.assert_array_equal(obs, ref)
            assert sim.index == base.index
            np.testing.assert_array_equal(sim.model.actuator_gainprm, base.model.actuator_gainprm)
            np.testing.assert_array_equal(sim.model.actuator_biasprm, base.model.actuator_biasprm)

            e = GRID[seen[-1]]
            assert sim.effects == e and len(sim.delay) == e.delay_steps
            for _ in range(4):
                sim.step(np.zeros(5))
                assert sim.effects == e and len(sim.delay) == e.delay_steps

        assert set(seen) == set(range(16))
        replay = [sim.reset(seed=900138 if i == 0 else None)[1]["domain_id"] for i in range(200)]
        assert seen == replay
        print(
            "PASS all 16 pairs sampled, seeded replay, fixed per episode, "
            "unchanged PD gains, paths and observations"
        )


if __name__ == "__main__":
    main()
