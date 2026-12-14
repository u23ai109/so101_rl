"""Test the command velocity reward in the real randomized simulation."""

import numpy as np
from scripts.train_b2_dr import make_env


def main():
    with make_env(True) as new, make_env(False) as old:
        sim = new.unwrapped
        for seed in (900138, 900139, 900140, 900141):
            a, _ = new.reset(seed=seed)
            b, _ = old.reset(seed=seed)
            np.testing.assert_array_equal(a, b)
            assert sim.effects == old.unwrapped.effects
            old_rate = np.zeros(5)
            old_action = np.zeros(5)
            for index, sign in enumerate((1.0, 1.0, -1.0, -1.0, 0.0, 1.0, -1.0)):
                command = sim.command.copy()
                action = np.full(5, sign) if sign else (command - sim.mid) / sim.half_range
                a, r, t, u, info = new.step(action)
                b, s, v, w, prior = old.step(action)
                assert (t, u) == (v, w)
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(sim.data.ctrl, old.unwrapped.data.ctrl)
                rate = (sim.command - command) / sim.control_dt
                cost = -0.05 * np.mean(((rate - old_rate) / 0.4) ** 2)
                orig = -0.05 * np.mean((action - old_action) ** 2)
                np.testing.assert_allclose(info["reward_terms"]["smoothness"], cost, atol=1e-12)
                np.testing.assert_allclose(prior["reward_terms"]["smoothness"], orig, atol=1e-12)
                np.testing.assert_allclose(r - s, cost - orig, atol=1e-12)
                np.testing.assert_allclose(
                    cost, (-0.05, 0, -0.20, 0, -0.05, -0.05, -0.20)[index], atol=1e-12
                )
                old_rate, old_action = rate, action
    print("PASS start, steady motion, stop, reversal and reset. Only smoothness changed.")


if __name__ == "__main__":
    main()
