"""Regression checks on the actual actuator inputs and resulting simulated motion."""

import numpy as np
from envs.servo_tracking_env import ServoEffects, ServoTrackingEnv
from envs.tracking_env import TrackingEnv


def main():
    options = {"path_index": 108}
    seed = 920108
    with ServoTrackingEnv() as sim, TrackingEnv("comparison") as ref:
        a, _ = sim.reset(seed=seed, options=options)
        b, _ = ref.reset(seed=seed, options=options)
        np.testing.assert_array_equal(a, b)
        for step in range(80):
            action = np.full(5, 0.035 * np.sin(step * 0.1))
            a, r, *_ = sim.step(action)
            b, s, *_ = ref.step(action)
            np.testing.assert_array_equal(a, b)
            assert r == s
        print("PASS zero effects reproduce nominal observations and rewards")

        # --- COMMAND DELAY ---
        for n in (1, 2, 3):
            sim.effects = ServoEffects(delay_steps=n)
            sim.reset(seed=seed, options=options)
            sent = [sim.command.copy()] * n
            for _ in range(n + 6):
                obs, *_ = sim.step(np.full(5, 0.1))
                sent.append(sim.command.copy())
                np.testing.assert_array_equal(sim.data.ctrl[sim.arm_ids], sent.pop(0))
                np.testing.assert_allclose(
                    obs[24:29], (sim.command - sim.mid) / sim.half_range, atol=1e-7
                )
        print("PASS delayed actuator inputs and undelayed command observation")

        # --- BACKLASH ---
        sim.effects = ServoEffects(backlash_deg=0.5)
        sim.reset(seed=seed, options=options)
        start = sim.command.copy()
        # At each reversal the output stays put through the one-degree free play.
        for offset, expected in [(0.4, 0), (1, 0.5), (0.6, 0.5), (0, 0.5), (-0.3, 0.2), (-1, -0.5)]:
            actual = sim._servo_target(start + np.deg2rad(offset))
            np.testing.assert_allclose(actual, start + np.deg2rad(expected), atol=1e-12)
        print("PASS backlash and reversals")

        # --- PD GAIN VARIATION ---
        sim.effects = ServoEffects(2, 0.5, 0.2)
        init, _ = sim.reset(seed=seed, options=options)
        factors = sim.gain_factors.copy()
        assert np.all((factors >= 0.8) & (factors <= 1.2))
        assert np.std(factors) > 0.01
        ids = sim.arm_ids
        kp = sim.model.actuator_gainprm[ids, 0]
        np.testing.assert_allclose(kp, sim.nominal_kp * factors[0])
        np.testing.assert_allclose(-sim.model.actuator_biasprm[ids, 1], kp)
        np.testing.assert_allclose(-sim.model.actuator_biasprm[ids, 2], sim.nominal_kd * factors[1])
        for _ in range(10):
            sim.step(np.full(5, 0.1))
        reset, _ = sim.reset(seed=seed, options=options)
        np.testing.assert_array_equal(init, reset)
        np.testing.assert_array_equal(sim.gain_factors, factors)
        np.testing.assert_array_equal(sim.command, sim.effective)
        assert len(sim.delay) == 2 and all(np.array_equal(c, sim.command) for c in sim.delay)
        sim.effects = ServoEffects()
        sim.reset(seed=seed, options=options)
        np.testing.assert_array_equal(sim.model.actuator_gainprm, ref.model.actuator_gainprm)
        np.testing.assert_array_equal(sim.model.actuator_biasprm, ref.model.actuator_biasprm)
        print("PASS PD factors, reproducible reset and gain restoration")


if __name__ == "__main__":
    main()
