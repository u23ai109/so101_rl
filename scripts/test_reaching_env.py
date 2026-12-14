"""B1 reset, absolute setpoint, 11 mm speed ramp, reward and termination tests."""

import numpy as np
from gymnasium.utils.env_checker import check_env
from envs.reaching_env import (
    SO101ReachingEnv,
    SUCCESS_REWARD,
    STRICT_RADIUS,
    goal_min_radius,
    goal_radius,
    speed_scale,
    tolerance_radius,
    torque_weight,
    precision_penalty,
)


def home_action(env):
    return (env.arm_home - env.mid) / env.half_range


def main():
    np.testing.assert_allclose(
        [speed_scale(x) for x in (0, 0.01, 0.0105, 0.011, 0.02)], [0.025, 0.025, 0.5125, 1, 1]
    )

    # --- ADAPTIVE SPEED ---
    with SO101ReachingEnv(speed_mode="adaptive_11mm") as env:
        check_env(env, skip_render_check=True)
        for distance, rate in [(0.009, 0.01), (0.0105, 0.205), (0.02, 0.4)]:
            goal = env.fk.forward(env.arm_home) + [0, distance, 0]
            obs, _ = env.reset(seed=32, options={"goal": goal, "exact_home": True})
            assert obs.shape == (29,) and np.all(env.previous_step == 0)
            start = env.command.copy()
            _, reward, _, _, info = env.step(np.ones(5))
            np.testing.assert_allclose(env.command - start, rate * env.control_dt, atol=1e-10)
            np.testing.assert_allclose(
                info["reward_terms"]["precision"], precision_penalty(info["distance_m"])
            )
            np.testing.assert_allclose(reward, sum(info["reward_terms"].values()))

    # --- REACHING AND TERMINATION ---
    with SO101ReachingEnv() as env:
        check_env(env, skip_render_check=True)
        far = int(np.argmax(env.goal_distances))
        for seed in (0, 42):
            a, _ = env.reset(seed=seed)
            b, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(a, b)
            assert env.observation_space.contains(a)
        env.reset(seed=42, options={"goal_index": far})
        for action in (np.ones(5), -np.ones(5)):
            prev = env.command.copy()
            env.step(action)
            assert np.max(abs(env.command - prev)) <= 0.008 + 1e-12
            assert np.all(env.command >= env.low) and np.all(env.command <= env.high)
        print("PASS absolute targets, position and speed bounds, adaptive speed and reward")
        np.testing.assert_allclose(
            [torque_weight(x) for x in (0, 250000, 500000, 750000, 1000000)],
            [0.005, 0.005, 0.0125, 0.02, 0.02],
        )
        env.set_training_step(500000)
        env.reset(seed=42, options={"exact_home": True, "goal_index": far})
        _, _, _, _, info = env.step(home_action(env))
        np.testing.assert_allclose(info["torque_weight"], 0.0125)
        np.testing.assert_allclose(info["reward_terms"]["torque"], -0.0125 * info["torque_effort"])
        env.set_training_step(0)
        print("PASS Torque curriculum and substep effort term")

        # Home already within tolerance: verify exactly 0.5 s is required.
        env.reset(seed=42, options={"exact_home": True, "goal": env.fk.forward(env.arm_home)})
        for i in range(25):
            _, _, terminated, truncated, info = env.step(home_action(env))
            assert terminated == (i == 24) and not truncated
        assert info["is_success"] and info["strict_success"] and not info["collision"]
        assert info["reward_terms"]["success"] == SUCCESS_REWARD
        np.testing.assert_allclose(info["max_hold_seconds"], 0.5)
        np.testing.assert_allclose(info["hold_seconds"], 0.5)
        print("PASS Success after 250 consecutive 2 ms intervals / 25 control steps")

        # Known collision-free nontrivial target from Part A, via scripted commands, not RL.
        goal_q = np.deg2rad([0, 35, 50, -90, -90])
        env.reset(seed=42, options={"exact_home": True, "goal": env.fk.forward(goal_q)})
        n = int(np.ceil(np.max(np.abs(goal_q - env.arm_home)) / env.max_delta))
        for q_target in np.vstack(
            (np.linspace(env.arm_home, goal_q, n + 1)[1:], np.repeat(goal_q[None], 75, axis=0))
        ):
            a = (q_target - env.mid) / env.half_range
            _, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        assert info["is_success"], f"Scripted safe reach failed: {info}"
        print(
            f"PASS Scripted nontrivial reaching; time={info['simulation_time']:.3f}s, "
            f"final error={info['true_distance_m'] * 1000:.3f}mm"
        )

        # Deliberately move toward the known shoulder/table contact, no policy shield.
        env.reset(seed=42, options={"exact_home": True, "goal_index": far})
        for _ in range(250):
            a = home_action(env)
            a[env.fk.joint_names.index("shoulder_lift")] = 1.0
            _, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        assert terminated and info["collision"] and not info["is_success"], info
        assert any("table" in label for pair in info["contact_pairs"] for label in pair), info
        assert info["reward_terms"]["failure"] == -75.0 and info["peak_contact_force_N"] >= 0
        print(
            f"PASS Collision termination; time={info['simulation_time']:.3f}s, "
            f"pairs={info['contact_pairs']}, "
            f"peak force={info['peak_contact_force_N']:.4f}N"
        )

        env.max_steps = 3  # Test-only shortened horizon.
        env.reset(seed=42, options={"exact_home": True, "goal_index": far})
        for i in range(3):
            _, _, terminated, truncated, info = env.step(home_action(env))
            assert not terminated and truncated == (i == 2)
        assert info["termination_reason"] == "timeout"
        np.testing.assert_allclose(info["simulation_time"], 0.06)
        print("PASS Timeout is truncation, not failure termination")

    # --- GOAL AND TOLERANCE CURRICULA ---
    with SO101ReachingEnv(goal_curriculum=True, tolerance_curriculum=True) as env:
        for step, radius in [
            (0, 0.12),
            (100000, 0.20),
            (200000, 0.30),
            (350000, 0.45),
            (500000, 0.60),
            (650000, None),
        ]:
            env.set_training_step(step)
            assert goal_radius(step) == radius
            counts = {"restricted": 0, "full": 0}
            for seed in range(100):
                _, info = env.reset(seed=seed, options={"exact_home": True})
                assert info["success_radius_m"] == tolerance_radius(step)
                assert info["true_distance_m"] > info["success_radius_m"]
                mode = info["goal_sampling_mode"]
                counts[mode] += 1
                if mode == "restricted":
                    assert radius is not None
                    assert (
                        goal_min_radius(step) - 1e-12
                        <= env.goal_distances[info["goal_index"]]
                        <= radius + 1e-12
                    )
            if radius is None:
                assert counts["full"] == 100
            else:
                assert 0 < counts["full"] < 100 and 0 < counts["restricted"] < 100
                print(
                    f"Curriculum {step}: radius={radius} m, "
                    f"eligible points="
                    f"{len(env.curriculum_pools[(radius, goal_min_radius(step))][0])}, "
                    f"sampled modes={counts}"
                )
        print("PASS Goal curriculum bounds, mixed sampling, full-workspace transition")
        for step, radius in [
            (0, 0.04),
            (149999, 0.04),
            (150000, 0.03),
            (299999, 0.03),
            (300000, 0.02),
            (499999, 0.02),
            (500000, 0.015),
            (799999, 0.015),
            (800000, 0.01),
        ]:
            env.set_training_step(step)
            _, info = env.reset(seed=42, options={"exact_home": True})
            assert tolerance_radius(step) == info["success_radius_m"] == radius
        # A deliberate diagnostic goal is 20 mm from home, inside 40 mm but outside 10 mm.
        env.set_training_step(0)
        goal = env.fk.forward(env.arm_home) + np.array([0.0, 0.02, 0.0])
        env.reset(seed=42, options={"exact_home": True, "goal": goal})
        env.set_training_step(800000)  # Must not change this episode's tolerance.
        for i in range(25):
            _, _, term, trunc, info = env.step(home_action(env))
            assert term == (i == 24) and not trunc
            assert info["success_radius_m"] == 0.04
        assert info["is_success"] and not info["strict_success"]
        assert info["reward_terms"]["success"] == SUCCESS_REWARD
        _, info = env.reset(seed=42, options={"exact_home": True})
        assert info["success_radius_m"] == STRICT_RADIUS
        print(
            "PASS Tolerance schedule, reset-only freeze, nontrivial training starts "
            "and separate strict success"
        )

    # --- STRICT EVALUATION TOLERANCE ---
    with SO101ReachingEnv() as env:
        env.set_training_step(0)
        env.reset(
            seed=42,
            options={
                "exact_home": True,
                "goal": env.fk.forward(env.arm_home) + np.array([0.0, 0.02, 0.0]),
            },
        )
        for _ in range(25):
            _, _, term, trunc, info = env.step(home_action(env))
            assert not term and not trunc and info["success_radius_m"] == 0.01
            assert info["reward_terms"]["success"] == 0.0
        print("PASS Evaluation never relaxes 10 mm tolerance")
    print("PASS B1 tests")


if __name__ == "__main__":
    main()
