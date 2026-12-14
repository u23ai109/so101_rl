"""Run from the project root with python -m scripts.test_env."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.base_env import SO101Env


def action_for(env, targets):
    return 2 * (targets - env.ctrl_low) / (env.ctrl_high - env.ctrl_low) - 1


def replay(env, degrees):
    """Ramp all setpoints together at up to 0.45 rad/s, then hold for 1 s."""
    env.reset(seed=42)
    start = env.data.ctrl.copy()
    goal = np.clip(np.deg2rad(degrees), env.ctrl_low, env.ctrl_high)
    steps = int(np.ceil(np.max(np.abs(goal - start)) / (0.45 * env.control_dt)))
    hold_steps = round(1 / env.control_dt)
    commands = np.concatenate(
        (np.linspace(start, goal, steps + 1)[1:], np.repeat(goal[None], hold_steps, axis=0))
    )
    assert len(commands) < env.max_steps
    contact_steps = 0
    pairs = set()
    for target in commands:
        _, _, _, _, info = env.step(action_for(env, target))
        contact_steps += int(info["collision"])
        pairs.update(info["contact_pairs"])
    actual = np.rad2deg(env.data.qpos[env.qpos_ids])
    print(f"Target {degrees} deg, actual {actual.round(2).tolist()} deg")
    print(f"  Contacts on {contact_steps}/{len(commands)} control steps: {sorted(pairs)}")
    return actual, contact_steps, pairs


def main():
    with SO101Env() as env:
        check_env(env, skip_render_check=True)
        print("PASS Gymnasium API")

        obs, info = env.reset(seed=42)
        repeated, _ = env.reset(seed=42)
        different, _ = env.reset(seed=43)
        np.testing.assert_array_equal(obs, repeated)
        assert not np.array_equal(obs, different)
        assert info["simulation_time"] == 0.0 and not info["collision"]
        assert obs.shape == (15,) and env.action_space.shape == (6,)
        print("PASS Seeded reset and observation/action spaces")

        np.testing.assert_allclose([env.physics_dt, env.control_dt], [0.002, 0.02])
        assert env.frame_skip == 10
        assert np.all(env.model.actuator_forcelimited)
        np.testing.assert_allclose(env.model.actuator_forcerange, np.tile([-2.94, 2.94], (6, 1)))
        for action, expected in [(-1.0, env.ctrl_low), (1.0, env.ctrl_high)]:
            env.reset(seed=42)
            env.step(np.full(6, action))
            np.testing.assert_allclose(env.data.ctrl, expected)
        print("PASS 500 Hz physics, 50 Hz control, full actuator range, torque limits")

        env.reset(seed=42)
        home_action = action_for(env, env.home)
        for step in range(1, env.max_steps + 1):
            obs, reward, terminated, truncated, info = env.step(home_action)
            assert env.observation_space.contains(obs) and np.isfinite(obs).all()
            assert reward == 0.0 and not terminated
            assert truncated == (step == env.max_steps)
            assert not info["collision"]
        np.testing.assert_allclose(info["simulation_time"], 5.0)
        np.testing.assert_allclose(env.data.qpos[env.qpos_ids], env.home, atol=0.002)
        print("PASS Contact-free home hold and truncation at 250 steps / 5 seconds")

        for pose in ([0, 35, 50, -90, -90, 0], [0, -33, 90, -30, 0, 0]):
            actual, count, _ = replay(env, pose)
            assert count == 0
            np.testing.assert_allclose(actual, pose, atol=0.1)
        actual, count, pairs = replay(env, [1.1, -33, 96.83, -95, -91.67, -9.9998])
        assert count > 0 and ("shoulder/7", "lower_arm/16") in pairs
        assert actual[2] < 95
        print("PASS Configuration-dependent clearance and collision reporting")


if __name__ == "__main__":
    main()
