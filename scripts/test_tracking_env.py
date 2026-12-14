"""B2 phase transitions, reference alignment, motion limits and transfer checks."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.tracking_env import TrackingEnv, paths, APPROACH_STEPS, LOOPS, DT


def main():
    sets = [paths(split) for split in ("train", "dev", "comparison")]
    centers = [tuple(spec.center) for split in sets for spec in split]
    assert len(set(centers)) == len(centers) == 856
    for split in sets:
        for spec in split:
            p, v = spec.cycle()
            np.testing.assert_allclose(p[0], p[-1], atol=1e-12)
            np.testing.assert_allclose(v[0], v[-1], atol=1e-12)
            np.testing.assert_allclose((p[2:] - p[:-2]) / (2 * DT), v[1:-1], atol=0.0001)
    print("PASS disjoint centres, closed paths and analytical velocities")

    with TrackingEnv("comparison") as env:
        check_env(env, skip_render_check=True)
        distances = [
            np.linalg.norm(s.cycle()[0][0] - env.fk.forward(env.arm_home)) for s in env.paths
        ]
        far, near = int(np.argmax(distances)), int(np.argmin(distances))
        obs, info = env.reset(options=dict(path_index=far, exact_home=True))
        stationary = obs[24:29].copy()
        assert not info["tracking"] and np.all(obs[-3:] == 0)
        tip = info["ee_position"]
        for i in range(APPROACH_STEPS):
            obs, _, term, trunc, info = env.step(stationary)
            assert not term and not trunc and not info["tracking"] and not info["approach_ok"]
            np.testing.assert_allclose(info["goal"], env.points[0])
        assert env.tracking
        for step in range(1, env.duration + 1):
            obs, reward, term, trunc, info = env.step(stationary)
            assert info["tracking"] and info["tracking_step"] == step
            assert term == (step == env.duration) and not trunc
            ref = env.points[step % env.trajectory.steps]
            np.testing.assert_allclose(info["goal"], ref)
            np.testing.assert_allclose(obs[13:16] * 0.5, ref, atol=1e-7)
            np.testing.assert_allclose(
                info["true_distance_m"], np.linalg.norm(info["ee_position"] - ref)
            )
            np.testing.assert_allclose(obs[-3:] * 0.1, info["target_velocity"], atol=1e-7)
            assert np.isclose(reward, sum(info["reward_terms"].values()))
        assert info["termination_reason"] == "complete"
        assert np.isclose(info["simulation_time"], 5 + LOOPS * env.trajectory.period)
        print("PASS missed approach, clock and error alignment through three loops")

        obs, info = env.reset(options=dict(path_index=near, exact_home=True))
        assert info["tracking"] and info["approach_ok"]
        assert info["true_distance_m"] < 0.02
        assert np.linalg.norm(obs[-3:]) > 0
        assert np.allclose(env._reference_tcp(), tip)
        print("PASS immediate approach and velocity observation")

        obs, _ = env.reset(seed=78, options={"path_index": far})
        for _ in range(300):
            _, _, term, _, info = env.step(np.array([0, 1, 0, 0, 0], np.float32))
            if term:
                break
        assert term and info["collision"] and info["termination_reason"] == "collision"
        print("PASS collision termination")


if __name__ == "__main__":
    main()
