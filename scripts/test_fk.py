import csv
from pathlib import Path

import mujoco
import numpy as np

from envs.kinematics import SO101Kinematics

ROOT = Path(__file__).resolve().parents[1]

model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/so101/scene_rl.xml"))
data = mujoco.MjData(model)

fk = SO101Kinematics()

rng = np.random.default_rng(42)

joint_ids = np.array([model.joint(name).id for name in fk.joint_names])
qpos_ids = model.jnt_qposadr[joint_ids]

base_id = model.site("baseframe").id
tip_id = model.site("ee_tip").id

gripper_id = model.joint("gripper").id
gripper_qpos_id = model.jnt_qposadr[gripper_id]

NUM_SAMPLES = 1000
ERROR_TOLERANCE = 1e-5  # 0.01 mm


def reference_fk(q, gripper_angle=0.0):
    mujoco.mj_resetData(model, data)

    data.qpos[qpos_ids] = q
    data.qpos[gripper_qpos_id] = gripper_angle

    mujoco.mj_kinematics(model, data)

    base_position = data.site_xpos[base_id]
    base_rotation = data.site_xmat[base_id].reshape(3, 3)

    return base_rotation.T @ (data.site_xpos[tip_id] - base_position)


# Test 1: Known configurations
print("\n========== KNOWN CONFIGURATIONS ==========")

known_poses = [[0, 0, 0, 0, 0], [0, 35, 50, -90, -90], [0, -33, 90, -30, 0], [45, -30, 20, -45, 45]]

for pose in known_poses:
    q = np.deg2rad(pose)

    predicted = fk.forward(q)
    reference = reference_fk(q)

    error = np.linalg.norm(predicted - reference)

    print("\nJoint angles (deg):", pose)
    print("Independent FK:", predicted)
    print("MuJoCo reference:", reference)
    print(f"Error: {error * 1000:.10f} mm")

    assert error < ERROR_TOLERANCE


# Test 2: Randomized configurations
print("\n========== RANDOMIZED FK TEST ==========")

errors = []

output_dir = ROOT / "results/kinematics"
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "fk_validation.csv", "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(
        [
            *fk.joint_names,
            "gripper_angle",
            "fk_x",
            "fk_y",
            "fk_z",
            "reference_x",
            "reference_y",
            "reference_z",
            "error_mm",
        ]
    )

    for _ in range(NUM_SAMPLES):
        q = rng.uniform(fk.limits[:, 0], fk.limits[:, 1])

        gripper_angle = rng.uniform(*model.jnt_range[gripper_id])

        predicted = fk.forward(q)
        reference = reference_fk(q, gripper_angle)

        error = np.linalg.norm(predicted - reference)

        errors.append(error)

        writer.writerow([*q, gripper_angle, *predicted, *reference, error * 1000])

errors = np.array(errors)

print("Samples:", NUM_SAMPLES)
print(f"Mean error: {np.mean(errors) * 1000:.10f} mm")
print(f"RMSE: {np.sqrt(np.mean(errors**2)) * 1000:.10f} mm")
print(f"Maximum error: {np.max(errors) * 1000:.10f} mm")
print(f"Tolerance: {ERROR_TOLERANCE * 1000} mm")

assert np.max(errors) < ERROR_TOLERANCE

print("\n[PASS] Independent forward kinematics validation")
print("[PASS] Fixed-jaw TCP independent of gripper opening")
