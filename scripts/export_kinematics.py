import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "assets/so101/scene_rl.xml"
OUTPUT_PATH = ROOT / "assets/so101/kinematics.json"

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

base_id = model.site("baseframe").id
tip_id = model.site("ee_tip").id

base_position = data.site_xpos[base_id].copy()
base_rotation = data.site_xmat[base_id].reshape(3, 3).copy()

joint_parameters = []

for name in JOINT_NAMES:
    jid = model.joint(name).id
    qpos_id = model.jnt_qposadr[jid]

    assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE

    # Express joint geometry in the robot base frame
    axis = base_rotation.T @ data.xaxis[jid]
    anchor = base_rotation.T @ (data.xanchor[jid] - base_position)

    joint_parameters.append(
        {
            "name": name,
            "axis": axis.tolist(),
            "anchor": anchor.tolist(),
            "reference": float(model.qpos0[qpos_id]),
            "limits": model.jnt_range[jid].tolist(),
        }
    )

tcp_reference = base_rotation.T @ (data.site_xpos[tip_id] - base_position)

parameters = {
    "source_model": "assets/so101/scene_rl.xml",
    "reference_frame": "baseframe",
    "tcp_site": "ee_tip",
    "joints": joint_parameters,
    "tcp_reference": tcp_reference.tolist(),
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(parameters, f, indent=4)

print("\n========== KINEMATIC PARAMETERS ==========")

for joint in joint_parameters:
    print("\nJoint:", joint["name"])
    print("Axis:", np.round(joint["axis"], 8))
    print("Anchor (m):", np.round(joint["anchor"], 8))
    print("Reference angle:", joint["reference"])
    print("Limits (deg):", np.rad2deg(joint["limits"]))

print("\nReference TCP (base frame):", tcp_reference)
print("Reference TCP (world frame):", data.site_xpos[tip_id])
print("\nParameters exported to:", OUTPUT_PATH)
