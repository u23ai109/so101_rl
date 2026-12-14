import mujoco
import numpy as np
import csv
from itertools import product

model = mujoco.MjModel.from_xml_path("assets/so101/so101_rl.xml")
data = mujoco.MjData(model)

joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

joint_ids = {
    name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names
}
qpos_ids = {name: model.jnt_qposadr[jid] for name, jid in joint_ids.items()}

# --- ELBOW AND NEIGHBORING JOINT ANGLES ---
elbow_max = np.rad2deg(model.jnt_range[joint_ids["elbow_flex"], 1])
elbow_angles = np.linspace(0, elbow_max, int(np.ceil(elbow_max / 0.5)) + 1)

shoulder_angles = [-45, 0, 45]
wrist_flex_angles = [-60, -30, 0, 30, 60]
wrist_roll_angles = [-90, 0, 90]


def set_angle(name, angle):
    data.qpos[qpos_ids[name]] = np.deg2rad(angle)


def geom_label(gid):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid])
    return f"{body}/{name or gid}"


def get_contacts():
    pairs = set()

    for c in data.contact[: data.ncon]:
        pairs.add(f"{geom_label(c.geom1)} <-> {geom_label(c.geom2)}")

    return " | ".join(sorted(pairs))


# --- CONTACT SWEEP ---
total = 0
valid_at_max = 0
collision_free_sweeps = 0

with open("results/sanity/elbow_collision_audit.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "shoulder_lift_deg",
            "wrist_flex_deg",
            "wrist_roll_deg",
            "first_contact_deg",
            "first_contact_pairs",
            "collision_at_max",
            "max_contact_pairs",
        ]
    )

    for shoulder, wrist_flex, wrist_roll in product(
        shoulder_angles, wrist_flex_angles, wrist_roll_angles
    ):
        mujoco.mj_resetData(model, data)

        set_angle("shoulder_lift", shoulder)
        set_angle("wrist_flex", wrist_flex)
        set_angle("wrist_roll", wrist_roll)

        first_contact = None
        first_pairs = ""

        for elbow in elbow_angles:
            set_angle("elbow_flex", elbow)
            mujoco.mj_forward(model, data)

            if data.ncon > 0 and first_contact is None:
                first_contact = elbow
                first_pairs = get_contacts()

        collision_at_max = data.ncon > 0
        max_pairs = get_contacts()

        total += 1
        valid_at_max += int(not collision_at_max)
        collision_free_sweeps += int(first_contact is None)

        writer.writerow(
            [
                shoulder,
                wrist_flex,
                wrist_roll,
                first_contact,
                first_pairs,
                collision_at_max,
                max_pairs,
            ]
        )

        print(
            f"Shoulder={shoulder:3}°, Wrist flex={wrist_flex:3}°, "
            f"Wrist roll={wrist_roll:3}° "
            f"| First contact={first_contact} | Max collision={collision_at_max}"
        )

print("\n========== SUMMARY ==========")
print("Configurations tested:", total)
print("Collision-free at maximum elbow angle:", valid_at_max)
print("Collision-free throughout sampled elbow sweep:", collision_free_sweeps)
