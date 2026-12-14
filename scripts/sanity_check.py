import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="assets/so101/scene_rl.xml")
parser.add_argument("--output", default="results/sanity/joint_sweep.csv")
parser.add_argument("--speed", type=float, default=0.8)
parser.add_argument("--restricted", action="store_true")
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(args.model)
data = mujoco.MjData(model)

CONTROL_DT = 0.02
FRAME_SKIP = round(CONTROL_DT / model.opt.timestep)
SWEEP_SPEED = args.speed  # rad/s

assert np.isclose(FRAME_SKIP * model.opt.timestep, CONTROL_DT)

# Use our TCP in the modified model, or the original site
ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

if ee_id == -1:
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

joint_ids = model.actuator_trnid[:, 0]
qpos_ids = model.jnt_qposadr[joint_ids]

# Candidate home configuration
home = np.zeros(model.nu)

# Intersection of actuator and joint limits
lower = np.maximum(model.actuator_ctrlrange[:, 0], model.jnt_range[joint_ids, 0])
upper = np.minimum(model.actuator_ctrlrange[:, 1], model.jnt_range[joint_ids, 1])

if args.restricted:
    restricted_limits = {"shoulder_lift": 30.0, "elbow_flex": 40.0}

    for name, limit in restricted_limits.items():
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        upper[actuator_id] = min(upper[actuator_id], np.deg2rad(limit))

home = np.clip(home, lower, upper)

Path(args.output).parent.mkdir(parents=True, exist_ok=True)


def geom_label(geom_id):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id])
    return f"{body}/{name or geom_id}"


def advance():
    for _ in range(FRAME_SKIP):
        mujoco.mj_step(model, data)

    mujoco.mj_forward(model, data)

    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        raise RuntimeError("Non-finite simulation state detected")


def reset_home():
    mujoco.mj_resetData(model, data)
    data.qpos[qpos_ids] = home
    data.ctrl[:] = home
    mujoco.mj_forward(model, data)

    for _ in range(50):
        advance()


# --- JOINT SWEEP AND CONTACT LOG ---
with open(args.output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(
        [
            "joint",
            "phase",
            "time_s",
            "target_deg",
            "actual_deg",
            "error_deg",
            "actuator_force",
            "saturated",
            "ee_x",
            "ee_y",
            "ee_z",
            "ee_qw",
            "ee_qx",
            "ee_qy",
            "ee_qz",
            "contacts",
            "min_contact_distance_m",
            "contact_pairs",
        ]
    )

    for i in range(model.nu):
        reset_home()

        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)

        print(f"\nTesting {name}")
        print("Initial contacts:", data.ncon)

        errors = []
        contact_steps = 0
        saturated_steps = 0

        for phase, destination in [("minimum", lower[i]), ("maximum", upper[i]), ("home", home[i])]:
            start = float(data.ctrl[i])
            n_steps = max(1, int(np.ceil(abs(destination - start) / (SWEEP_SPEED * CONTROL_DT))))

            ramp = np.linspace(start, destination, n_steps + 1)[1:]

            # Hold the endpoint for 1 second
            commands = np.concatenate([ramp, np.full(50, destination)])

            for command in commands:
                data.ctrl[i] = command
                advance()

                actual = data.qpos[qpos_ids[i]]
                error = abs(np.rad2deg(command - actual))
                force = data.actuator_force[i]

                saturated = abs(force) >= 0.99 * max(abs(model.actuator_forcerange[i]))

                pos = data.site_xpos[ee_id].copy()

                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, data.site_xmat[ee_id])

                pairs = []
                distances = []

                for c in data.contact[: data.ncon]:
                    pairs.append(f"{geom_label(c.geom1)} <-> {geom_label(c.geom2)}")
                    distances.append(c.dist)

                errors.append(error)
                contact_steps += int(data.ncon > 0)
                saturated_steps += int(saturated)

                writer.writerow(
                    [
                        name,
                        phase,
                        data.time,
                        np.rad2deg(command),
                        np.rad2deg(actual),
                        error,
                        force,
                        int(saturated),
                        *pos,
                        *quat,
                        data.ncon,
                        min(distances) if distances else "",
                        " | ".join(pairs),
                    ]
                )

            print(
                f"  {phase}: target={np.rad2deg(destination):.2f}°, "
                f"actual={np.rad2deg(actual):.2f}°, endpoint error={error:.3f}°"
            )

        print(f"  Mean tracking error: {np.mean(errors):.4f}°")
        print(f"  Maximum tracking error: {np.max(errors):.4f}°")
        print(f"  Contact steps: {contact_steps}/{len(errors)}")
        print(f"  Torque saturation: {100 * saturated_steps / len(errors):.2f}%")

print(f"\nJoint sweep saved to {args.output}")
