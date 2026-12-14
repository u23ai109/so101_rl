# Part A · SO-101 simulation

## Reproduction

From the project root, install the pinned dependencies in a Python 3.10
environment, then run the environment checks and tabletop joint sweep.

```sh
python -m pip install -r requirements.txt
python -m scripts.test_env
python scripts/sanity_check.py --output results/sanity/joint_sweep.csv
```

The saved evidence is in [the environment validation output](../results/sanity/part_a_env_validation.txt),
[the full-range sweep summary](../results/sanity/sweep_modified.txt), and
[the full-range sweep CSV](../results/sanity/sweep_modified.csv).
The sweep records the end-effector position and quaternion, actual and commanded
angles, contact pairs and distances, and actuator saturation for each sample.
A fresh run of the full-range tabletop sweep reproduced the saved CSV byte for byte.

## Why MuJoCo

MuJoCo runs the upstream Menagerie model on the development CPU without a model conversion step. Direct access to actuator force, contact pairs and site positions made it possible to distinguish a blocked joint from a position command that the servo had yet to reach. The [independent kinematics check](../results/kinematics/fk_validation.txt) validated the fingertip calculation against MuJoCo. The [workspace audit](../results/workspace/workspace_summary.json) records the train and evaluation sampling seeds and rejection counts.

## Simulation and Gymnasium interface

- MuJoCo runs the control loop on CPU with the existing
  [Menagerie SO-101 MJCF](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/robotstudio_so101).
  The tabletop scene uses 500 Hz physics and 50 Hz control (10 physics steps per action).
- The six position actuators retain the model ranges and the upstream STS3215
  proportional and velocity gains (998.22 and 2.731). The model uses unit
  transmission ratios and a ±2.94 N·m torque limit, consistent with the published
  12 V variant's 30 kgf·cm stall torque. This is a peak-capability approximation.
  The 7.4 V variant has a lower published stall torque, and the model has no
  measured continuous-duty, latency, or backlash calibration.
  [SO-101 hardware variants](https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts) ·
  [Servo specifications](https://docs.waveshare.com/ST3215_Servo)
- `envs.base_env.SO101Env` accepts six normalized absolute position commands
  in actuator order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist
  roll, gripper. The 15 observations contain joint positions in radians,
  joint velocities in radians per second, and the world-frame TCP in metres.
  Reset samples up to ±0.01 rad about home using the Gymnasium seed, with
  a fallback to the validated contact-free home pose.
- The base environment returns a zero reward and truncates at 250 actions
  (5 simulated seconds). It reports contact pairs and the minimum signed
  contact distance across each control interval. Task rewards, target sampling,
  and policy behavior around collisions belong to Part B.
- In the diagnostic restricted sweeps, 0.2 rad/s gave zero sampled
  saturation across all six joints. Rates of 0.4 and 0.8 rad/s showed
  saturation in some joints. These are results for the tested command ramps.
  The base environment continues to accept the full absolute command range.

## Collision audit · 10 December 2026

The [visual and collision views](../results/sanity/part_a_collision_audit.png)
show the fixed base on the z = 0 tabletop and the red TCP marker at the fixed
jaw fingertip. The compiled TCP position equals the centre of its named tip
collider, `fixed_jaw_sph_tip1`. The table uses a box. The moving arm uses
primitive colliders and three dedicated convex collision meshes at the jaws.
The decorative mesh group has contact masks disabled. The base is fixed to
the world and has no contact surface, so interactions with the base are
outside this scene's validated scope. [MuJoCo collision geometry](https://mujoco.readthedocs.io/en/3.6.0/computation.html)

| Test | Result |
| --- | --- |
| Full-range tabletop sweeps from home | Table contact blocked the positive shoulder lift and elbow trajectories, which settled at 37.66° and 48.93° respectively. |
| Robot-only elbow sweep with other joints at home targets | First recorded self-contact at 84.79° actual, between `shoulder/7` and `gripper/fixed_jaw_box1`. The elbow peaked at 84.93° against a 96.83° command. |
| Coordinated tabletop motion | Reached 35.03° shoulder lift and 50.01° elbow flexion with zero contacts in 225 control steps. |
| Alternate wrist pose near the endpoint | Reached 90.02° actual elbow flexion with zero contacts in 224 control steps, with shoulder lift near −33° and wrist flex near −30°. |
| Approximate setpoint replay from the recording | A 96.83° elbow command settled at 90.80° actual. `shoulder/7` and `lower_arm/16` contacted on 63 of 237 control steps. The recording supplied the approximate actuator commands. This replay used a seeded start and its own ramp. |

In a static tabletop check at zero pan and gripper angle, 90° was the highest
sampled elbow angle with a clear configuration. No clear pose was found at
95° or 96.83° across the tested shoulder and wrist settings. The grid used
shoulder lift of −75°, −50°, −33°, −20°, 0°, 20°, 35°, 50°, and 75°, wrist
flex of −95°, −60°, −30°, 0°, 30°, 60°, and 95°, and wrist roll of −90°, 0°,
and 90°. This samples the workspace and leaves intervening angles and other
poses open. The visual comparison supports retaining the checked colliders
for simulation, with clearance and contact angles treated as model-specific.

**Change and rollback status.** This pass added the Gymnasium wrapper, pinned
dependencies, validation script, and evidence. No MJCF, actuator tuning,
contact filter, or joint-range edit was required. The earlier 30° shoulder
and 40° elbow caps remain available through the diagnostic sweep's
`--restricted` option. They are absent from the environment. No rollback
was required. Codex assisted with the environment implementation, validation,
and this audit record.
