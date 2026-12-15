# Project time log

## Approximate personal hours

| Area | Personal time | Main activities |
|---|---:|---|
| Part A · Simulation | 1–2 h | Environment setup, joint sweeps, contact checks, forward kinematics and workspace validation. |
| Part B · Reaching and robust tracking | 6–8 h | Reward and controller design, PPO experiments, target paths and servo effects. |
| Part C · Evaluation and robustness | 5–6 h | Three-seed comparisons, held-out evaluation, controlled ablation and failure analysis. |
| Documentation and packaging | 1–2 h | Report, README, demonstrations, reproduction commands and final package checks. |
| **Total** | **13–18 h** | |

These are personal estimates, excluding unattended training and evaluation.

## Personal work by project day

Day 0 was 9 December 2026. Days 1 and 3 each covered two phases. Personal effort is reported by day. The machine runtimes below are separate.

| Project days | December 2026 | Main focus | Work completed |
|---|---|---|---|
| Days 0–1 | 9–10 | Part A · Simulation | Set up the tabletop scene and Gymnasium interface, swept the joints, investigated elbow contact, verified forward kinematics and sampled the workspace. |
| Days 1–3 | 10–12 | B1 · Reaching | Trained reaching policies, compared action and speed settings across three seeds, analysed missed goals and prepared the reaching video. |
| Days 3–4 | 12–13 | B2 · Robust tracking | Built moving paths, transferred PPO to tracking, tested servo disturbances, examined jitter and acceleration limits, and prepared the tracking video. |
| Days 5–6 | 14–15 | Documentation and final checks | Completed the matched domain randomization comparison, prepared the four-page report, updated the videos and inference commands, and checked the repository. |

## Recorded machine time

These are selected wall-clock measurements. Some jobs ran concurrently. They exclude earlier experimental runs and cannot be added together to estimate personal working hours.

| Job | Recorded time |
|---|---:|
| B1, seeds 7 / 42 / 123 | About 38 / 27 / 39 min |
| B2 nominal and randomized stages, seeds 7 / 123 | About 9.5 / 13.5 min |
| Original 9,984-episode evaluation | About 41 min |
| B2 controls, seeds 7 / 42 / 123 | 101 / 109 / 133 s |
| Additional 2,400 control episodes plus randomized spot checks | About 12 min |

The [B1 compute notes](docs/B1.md#compute-log) describe the timing method. The [B2 seed directories](results/b2/multiseed/) contain the available training times in `config.json`. The original seed 42 tracking run used a different logging layout.
