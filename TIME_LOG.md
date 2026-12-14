# Project time log

## Work by date

| Date in December 2026 | Work completed |
|---|---|
| 9–10 | Inspected the Menagerie arm, prepared the tabletop scene and Gymnasium API, swept the joints, investigated elbow contact, checked forward kinematics and sampled the workspace. |
| 10–12 | Trained reaching policies, tested alternative action and speed settings, compared three seeds, analysed missed goals and prepared the B1 video. |
| 12–13 | Built moving paths, transferred PPO to tracking, tested servo delay, backlash and PD variation, examined jitter and produced the B2 video. |
| 13–14 | Tested the acceleration limiter, consolidated the evaluation commands, cleaned the repository and checked reproducibility. |
| 14 | Trained the three matched controls, analysed the paired tracking results and prepared the report. |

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
