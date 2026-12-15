# Reproduce the SO-101 evaluation

Use Python 3.10. Run these commands from the project root in a dedicated environment. The first command installs the pinned dependencies once.

```sh
python -m pip install -r requirements.txt
python eval.py
```

The second command loads the twelve frozen checkpoints and runs deterministic PPO inference on CPU. There is no training or graphics dependency for evaluation beyond the supplied MuJoCo environment. Default parallelism is six workers. The process writes to `results/evaluation` and leaves the training checkpoints untouched.

| Option | Purpose |
|---|---|
| `python eval.py --smoke` | Run one case per group in a separate folder. The 54 cases check the installation and model inputs. They produce no headline scores. |
| `python eval.py --task ablation` | Replay only the two matched B2 branches over 4,800 episodes. Add `--smoke` for 24 installation checks. |
| `python eval.py --fresh` | Ignore the saved episode cache and rerun every simulation. |
| `python eval.py --workers 2` | Use fewer CPU workers. |
| `python eval.py --task b1` or `python eval.py --task b2` | Recompute just one task. |

Rerunning the same command resumes complete groups when their file hashes, input hashes, task scope and runtime fingerprint match. An interrupted group reruns in full. Changing between a single task and the complete suite changes the fingerprint. Run one evaluation at a time per project copy. A new run regenerates the respective reports. The saved `episodes/*_inputs.json` records model and dataset hashes, package versions and platform. Different CPU libraries may produce small numerical differences that accumulate in closed loop.

## What the command evaluates

**B1 reaching** uses the original best V4 weights for each seed. Both speed settings use identical actors. The fixed cap and adaptive cap are evaluated on the same 500 targets and reset seeds per model. The 1,500 paired trials yield 3,000 episodes. Success requires 0.5 s continuously within 10 mm. First entry time is conditional on entry. See `results/evaluation/b1/summary.csv`, `metrics.csv` and `paired.csv`.

**B2 tracking** evaluates three checkpoints per seed. `before` is the selected nominal checkpoint trained with an action-change cost. Both `control` and `final` start from it and run another 202,752 PPO transitions with the same commanded-velocity cost. The control trains with nominal servos. The final branch randomizes command latency and backlash. Compare **final minus control** to estimate the effect of that joint intervention. Comparing final with before also includes the new cost and additional optimization.

All tests use the same paths, reset seeds and simulation timing for a given case. Each path begins with a stationary approach of at most five seconds. Three loops run at 50 Hz regardless of a missed start. The primary error is the mean 3D tip distance to the moving target, first averaged within each completed episode, then equally across paths. Failures, approach misses and time within tolerance are reported separately. Percentages within tolerance divide by all planned tracking ticks. For every summary, ± denotes one sample standard deviation across three training seed means.

| Combined condition | Delay | Backlash half-width | Independent Kp and Kd ranges |
|---|---:|---:|---:|
| Nominal | 0 ms | 0° | 100% |
| Low | 20 ms | 0.25° | 90–110% |
| Medium | 40 ms | 0.50° | 80–120% |
| High | 60 ms | 0.75° | 70–130% |

For each path, each of five arm joints receives two independent uniform multipliers held constant for the entire episode. The same draw is rescaled at each severity and shared across checkpoints and seeds. Reset seed is 920000 plus the path index. The gain stream uses that seed and 3417. The evaluator checks the actual MuJoCo actuator coefficients and stores the factors in every B2 episode row.

- Four combined conditions × three checkpoints × three seeds × 200 comparison paths give 7,200 episodes. The two endpoint branches account for 4,800 of these, including both sides of 2,400 pairs.
- For each final model, three matched nonzero delay and backlash levels with nominal gains add 1,800 episodes. The zero condition is shared. Subtracting fixed-gain error from combined error isolates the effect of gain mismatch at each delay and backlash pair.
- The original 128 additional mixed-condition paths per final policy add 384 episodes. The 328 distinct evaluation trajectories are held out from training and development, and have been used in previous analyses.
- B2 totals 9,384 episodes. Together with B1 this gives 12,384. Replaying a path under several settings does not increase the number of distinct paths.

## Reading the controlled comparison

See [the B2 ablation](B2.md#controlled-domain-randomization-ablation) for the outcome. The full replay, `--task b2` and `--task ablation` all write the same comparison files under `results/evaluation/ablation/`.

- [Per-seed metrics](../results/evaluation/ablation/per_seed.csv) include error, missed approaches, completions, collisions, time within tolerance and jitter.
- [Path errors](../results/evaluation/ablation/path_errors.csv) lists the 2,400 pairs, approach outcomes, tracking errors and individual differences. An incomplete trajectory has no mean error in this table.
- [Paired differences](../results/evaluation/ablation/paired.csv) match by training seed, path index, reset seed, trajectory parameters and servo perturbations, including the exact joint gain multipliers. `delta_mm` is the mean of randomized minus control errors on paths completed by both. Negative values favor randomization.
- [Summary](../results/evaluation/ablation/summary.csv) averages the three seed differences equally. `rise_delta_mm` subtracts the control's increase from nominal from the randomized branch's increase. It uses paths finished in all four relevant cells. A smaller increase can coexist with worse absolute error when a policy starts from a higher nominal error.
- The checkpoints use separate `velocity_penalty/` and `no_dr/` directories under each seed in `results/b2/multiseed/`. Inspect `development.csv` for the three evaluation points and `training_domains.csv` for completed training episodes by servo setting. The per-control `config.json` records both checkpoint hashes, the shared path bank hash and the continuation seed (`dr_seed`).

For the included results, the 2,400 control episodes were newly simulated. We reused the 2,400 matching randomized episodes after verifying model and data hashes, file integrity and package versions. We replayed paths 0, 81 and 123 under every seed and combined setting, and all 36 checks matched within 10⁻⁸. A fresh installation runs both branches from the supplied models. The comparison decreased high-stress mean error by 1.02 ± 1.04 mm and increased low-stress error by 0.41 ± 0.98 mm.

![Matched tracking error with and without randomization](../results/evaluation/ablation/comparison.png)

## Reading the other results

- `results/evaluation/all_summary.json` contains both headline tables. A single-task run writes the corresponding task summary.
- `results/evaluation/b2/summary.csv` and `per_seed.csv` contain three-seed and individual results. `combined_1` through `combined_3` include gain mismatch. `low`, `medium` and `high` keep the gains at nominal values. `fresh` labels the separate mixed bank.
- `paired.csv` compares identical completed paths within seeds. `changes.csv` aggregates those paired differences by seed. Positive `gain_effect` means higher error with gain mismatch. Negative `final_minus_before` means lower error after fine-tuning. The two rise metrics compare the same policy against its own nominal performance.
- `length_ratio` divides measured tip travel by target travel on the same tracking samples. `tip_accel` estimates RMS acceleration from second differences of tip positions sampled at 50 Hz. Neither metric is the mean distance from the target. `pan_full_flip_pct` measures how often consecutive issued pan velocities switch between the opposite speed limits.

![Combined servo robustness and paired gain effects](../results/evaluation/b2/robustness.png)

## Change from the starting checkpoint

The final three-seed average under high combined stress was 14.75 mm, 3.25 mm above nominal. The pre-fine-tuning curve rose by 4.07 mm. At high stress the final checkpoints improved over their own starting checkpoints by 0.80 mm for seed 7 and 2.73 mm for seed 42. Seed 123 worsened by 1.10 mm. The average paired change was −0.81 ± 1.92 mm. Three seeds give limited evidence for future runs.

| Test | Before fine-tuning (mm) | Final (mm) | Change from adding gain mismatch to the final policy (mm) |
|---|---:|---:|---:|
| Nominal | 11.49 ± 3.09 | 11.50 ± 4.39 | — |
| Low | 11.92 ± 2.71 | 12.20 ± 4.05 | +0.007 ± 0.016 |
| Medium | 13.94 ± 2.15 | 13.34 ± 3.71 | −0.018 ± 0.102 |
| High | 15.56 ± 2.20 | 14.75 ± 3.60 | +0.082 ± 0.104 |

All 9,384 tracking episodes completed with zero collisions. Completion allows a missed initial approach and large errors. At high combined stress, the three final checkpoints missed 0, 0 and 28 of 200 starts respectively. The highest episode mean was 19.20 mm for seed 7, 134.51 mm for seed 42 and 58.85 mm for seed 123.

**PD sensitivity.** The small mean changes hide individual trajectories. At medium stress, the seed 42 mean fell by 0.136 mm with gain mismatch. Path 123 alone improved by 36.28 mm, from 170.72 to 134.44 mm. On the other 199 paths, error rose by 0.046 mm on average. That one path remained a severe tracking failure. These ranges are simulation stress tests. Each path has one gain draw per severity, so the sweep cannot establish a hardware tolerance.

**Tracking and jitter.** Seed 7 averaged 7.86 mm nominal error and 97.91% of tracking time within 20 mm. Even so, 177 of 200 paths crossed 20 mm at least once. Mean tip travel was 6.96 times reference travel when computed as a ratio per path. The base joint reversed between opposite full-speed commands on 53.55% of adjacent tracking command pairs. Before fine-tuning the corresponding values were 7.03 and 51.30%. The larger study therefore supports describing this run as accurate on average with substantial jitter.

The absolute-target controller bounds each command increment to 0.008 rad per 20 ms. A switch from +0.4 to −0.4 rad/s on one joint remains possible and contributes a 0.04 reward penalty at that step, calculated as 0.05 × 2² / 5. This soft cost leaves rapid changes possible. The [acceleration experiment](B2.md#optional-acceleration-limit) tested this trade-off across three seeds.

![Seed 7 figure-eight tracking over two seconds](../results/evaluation/jitter/B2_jitter.png)

The plot shows seconds 5–7 of the smaller figure eight on path 81 from an earlier replay. The [current B2 demo](../videos/B2.mp4) uses the larger figure eight on path 133 for its quarter-speed close-up. The [measured distances](../results/evaluation/jitter/B2_jitter.csv) for path 81 cover all three tracking loops at 50 Hz, excluding the approach.

**B1 cross-check.** Strict hold success was 7.07 ± 3.38% with fixed speed and 42.87 ± 18.33% with adaptive speed. Adaptive final position error averaged 53.46 ± 15.86 mm. The adaptive result includes the difficult seed 123.
