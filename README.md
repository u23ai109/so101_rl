# SO-101 reaching and robust tracking

[Four-page report](REPORT.pdf) · [Time log](TIME_LOG.md) · [Reaching video, 44 s](videos/B1.mp4) · [Tracking video, 42 s](videos/B2.mp4)

This project uses MuJoCo, Gymnasium and PPO to control the SO-101 arm in simulation. The included checkpoints cover seeds 7, 42 and 123. Each seed has one reaching policy and three tracking checkpoints. The tracking checkpoints are the selected starting model and two equal-length continuations trained with and without servo randomization.

## Run the evaluation

The tested environment used Python 3.10 on an Apple silicon Mac. From the repository root, create and activate a Python 3.10 environment. On macOS or Linux, run

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eval.py
```

For a quick installation check, `python eval.py --smoke` runs one episode in each of 54 groups without overwriting the main results. The full evaluation runs 12,384 episodes on CPU and regenerates the tables in `results/evaluation`. The default is six CPU workers. Use `--fresh` to bypass cached episodes. The [evaluation guide](docs/EVALUATION.md) explains the metrics, input checks and per-task commands.

To replay only the [controlled domain randomization experiment](docs/B2.md#controlled-domain-randomization-ablation), run `python eval.py --task ablation`. This tests six matched endpoint policies across 4,800 episodes and writes the comparison to `results/evaluation/ablation/`.

## Run inference with the best checkpoints

| Checkpoint | Selection from the three evaluated seeds |
|---|---|
| [best_b1.zip](best_b1.zip) | V4 seed 42, highest strict hold success with adaptive speed (299/500, 59.8%) |
| [best_b2.zip](best_b2.zip) | Randomized tracking seed 7, lowest mean error under nominal and high combined stress (7.86 mm and 12.62 mm) |

From the repository root, run one deterministic MuJoCo episode with each checkpoint. Each command opens the animation at real-time speed and prints the outcome when it finishes.

```sh
python infer.py b1 --checkpoint best_b1.zip
python infer.py b2 --checkpoint best_b2.zip
```

These files are the default checkpoints, so `--checkpoint` is optional. B1 uses adaptive speed and defaults to target 26. B2 uses nominal servos and defaults to path 68. Use `--index` for another held-out B1 target (0–499) or B2 path (0–199). Use `--stress high` with B2 to replay the high combined delay, backlash and gain mismatch condition.

On macOS, the script automatically starts MuJoCo's `mjpython` launcher from the activated environment. You can also run `mjpython infer.py b1` or `mjpython infer.py b2` directly. Add `--headless` for a fast rollout that prints statistics without opening a window. The `eval.py` commands above reproduce the complete three-seed results.

For B2, choose the shape with these commands. Both open the live animation using `best_b2.zip`.

```sh
# Circle, path 68 (the default)
python infer.py b2

# Larger figure eight, path 133 (100 × 50 mm)
python infer.py b2 --index 133
```

## Results and evidence

| Task | Three-seed result | Details |
|---|---|---|
| Part A | Simulation, forward kinematics and contact checks | [Setup and joint sweep](docs/PART_A.md) |
| B1 | 42.87 ± 18.33% success with adaptive speed, holding within 10 mm for 0.5 s | [Reaching](docs/B1.md) · [Demo](videos/B1.mp4) |
| B2 | 11.50 ± 4.39 mm nominal mean tracking error and 14.75 ± 3.60 mm under high combined stress | [Tracking](docs/B2.md) · [Demo](videos/B2.mp4) |

In the [matched training comparison](docs/B2.md#controlled-domain-randomization-ablation), randomizing latency and backlash reduced high-stress mean error from 15.77 to 14.75 mm and increased low-stress error from 11.79 to 12.20 mm. The high-stress improvement varied from 0.01 to 2.09 mm by seed.

The spread is the sample standard deviation across training seeds. Tracking can show substantial jitter even at low mean error. The acceleration limit is a separate experiment. To rerun it, first complete `python eval.py` or `python eval.py --task b2`, then run `python -m scripts.evaluate_acceleration`.

## Local checks

```sh
python -m scripts.test_env
python -m scripts.test_fk
python scripts/sanity_check.py --output results/sanity/joint_sweep.csv
python -m scripts.test_reaching_env
python -m scripts.test_tracking_env
python -m scripts.test_b2_servos
python -m scripts.test_b2_dr
python -m scripts.test_b2_velocity
python -m scripts.learning_curves
```

The last command rebuilds both learning curves from saved development evaluations.

## Retraining

The training scripts protect existing runs. For a separate B1 trial use `python -m scripts.train_b1 --seed 7 --run trial_7`. For the complete pipeline, start from a new directory containing `assets/`, `envs/`, `scripts/`, `eval.py`, `requirements.txt` and the following inputs at their original relative paths.

- `results/workspace/workspace_train.npz` and `results/workspace/workspace_eval.npz`
- `results/b2/nominal/paths.json`
- `results/b2/domain_randomization/fresh_paths.json`

Run in that new directory with the same Python environment.

```sh
for seed in 7 42 123
do
    python -m scripts.train_b1 --seed "$seed" || exit 1
done
python -m scripts.train_b2 --seeds 7 42 123
python -m scripts.train_b2 --control --seeds 7 42 123
python eval.py --fresh
```

B1 trains absolute position targets at fixed speed. Evaluation compares fixed and adaptive speed using the same weights. B2 transfers each seed's selected B1 checkpoint into nominal tracking, then fine-tunes with randomized latency and backlash. The `--control` command reloads the same selected nominal checkpoints and repeats fine-tuning with nominal servos. It writes to separate `no_dr/` directories and rejects existing control runs. Retraining may change the results. The included weights define the reported scores.

## Contributions and attribution

ChatGPT and OpenAI Codex assisted with code updates, diagnostic analysis and documentation. The report distinguishes measured simulation outcomes from hypotheses about failures and hardware.


The [upstream SO-101 model](assets/so101/README.md) and its [license](assets/so101/LICENSE) are included. See [Part A](docs/PART_A.md) for the simulator changes.
