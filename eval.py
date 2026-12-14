"""Replay SO-101 evaluation checkpoints. Run python eval.py from the project root."""

import argparse
from scripts.evaluate_robustness import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("b1", "b2", "ablation", "all"), default="all")
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--fresh", action="store_true", help="Ignore verified episode caches")
    parser.add_argument(
        "--smoke", action="store_true", help="One case per group, no headline report"
    )

    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    folder = run(args.task, args.workers, args.fresh, args.smoke)
    if args.smoke:
        print("Smoke checks passed. No headline scores were generated.")
    else:
        from scripts.report_robustness import report

        report(folder, args.task)


if __name__ == "__main__":
    main()
