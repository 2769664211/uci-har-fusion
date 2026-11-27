import argparse
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from .data import DEFAULT_ARCHIVE, LABELS, UCI_URL, download_data
from .experiment import demo_predictions, run_experiment, verify
from .output import METHOD_NAMES, percentage, write_results

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE = REPO_ROOT / "reference" / "report_counts.json"
DEMO = REPO_ROOT / "demo" / "six_windows.npz"


def parse_args():
    parser = argparse.ArgumentParser(description="UCI HAR smartphone sensor fusion")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="fetch the official UCI HAR archive")
    download.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE)
    reproduce = commands.add_parser("reproduce", help="train, evaluate and verify against the report")
    reproduce.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="official ZIP, inner ZIP or dataset folder")
    reproduce.add_argument("--output", type=Path, default=Path("results"))
    demo = commands.add_parser("demo", help="predict six fixed test windows with bundled features and weights")
    demo.add_argument("--bundle", type=Path, default=DEMO)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        if args.command == "download":
            changed = download_data(args.output)
            print(f"{'Downloaded' if changed else 'Using existing archive'}: {args.output}")
        elif args.command == "demo":
            with np.load(args.bundle, allow_pickle=False) as file:
                rows = demo_predictions({key: file[key] for key in file.files})
            print(f"{'row':>5} {'subject':>7} {'true':>20} {'both available':>20} {'gyro missing':>20}")
            for row in rows:
                true, full, missing = (LABELS[row[key] - 1] for key in ("expected", "vote", "acc"))
                print(f"{row['id']:>5} {row['subject']:>7} {true:>20} {full:>20} {missing:>20}")
        else:
            results, demo = run_experiment(args.archive)
            verify(results, json.loads(REFERENCE.read_text(encoding="utf-8")))
            write_results(args.output, results, demo)
            print(f"{'method':<22} {'Accuracy (%)':>13} {'Macro-F1 (%)':>13}")
            for method, score in results["main"].items():
                print(f"{METHOD_NAMES[method]:<22} {percentage(score['acc']):>13} {percentage(score['f1']):>13}")
            print(f"Verified against report. Results: {args.output}")
    except (OSError, BadZipFile, KeyError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        if args.command == "download":
            print(f"Manual download: {UCI_URL}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
