"""Take labelled eight-second windows from the simulator logs.

Writes ``windows.csv`` (one row per window) and ``signals.npz`` (the six input
signals of each window) to the output folder.

Example:
    python scripts/prepare_windows.py --participants example/participants.csv \\
        --logs example/logs --output example/outputs
"""

import argparse
from pathlib import Path

import pandas as pd

from driving_events.constants import CLASSES, SPLITS
from driving_events.dataset import save_values
from driving_events.logs import check_columns, read_participants
from driving_events.preprocessing.windows import apply_review, build_windows


def main() -> None:
    """Read the command line, build the windows and print an overview."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participants", type=Path, required=True, help="CSV table")
    parser.add_argument("--logs", type=Path, required=True, help="folder with the logs")
    parser.add_argument("--output", type=Path, required=True, help="folder for results")
    parser.add_argument(
        "--reviewed",
        type=Path,
        help="optional CSV table (window_id, included) with decisions from a review",
    )
    arguments = parser.parse_args()

    participants = read_participants(arguments.participants)
    windows, signals = build_windows(participants, arguments.logs)
    if arguments.reviewed:
        reviewed = pd.read_csv(arguments.reviewed)
        check_columns(reviewed, ["window_id", "included"], arguments.reviewed)
        apply_review(windows, reviewed)

    arguments.output.mkdir(parents=True, exist_ok=True)
    windows.to_csv(arguments.output / "windows.csv", index=False)
    save_values(arguments.output / "signals.npz", windows, signals)
    print_overview(windows)


def print_overview(windows: pd.DataFrame) -> None:
    """Print the number of included windows per class and split."""
    included = windows[windows["included"]]
    counts = pd.crosstab(included["label"], included["split"])
    print(counts.reindex(index=CLASSES, columns=SPLITS, fill_value=0).to_string())
    print(f"Withheld windows: {(~windows['included']).sum()}")


if __name__ == "__main__":
    main()
