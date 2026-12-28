"""Save and load the signals and features that belong to the window table.

Each array file also stores the window IDs, and loading stops if they differ from those
in ``windows.csv``. Changed signals are not noticed: after a change to the logs, start
again with a new output folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from driving_events.constants import CLASSES, FEATURE_SETS


def load_windows(folder: Path) -> pd.DataFrame:
    """Load the window table that ``prepare_windows.py`` wrote."""
    path = folder / "windows.csv"
    if not path.exists():
        raise FileNotFoundError(f"No {path}: run prepare_windows.py")
    return pd.read_csv(path)


def save_values(path: Path, windows: pd.DataFrame, values: np.ndarray) -> None:
    """Save one row of values per window."""
    ids = windows["window_id"].to_numpy(dtype=str)
    np.savez_compressed(path, window_id=ids, values=values)


def load_values(path: Path, windows: pd.DataFrame) -> np.ndarray:
    """Load values written by ``save_values`` and check that they fit the table."""
    with np.load(path) as stored:
        if stored["window_id"].tolist() != windows["window_id"].tolist():
            raise ValueError(f"{path} does not match windows.csv. Create it again.")
        return stored["values"]


def check_split(windows: pd.DataFrame, split: str) -> None:
    """Stop if a class or a participant of a split has no included window.

    The study made the same check before training and before scoring.

    Args:
        windows: Table from ``load_windows``.
        split: ``train``, ``validation`` or ``test``.
    """
    windows = windows[windows["split"] == split]
    included = windows[windows["included"]]
    for column, needed in (
        ("label", CLASSES),
        ("participant", windows["participant"].unique()),
    ):
        missing = sorted(set(needed) - set(included[column]))
        if missing:
            raise ValueError(f"The {split} split has no included window of {missing}")


def load_split(folder: Path, split: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load the included windows of one split and their features.

    Loading stops if ``check_split`` finds that a class or a participant is missing.

    Args:
        folder: Folder with ``windows.csv`` and at least one feature file.
        split: ``train``, ``validation`` or ``test``.

    Returns:
        The table rows of these windows, with the extra column ``class_number``, and
        an array with the same row order for each feature set that was computed.
    """
    windows = load_windows(folder)
    check_split(windows, split)
    selected = windows["included"] & (windows["split"] == split)
    features = {
        name: load_values(folder / f"{name}.npz", windows)[selected]
        for name in FEATURE_SETS
        if (folder / f"{name}.npz").exists()
    }
    if not features:
        raise FileNotFoundError(f"No features in {folder}: run extract_features.py")

    windows = windows[selected].reset_index(drop=True)
    windows["class_number"] = windows["label"].map(CLASSES.index)
    return windows, features
