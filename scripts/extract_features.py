"""Compute the engineered features and the MantisV2 embeddings of all windows.

Reads the output of ``prepare_windows.py`` and writes ``engineered.npz`` and
``mantis.npz`` to the same folder. MantisV2 is downloaded from Hugging Face the first
time.

Example:
    python scripts/extract_features.py --data example/outputs
"""

import argparse
from pathlib import Path

from driving_events.constants import FEATURE_SETS
from driving_events.dataset import load_values, load_windows, save_values
from driving_events.features.engineered import engineered_features


def main() -> None:
    """Read the command line and write one file per feature set."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, required=True, help="output folder of prepare_windows"
    )
    parser.add_argument(
        "--features",
        nargs="+",
        choices=FEATURE_SETS,
        default=list(FEATURE_SETS),
        help="feature sets to compute (default: both)",
    )
    parser.add_argument(
        "--mantis-checkpoint", help="local MantisV2 folder to use instead of a download"
    )
    arguments = parser.parse_args()

    windows = load_windows(arguments.data)
    signals = load_values(arguments.data / "signals.npz", windows)
    if "engineered" in arguments.features:
        features = engineered_features(signals).to_numpy()
        save_values(arguments.data / "engineered.npz", windows, features)
        print(f"Engineered features: {features.shape}")
    if "mantis" in arguments.features:
        # Imported only here, so that the engineered features work without PyTorch.
        from driving_events.features.mantis import (
            embed_test_windows_separately,
            load_mantis,
        )

        model = load_mantis(arguments.mantis_checkpoint)
        is_test = (windows["split"] == "test").to_numpy()
        features = embed_test_windows_separately(signals, is_test, model)
        save_values(arguments.data / "mantis.npz", windows, features)
        print(f"MantisV2 embeddings: {features.shape}")


if __name__ == "__main__":
    main()
