"""Choose the XGBoost settings and train one classifier per feature set.

Uses the training participants only. Writes the trained models and
``cross_validation.csv`` to the folder ``models`` inside the data folder.

Example:
    python scripts/train.py --data example/outputs
"""

import argparse
from pathlib import Path

import pandas as pd

from driving_events.dataset import load_split
from driving_events.models.classifier import (
    FINAL_SEEDS,
    best_settings,
    cross_validate,
    fit_classifier,
)


def main() -> None:
    """Read the command line, compare the settings and save the final models."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, required=True, help="output folder of prepare_windows"
    )
    arguments = parser.parse_args()

    windows, features = load_split(arguments.data, "train")
    classes = windows["class_number"].to_numpy()
    model_folder = arguments.data / "models"
    model_folder.mkdir(exist_ok=True)

    comparisons = []
    for name, values in features.items():
        comparison = cross_validate(values, classes, windows["participant"].to_numpy())
        settings = best_settings(comparison)
        print(f"{name}: {settings}")
        model = fit_classifier(values, classes, settings, FINAL_SEEDS[name])
        model.save_model(model_folder / f"{name}.json")
        comparison.insert(0, "features", name)
        comparisons.append(comparison)
    pd.concat(comparisons).to_csv(model_folder / "cross_validation.csv", index=False)


if __name__ == "__main__":
    main()
