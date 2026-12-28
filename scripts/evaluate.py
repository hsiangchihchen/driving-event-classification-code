"""Score the trained classifiers on the validation or test participants.

Writes the predictions and the result tables as CSV files to the folder
``evaluation/<split>`` inside the data folder. The tables that compare the classifiers
need both feature sets.

Example:
    python scripts/evaluate.py --data example/outputs --split test
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from driving_events.constants import CLASSES
from driving_events.dataset import load_split
from driving_events.evaluation.bootstrap import compare_with_intervals
from driving_events.evaluation.diagnostics import (
    class_contributions,
    collision_errors,
    leave_one_participant_out,
    merged_class_scores,
)
from driving_events.evaluation.metrics import count_confusions, score_each_class
from driving_events.models.classifier import predict_probabilities


def main() -> None:
    """Read the command line, score the classifiers and save the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, required=True, help="output folder of prepare_windows"
    )
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    arguments = parser.parse_args()

    windows, features = load_split(arguments.data, arguments.split)
    probabilities = {}
    for name, values in features.items():
        model_file = arguments.data / "models" / f"{name}.json"
        if not model_file.exists():
            raise FileNotFoundError(f"No model {model_file}: run train.py")
        model = XGBClassifier()
        model.load_model(model_file)
        probabilities[name] = predict_probabilities(model, values)

    tables = make_tables(windows, probabilities)
    folder = arguments.data / "evaluation" / arguments.split
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print(tables["scores"].round(3).to_string(index=False))
    print(f"All tables are in {folder}")


def make_tables(
    windows: pd.DataFrame, probabilities: dict[str, np.ndarray]
) -> dict[str, pd.DataFrame]:
    """Compute the result tables; the comparisons need both feature sets."""
    classes = windows["class_number"].to_numpy()
    participants = windows["participant"].to_numpy()
    predicted = {name: values.argmax(axis=1) for name, values in probabilities.items()}

    predictions = windows[["window_id", "participant", "label"]].copy()
    for name, numbers in predicted.items():
        predictions[name] = np.array(CLASSES)[numbers]

    tables = {
        "predictions": predictions,
        "scores": compare_with_intervals(classes, participants, probabilities),
        "class_scores": for_each_feature_set(score_each_class, classes, predicted),
        "confusion_matrix": for_each_feature_set(count_confusions, classes, predicted),
    }
    if len(predicted) == 2:
        tables |= {
            "class_contributions": class_contributions(classes, predicted),
            "collision_errors": collision_errors(classes, predicted),
            "merged_class_scores": merged_class_scores(classes, predicted),
            "leave_one_participant_out": leave_one_participant_out(
                classes, participants, predicted
            ),
        }
    return tables


def for_each_feature_set(
    make_table: Callable, classes: np.ndarray, predicted: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Stack the tables of all classifiers; the first column names the feature set."""
    tables = {name: make_table(classes, numbers) for name, numbers in predicted.items()}
    return pd.concat(tables, names=["features"]).reset_index(level="features")


if __name__ == "__main__":
    main()
