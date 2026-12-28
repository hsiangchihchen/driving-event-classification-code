"""Score predictions against the provisional labels.

Classes are given as numbers from 0 to 4, their positions in ``CLASSES``.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from driving_events.constants import CLASSES

ALL_CLASSES = range(len(CLASSES))


def score(classes: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Compute the four metrics of the study.

    Macro-F1 is the mean F1 of all five classes; a class that does not occur counts as
    0. Balanced accuracy is the mean recall of the classes that occur.

    Args:
        classes: Class number of each window.
        probabilities: Predicted probabilities of shape (windows, 5). The class with
            the highest probability is the prediction.

    Returns:
        Macro-F1, balanced accuracy, accuracy and log loss.
    """
    return {
        **score_predictions(classes, probabilities.argmax(axis=1)),
        "log_loss": log_loss(classes, probabilities, labels=ALL_CLASSES),
    }


def score_predictions(
    classes: np.ndarray, predicted: np.ndarray, considered: Sequence[int] = ALL_CLASSES
) -> dict[str, float]:
    """Compute the three metrics that need only the predicted classes.

    Args:
        classes: Class number of each window.
        predicted: Predicted class number of each window.
        considered: Class numbers over which macro-F1 is averaged.
    """
    return {
        "macro_f1": f1_score(
            classes, predicted, labels=considered, average="macro", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(classes, predicted),
        "accuracy": accuracy_score(classes, predicted),
    }


def score_each_class(
    classes: np.ndarray, predicted: np.ndarray, considered: Sequence[int] = ALL_CLASSES
) -> pd.DataFrame:
    """Compute the number of windows, precision, recall and F1 of each class."""
    precision, recall, f1, windows = precision_recall_fscore_support(
        classes, predicted, labels=considered, zero_division=0
    )
    return pd.DataFrame(
        {
            "label": [CLASSES[number] for number in considered],
            "windows": windows,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


def count_confusions(classes: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Count the windows for each label (rows) and each predicted class (columns)."""
    counts = confusion_matrix(classes, predicted, labels=ALL_CLASSES)
    table = pd.DataFrame(counts, columns=CLASSES)
    table.insert(0, "label", CLASSES)
    return table
