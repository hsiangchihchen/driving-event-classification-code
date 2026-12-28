"""Look more closely at where the two classifiers differ.

These checks use the predicted classes only. Nothing is trained again. In the paper, the
merged classes and the check that leaves out one participant are post hoc.

``predicted`` is always a dictionary with the class numbers predicted from each feature
set.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from driving_events.constants import CLASSES
from driving_events.evaluation.metrics import (
    ALL_CLASSES,
    score_each_class,
    score_predictions,
)


def class_contributions(
    classes: np.ndarray, predicted: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Split the difference between the classifiers into one part per class.

    Macro-F1 is the mean F1 and balanced accuracy the mean recall over the classes.
    Each class therefore contributes its own difference (MantisV2 minus engineered)
    divided by five. The values of a class that does not occur are missing.
    """
    engineered = score_each_class(classes, predicted["engineered"])
    mantis = score_each_class(classes, predicted["mantis"])
    occurs = engineered["windows"] > 0
    f1, recall = (mantis[name] - engineered[name] for name in ("f1", "recall"))
    return pd.DataFrame(
        {
            "label": engineered["label"],
            "macro_f1": (f1 / len(CLASSES)).where(occurs),
            "balanced_accuracy": (recall / len(CLASSES)).where(occurs),
        }
    )


def merge_close_following_and_braking(classes: np.ndarray) -> np.ndarray:
    """Give abrupt braking the class number of close-following."""
    close_following = CLASSES.index("close_following")
    abrupt_braking = CLASSES.index("abrupt_braking")
    return np.where(classes == abrupt_braking, close_following, classes)


def score_with_difference(
    classes: np.ndarray,
    predicted: dict[str, np.ndarray],
    considered: Sequence[int] = ALL_CLASSES,
) -> pd.DataFrame:
    """Score both classifiers and compute their difference.

    If one of the considered classes does not occur, macro-F1 and balanced accuracy
    are missing.
    """
    scores = pd.DataFrame(
        {
            name: score_predictions(classes, values, considered)
            for name, values in predicted.items()
        }
    )
    if not set(considered) <= set(classes):
        scores.loc[["macro_f1", "balanced_accuracy"]] = np.nan
    scores["difference"] = scores["mantis"] - scores["engineered"]
    return scores.rename_axis("metric").reset_index()


def merged_class_scores(
    classes: np.ndarray, predicted: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Score both classifiers with close-following and abrupt braking as one class.

    This shows how much of the result depends on telling the two apart.
    """
    merged = {
        name: merge_close_following_and_braking(numbers)
        for name, numbers in predicted.items()
    }
    abrupt_braking = CLASSES.index("abrupt_braking")
    four_classes = [number for number in ALL_CLASSES if number != abrupt_braking]
    return score_with_difference(
        merge_close_following_and_braking(classes), merged, four_classes
    )


def leave_one_participant_out(
    classes: np.ndarray, participants: np.ndarray, predicted: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Repeat the comparison without the windows of one participant at a time.

    Returns:
        One row per participant with the difference (MantisV2 minus engineered) in
        each metric when this person is left out.
    """
    rows = []
    for left_out in np.unique(participants):
        kept = participants != left_out
        scores = score_with_difference(
            classes[kept], {name: values[kept] for name, values in predicted.items()}
        )
        differences = scores.set_index("metric")["difference"]
        rows.append({"left_out": left_out, **differences})
    return pd.DataFrame(rows)


def collision_errors(
    classes: np.ndarray, predicted: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Count found, missed and falsely predicted collisions of each classifier.

    ``missed_by_both`` counts the collision windows that no classifier recognised.
    """
    collision = CLASSES.index("collision")
    alarm = pd.DataFrame(predicted) == collision
    found = alarm[classes == collision]
    missed = ~found
    false_alarms = alarm[classes != collision]
    table = pd.DataFrame(
        {
            "found": found.sum(),
            "missed": missed.sum(),
            "false_alarms": false_alarms.sum(),
            "missed_by_both": missed.all(axis=1).sum(),
        }
    )
    return table.rename_axis("features").reset_index()
