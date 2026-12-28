"""Estimate uncertainty by resampling participants."""

import numpy as np
import pandas as pd

from driving_events.evaluation.metrics import score

REPLICATES = 2000
SEED = 20260725


def compare_with_intervals(
    classes: np.ndarray, participants: np.ndarray, probabilities: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Score the classifiers and add 95% participant-bootstrap intervals.

    Each replicate draws participants with replacement and takes all windows of those
    drawn. Every classifier is scored on the same draw, so their difference is paired.
    The intervals do not cover variation from training again or labelling again.

    Args:
        classes: Class number of each window.
        participants: Participant ID of each window.
        probabilities: Predicted probabilities for each feature set.

    Returns:
        One row per metric and feature set with the columns ``metric``, ``features``,
        ``estimate``, ``lower`` and ``upper``. If both feature sets are given, rows
        named ``difference`` (MantisV2 minus engineered) are added.
    """
    rows_of = {
        person: np.flatnonzero(participants == person)
        for person in np.unique(participants)
    }
    people = list(rows_of)
    if len(people) < 2:
        raise ValueError("The scores need windows from at least two participants")
    random = np.random.default_rng(SEED)

    replicates = []
    for _ in range(REPLICATES):
        drawn = random.choice(people, size=len(people), replace=True)
        rows = np.concatenate([rows_of[person] for person in drawn])
        resampled = {name: values[rows] for name, values in probabilities.items()}
        replicates.append(score_all(classes[rows], resampled))
    replicates = pd.DataFrame(replicates)
    table = pd.DataFrame(
        {
            "estimate": score_all(classes, probabilities),
            "lower": replicates.quantile(0.025),
            "upper": replicates.quantile(0.975),
        }
    )
    return table.rename_axis(["metric", "features"]).reset_index()


def score_all(classes: np.ndarray, probabilities: dict[str, np.ndarray]) -> pd.Series:
    """Score every classifier and, if there are two, their difference.

    Returns:
        One value for each pair of metric and feature set, for example for
        ``("macro_f1", "mantis")``.
    """
    scores = pd.DataFrame(
        {name: score(classes, values) for name, values in probabilities.items()}
    )
    if {"engineered", "mantis"} <= set(scores):
        scores["difference"] = scores["mantis"] - scores["engineered"]
    return scores.stack()
