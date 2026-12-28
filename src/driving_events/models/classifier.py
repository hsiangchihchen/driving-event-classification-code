"""Choose the XGBoost settings by cross-validation and train the classifiers.

Classes are given as numbers from 0 to 4, their positions in ``CLASSES``.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from driving_events.constants import CLASSES
from driving_events.evaluation.metrics import score

FOLDS = 5
SELECTION_SEED = 20260724
FINAL_SEEDS = {"engineered": 20270724, "mantis": 20270725}

FIXED_SETTINGS = {
    "objective": "multi:softprob",
    "num_class": len(CLASSES),
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "device": "cpu",
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "reg_alpha": 0,
    "reg_lambda": 1,
    "seed_per_iteration": True,
    "n_jobs": 4,
}

# The eight settings that are compared. Fewer trees go with a higher learning rate.
SETTINGS_GRID = [
    {
        "max_depth": depth,
        "min_child_weight": child_weight,
        "learning_rate": learning_rate,
        "n_estimators": trees,
    }
    for depth in (2, 4)
    for child_weight in (1, 5)
    for learning_rate, trees in ((0.05, 300), (0.10, 150))
]

# Column and direction for ranking the settings: later entries only break ties.
RANKING = {
    "macro_f1": "highest",
    "balanced_accuracy": "highest",
    "macro_f1_sd": "lowest",
    "log_loss": "lowest",
    "max_depth": "lowest",
    "min_child_weight": "highest",
    "n_estimators": "lowest",
}


def class_weights(classes: np.ndarray) -> np.ndarray:
    """Return a weight per window that gives every class the same total weight."""
    class_sizes = np.bincount(classes, minlength=len(CLASSES))
    if not class_sizes.all():
        missing = [CLASSES[number] for number in np.flatnonzero(class_sizes == 0)]
        raise ValueError(
            f"A training set has no windows of {missing}. "
            "Each class must occur for several training participants."
        )
    return (len(classes) / (len(CLASSES) * class_sizes[classes])).astype(np.float32)


def fit_classifier(
    features: np.ndarray, classes: np.ndarray, settings: dict, seed: int
) -> XGBClassifier:
    """Train one classifier with class weights and without early stopping."""
    model = XGBClassifier(**FIXED_SETTINGS, **settings, random_state=seed)
    return model.fit(features, classes, sample_weight=class_weights(classes))


def predict_probabilities(model: XGBClassifier, features: np.ndarray) -> np.ndarray:
    """Return the class probabilities of each window, scaled to add up to one."""
    probabilities = model.predict_proba(features).astype(np.float64)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def cross_validate(
    features: np.ndarray, classes: np.ndarray, participants: np.ndarray
) -> pd.DataFrame:
    """Compare the eight settings by five-fold cross-validation.

    All windows of a participant are in the same fold, so a model is never tested on
    a person it was trained on.

    Args:
        features: Training features of shape (windows, features).
        classes: Class number of each window.
        participants: Participant ID of each window.

    Returns:
        One row per setting with the mean and the standard deviation of each metric
        over the folds, best setting first.
    """
    if len(np.unique(participants)) < FOLDS:
        raise ValueError(f"Cross-validation needs at least {FOLDS} participants")
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SELECTION_SEED)
    folds = list(splitter.split(features, classes, participants))
    for rows in (part for fold in folds for part in fold):
        if len(np.unique(classes[rows])) < len(CLASSES):
            raise ValueError("Each class must occur in every part of each fold")

    rows = []
    for number, settings in enumerate(SETTINGS_GRID):
        fold_scores = []
        for fold, (fit_rows, check_rows) in enumerate(folds):
            seed = SELECTION_SEED + 100 * number + fold
            model = fit_classifier(
                features[fit_rows], classes[fit_rows], settings, seed
            )
            probabilities = predict_probabilities(model, features[check_rows])
            fold_scores.append(score(classes[check_rows], probabilities))
        table = pd.DataFrame(fold_scores)
        rows.append({**settings, **table.mean(), **table.std().add_suffix("_sd")})
    return pd.DataFrame(rows).sort_values(
        list(RANKING),
        ascending=[direction == "lowest" for direction in RANKING.values()],
        ignore_index=True,
    )


def best_settings(comparison: pd.DataFrame) -> dict:
    """Return the settings in the first row of a ``cross_validate`` table."""
    return {name: comparison[name].iloc[0].item() for name in SETTINGS_GRID[0]}
