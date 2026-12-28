"""Describe each window with nine statistics per input signal (54 features)."""

import numpy as np
import pandas as pd

from driving_events.constants import CHANNELS, SAMPLING_RATE_HZ


def engineered_features(signals: np.ndarray) -> pd.DataFrame:
    """Compute the engineered features of all windows.

    Args:
        signals: Input signals of shape (windows, 6, 160).

    Returns:
        One row per window and one column per feature, for example ``speed_mean``. The
        nine statistics of the first signal come first, then those of the second.
    """
    rows = []
    for window in signals.astype(np.float64):
        features = {}
        for signal, values in zip(CHANNELS, window):
            for statistic, value in describe_signal(values).items():
                features[f"{signal}_{statistic}"] = value
        rows.append(features)
    return pd.DataFrame(rows).astype(np.float32)


def describe_signal(values: np.ndarray) -> dict[str, float]:
    """Compute the nine statistics of one signal.

    A step is the absolute difference between neighbouring frames. The slope is the
    least-squares trend per second.
    """
    steps = np.abs(np.diff(values))
    seconds = np.arange(len(values)) / SAMPLING_RATE_HZ
    seconds -= seconds.mean()
    return {
        "mean": values.mean(),
        "standard_deviation": values.std(),
        "minimum": values.min(),
        "maximum": values.max(),
        "range": values.max() - values.min(),
        "change": values[-1] - values[0],
        "mean_step": steps.mean(),
        "maximum_step": steps.max(),
        "slope": np.dot(seconds, values - values.mean()) / np.dot(seconds, seconds),
    }
