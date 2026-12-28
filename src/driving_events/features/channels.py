"""Prepare the six input signals that both feature sets are based on."""

import numpy as np
import pandas as pd

from driving_events.constants import CHANNELS


def input_signals(window: pd.DataFrame) -> np.ndarray:
    """Return the input signals of one window as an array of shape (6, 160).

    Roll, pitch and yaw are given relative to the first frame. Yaw is unwrapped
    before that, so that passing 180 degrees does not look like a jump.
    """
    yaw = np.rad2deg(np.unwrap(np.deg2rad(window["yaw"].to_numpy())))
    signals = {
        "steering": window["steering"],
        "throttle": window["throttle"],
        "speed": window["speed"],
        "relative_roll": window["roll"] - window["roll"].iloc[0],
        "relative_pitch": window["pitch"] - window["pitch"].iloc[0],
        "relative_yaw": yaw - yaw[0],
    }
    return np.array([signals[name] for name in CHANNELS], dtype=np.float32)
