"""Sample windows of normal driving, away from every event."""

import numpy as np
import pandas as pd

from driving_events.constants import WINDOW_FRAMES

# Two windows are taken from each recording, near these fractions of its length, or
# none if two do not fit.
TARGET_POSITIONS = (0.25, 0.75)

# One start per second is tried. At least 2 s must lie between a sampled window and an
# event window.
STEP_FRAMES = 20
MIN_FRAMES_TO_EVENT = 40

# Limits that a window must meet to be sampled. Speeds are in km/h. The label rules are
# stricter about braking: a sampled window with any brake input is withheld later.
MAX_BRAKE = 0.3
MIN_TTC_SECONDS = 7.0
MIN_MEAN_SPEED = 5.0
MOVING_SPEED = 1.0
MIN_MOVING_SHARE = 0.9


def sample_normal_windows(
    recording: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    """Choose two windows of normal driving from a recording.

    The best window near the first target position is chosen first. The second one must
    not overlap it.

    Args:
        recording: One recording from ``logs.read_log``.
        events: Event windows of the same recording, including those that reach
            beyond it. There must be at least one.

    Returns:
        Two rows with the columns ``start_frame``, ``end_frame`` and ``anchor_frame``
        in time order, or no rows if either choice is impossible. The anchor of a
        sampled window is its middle, rounded to an even frame number.
    """
    candidates = find_candidates(recording, events)
    first, last = recording["frame"].iloc[0], recording["frame"].iloc[-1]

    chosen = []
    for position in TARGET_POSITIONS:
        if not candidates:
            return pd.DataFrame(columns=["start_frame", "end_frame", "anchor_frame"])
        target = first + position * (last - first)
        best = min(candidates, key=lambda window: rank(window, target))
        chosen.append(best["start"])
        candidates = [
            window
            for window in candidates
            if abs(window["start"] - best["start"]) >= WINDOW_FRAMES
        ]

    starts = pd.Series(sorted(chosen))
    return pd.DataFrame(
        {
            "start_frame": starts,
            "end_frame": starts + WINDOW_FRAMES - 1,
            "anchor_frame": [round(centre(start)) for start in starts],
        }
    )


def centre(start: int) -> float:
    """Return the middle of a window; it lies between two frames."""
    return start + (WINDOW_FRAMES - 1) / 2


def rank(window: dict, target: float) -> tuple:
    """Return the sorting key of a candidate; the smallest key is chosen.

    Closeness to the target position comes first, then distance to the nearest
    event, then gentle braking, then the earlier start.
    """
    return (
        abs(centre(window["start"]) - target),
        -window["frames_to_event"],
        window["max_brake"],
        window["start"],
    )


def find_candidates(recording: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    """List the windows that may be sampled, trying one start per second."""
    first, last = recording["frame"].iloc[0], recording["frame"].iloc[-1]
    last_start = last - WINDOW_FRAMES + 1

    candidates = []
    for start in range(first, last_start + 1, STEP_FRAMES):
        row = start - first
        window = recording.iloc[row : row + WINDOW_FRAMES]
        distance = frames_to_nearest_event(start, events)
        if distance >= MIN_FRAMES_TO_EVENT and is_steady_driving(window):
            candidates.append(
                {
                    "start": start,
                    "frames_to_event": distance,
                    "max_brake": window["brake"].max(),
                }
            )
    return candidates


def frames_to_nearest_event(start: int, events: pd.DataFrame) -> int:
    """Count the frames between a window and the closest event window.

    The result is negative if they overlap.
    """
    end = start + WINDOW_FRAMES - 1
    before_event = events["start_frame"] - end - 1
    after_event = start - events["end_frame"] - 1
    return np.maximum(before_event, after_event).min()


def is_steady_driving(window: pd.DataFrame) -> bool:
    """Check that the automation drives steadily and that nothing unusual happens."""
    unusual = window[["warning", "manual_control", "collision", "lane_event"]]
    ttc, speed = window["ttc"], window["speed"]
    too_close = (ttc > 0) & (ttc < MIN_TTC_SECONDS)
    return bool(
        not unusual.any(axis=None)
        and not too_close.any()
        and window["brake"].max() < MAX_BRAKE
        and speed.mean() > MIN_MEAN_SPEED
        and (speed > MOVING_SPEED).mean() >= MIN_MOVING_SHARE
    )
