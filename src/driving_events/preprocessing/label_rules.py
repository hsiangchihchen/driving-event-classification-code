"""Assign a provisional label to each window with fixed signal rules.

As in the study, the rules look for low TTC and hard braking in copies of the signals
with single precision; see ``use_single_precision``.
"""

import numpy as np
import pandas as pd

from driving_events.constants import (
    HARD_BRAKE,
    MERGE_GAP_FRAMES,
    UNEVENTFUL_TTC_SECONDS,
)
from driving_events.preprocessing.triggers import is_low_ttc, rising_edges

# Class -> column that marks its onsets. Collisions are handled on their own.
ONSET_COLUMNS = {
    "close_following": "low_ttc_onset",
    "abrupt_braking": "hard_brake_onset",
    "lane_departure": "lane_event",
}

# Column in the window table -> signal that must be true at least once. A collision
# counts only if it starts in the window.
EVIDENCE_COLUMNS = {
    "has_low_ttc": "low_ttc",
    "has_hard_brake": "hard_brake",
    "has_lane_event": "lane_event",
    "has_collision": "collision_onset",
}


def mark_onsets(recording: pd.DataFrame) -> pd.DataFrame:
    """Add columns that mark low TTC and hard braking and where signals start.

    The onsets are marked on the whole recording because a single window does not
    show what happened in the frame before it. Unlike in ``find_triggers``, a low TTC
    also counts before the simulated tailgating has begun.
    """
    hard_brake = recording["brake"] > HARD_BRAKE
    return recording.assign(
        low_ttc=is_low_ttc(recording["ttc"]),
        hard_brake=hard_brake,
        hard_brake_onset=rising_edges(hard_brake),
        collision_onset=rising_edges(recording["collision"]),
    )


def use_single_precision(window: pd.DataFrame) -> pd.DataFrame:
    """Find low TTC and hard braking again in copies with single precision.

    The study labelled the windows from signals that were stored in single precision
    (float32). This matters only for values next to a threshold. For example, a brake
    input of exactly 0.8 becomes slightly larger and then counts as hard braking.

    An onset in the first frame of the window counts only for hard braking, and only if
    the logged values show that it starts there.

    Args:
        window: The 160 rows of the window, cut from the result of ``mark_onsets``.

    Returns:
        A copy of the window with new values for ``ttc``, ``brake``, ``low_ttc``,
        ``hard_brake`` and ``hard_brake_onset``, and the new column ``low_ttc_onset``.
    """
    ttc, brake = (
        window[name].astype(np.float32).astype(np.float64) for name in ("ttc", "brake")
    )
    low_ttc, hard_brake = is_low_ttc(ttc), brake > HARD_BRAKE
    is_first = window["frame"] == window["frame"].iloc[0]
    return window.assign(
        ttc=ttc,
        brake=brake,
        low_ttc=low_ttc,
        hard_brake=hard_brake,
        low_ttc_onset=rising_edges(low_ttc) & ~is_first,
        hard_brake_onset=rising_edges(hard_brake)
        & (~is_first | window["hard_brake_onset"]),
    )


def find_evidence(window: pd.DataFrame) -> dict[str, bool]:
    """Report which signals of ``EVIDENCE_COLUMNS`` occur in a window."""
    return {
        name: bool(window[signal].any()) for name, signal in EVIDENCE_COLUMNS.items()
    }


def label_window(window: pd.DataFrame, anchor_frame: int, source: str) -> dict:
    """Apply the label rules to one window.

    A window with a collision is labelled by ``label_collision``, every other window by
    ``label_first_onset``. If the rules do not give a clear answer, the window is
    withheld from the analysis.

    Args:
        window: The 160 rows of the window, cut from the result of ``mark_onsets``.
        anchor_frame: First trigger of an event, or the middle of a sampled window.
        source: ``event`` or ``sampled``.

    Returns:
        ``label`` (a class or ``"uncertain"``), ``onset_frame`` (``None`` for normal
        driving and uncertain windows), ``included`` and ``withheld_because`` (empty
        if the window is included).
    """
    logged, window = window, use_single_precision(window)
    signals_differ = any(
        logged[signal].any() != window[signal].any()
        for signal in ("low_ttc", "hard_brake")
    )
    if window["collision"].any():
        label, onset, reason = label_collision(window)
    else:
        label, onset, reason = label_first_onset(window, anchor_frame)
        if label == "normal_driving" and signals_differ:
            label, reason = "uncertain", "no class fits"

    reasons = [reason] if reason else []
    if starts_during_event(window):
        reasons.append("event already under way at the first frame")
    if signals_differ:
        reasons.append("logged and single-precision signals disagree")
    if source == "sampled" and label != "normal_driving":
        reasons.append("sampled window is not normal driving")
    return {
        "label": label,
        "onset_frame": onset,
        "included": not reasons,
        "withheld_because": "; ".join(reasons),
    }


def label_collision(window: pd.DataFrame) -> tuple[str, int | None, str]:
    """Label a window that contains a collision, whatever else happens in it.

    Returns:
        The label, its onset frame, and the reason to withhold the window (empty if
        there is none).
    """
    onsets = window.loc[window["collision_onset"], "frame"].tolist()
    if not onsets:
        # The collision began before the window; ``starts_during_event`` reports this.
        return "uncertain", None, ""
    if len(onsets) > 1:
        return "collision", onsets[0], "several collisions"
    return "collision", onsets[0], ""


def label_first_onset(
    window: pd.DataFrame, anchor_frame: int
) -> tuple[str, int | None, str]:
    """Label a window without a collision.

    The class is that of the first low-TTC, hard-braking or lane-event onset within 2 s
    of the anchor frame. The window is withheld if another class starts in the same
    frame or more than 2 s away from this onset.

    A window without an onset near the anchor is normal driving if it is uneventful.
    Otherwise it is withheld.

    Returns:
        The same three values as ``label_collision``.
    """
    onsets = sorted(
        (frame, name)
        for name, column in ONSET_COLUMNS.items()
        for frame in window.loc[window[column], "frame"].tolist()
    )
    near_anchor = [
        (frame, name)
        for frame, name in onsets
        if abs(frame - anchor_frame) <= MERGE_GAP_FRAMES
    ]
    if not near_anchor:
        if is_uneventful(window):
            return "normal_driving", None, ""
        return "uncertain", None, "no class fits"

    onset, label = near_anchor[0]
    other_onsets = [frame for frame, name in onsets if name != label]
    if onset in other_onsets:
        return "uncertain", None, "two classes start in the same frame"
    if any(abs(frame - onset) > MERGE_GAP_FRAMES for frame in other_onsets):
        return label, onset, "separate event of another class"
    return label, onset, ""


def is_uneventful(window: pd.DataFrame) -> bool:
    """Check that a window has no lane event, no braking and no TTC up to 5 s."""
    ttc = window["ttc"]
    close = (ttc > 0) & (ttc <= UNEVENTFUL_TTC_SECONDS)
    braking = window["brake"] > 0
    return not (close | braking | window["lane_event"]).any()


def starts_during_event(window: pd.DataFrame) -> bool:
    """Check whether an event began before the window, so that its onset is hidden.

    A low TTC in the first frame always counts as already under way. A collision that
    began before the window counts only if no other collision starts in the window.
    """
    first = window.iloc[0]
    return bool(
        first["low_ttc"]
        or (first["hard_brake"] and not first["hard_brake_onset"])
        or (window["collision"].any() and not window["collision_onset"].any())
    )
