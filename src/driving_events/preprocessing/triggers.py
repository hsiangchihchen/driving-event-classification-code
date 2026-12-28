"""Find the moments at which a safety-relevant event may start."""

import pandas as pd

from driving_events.constants import HARD_BRAKE, LOW_TTC_SECONDS


def rising_edges(active: pd.Series) -> pd.Series:
    """Mark the frames in which a condition becomes true."""
    return active & ~active.shift(1, fill_value=False)


def is_low_ttc(ttc: pd.Series) -> pd.Series:
    """Mark the frames with a TTC below 3 s; values of 0 or less count as no TTC."""
    return (ttc > 0) & (ttc < LOW_TTC_SECONDS)


def find_triggers(recording: pd.DataFrame) -> pd.DataFrame:
    """List every moment in a recording at which an event may start.

    A low time to collision counts only after the simulated tailgating has begun.
    Warnings and manual takeovers also count, although they do not define a class.

    Args:
        recording: One recording from ``logs.read_log``.

    Returns:
        A table with the columns ``frame`` and ``trigger`` in time order.
    """
    tailgating = recording["frame"] >= recording["tailgate_onset"]
    starts = {
        "collision": rising_edges(recording["collision"]),
        "hard_brake": rising_edges(recording["brake"] > HARD_BRAKE),
        "lane_event": recording["lane_message"],
        "low_ttc": rising_edges(is_low_ttc(recording["ttc"]) & tailgating),
        "takeover": rising_edges(recording["manual_control"]),
        "warning": rising_edges(recording["warning"]),
    }
    triggers = pd.concat(
        pd.DataFrame({"frame": recording.loc[start, "frame"], "trigger": name})
        for name, start in starts.items()
    )
    return triggers.sort_values(["frame", "trigger"], ignore_index=True)
