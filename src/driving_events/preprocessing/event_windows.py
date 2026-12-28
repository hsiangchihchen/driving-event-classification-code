"""Group nearby triggers into events and place one window around each event."""

import pandas as pd

from driving_events.constants import (
    FRAMES_BEFORE_ANCHOR,
    MERGE_GAP_FRAMES,
    WINDOW_FRAMES,
)


def place_event_windows(triggers: pd.DataFrame) -> pd.DataFrame:
    """Merge triggers into events and give each event a 160-frame window.

    A trigger joins the current event if it follows the previous trigger by at most
    ``MERGE_GAP_FRAMES``. The first trigger of an event is the anchor of its window.

    Args:
        triggers: Table from ``triggers.find_triggers``.

    Returns:
        One row per event with the columns ``start_frame``, ``end_frame``,
        ``anchor_frame`` and ``triggers`` (the kinds of triggers, joined by ``|``). A
        window may reach beyond the recording; ``windows.cut_windows`` leaves it out.
    """
    # A new event begins after each long gap, so counting these gaps numbers the events.
    begins_new_event = triggers["frame"].diff() > MERGE_GAP_FRAMES
    events = triggers.groupby(begins_new_event.cumsum())

    anchor = events["frame"].first()
    start = anchor - FRAMES_BEFORE_ANCHOR
    return pd.DataFrame(
        {
            "start_frame": start,
            "end_frame": start + WINDOW_FRAMES - 1,
            "anchor_frame": anchor,
            "triggers": events["trigger"].agg(lambda names: "|".join(names.unique())),
        }
    ).reset_index(drop=True)
