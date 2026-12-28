"""Build the table of labelled windows and collect their input signals."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from driving_events.constants import CLASSES, SPLITS, WINDOW_FRAMES
from driving_events.features.channels import input_signals
from driving_events.logs import (
    check_ranges,
    participant_number,
    read_log,
    to_flag,
)
from driving_events.preprocessing.event_windows import place_event_windows
from driving_events.preprocessing.label_rules import (
    EVIDENCE_COLUMNS,
    find_evidence,
    label_window,
    mark_onsets,
)
from driving_events.preprocessing.normal_windows import sample_normal_windows
from driving_events.preprocessing.triggers import find_triggers


def build_windows(
    participants: pd.DataFrame, log_folder: Path
) -> tuple[pd.DataFrame, np.ndarray]:
    """Take the labelled windows from the recordings of all participants.

    Args:
        participants: Table from ``logs.read_participants``.
        log_folder: Folder that contains the log files.

    Returns:
        The window table described in ``docs/data_format.md``, and the input signals
        as an array of shape (windows, 6, 160) with the same row order.
    """
    rows, signals = [], []
    for person in participants.itertuples():
        recordings = read_log(Path(log_folder) / person.log_file, person.participant)
        for scenario, recording in recordings.items():
            try:
                cut = list(cut_windows(recording))
            except ValueError as error:
                raise ValueError(
                    f"{person.participant}, scenario {scenario}: {error}"
                ) from error
            for number, place, window in cut:
                rows.append(
                    {
                        "window_id": f"{person.participant}_{scenario}_{number}",
                        "participant": person.participant,
                        "split": person.split,
                        "scenario": scenario,
                        **place,
                        **find_evidence(window),
                        "has_manual_control": window["manual_control"].any(),
                        **label_window(
                            window, place["anchor_frame"], place["source"]
                        ),
                    }
                )
                signals.append(input_signals(window))
    if not any(row["source"] == "event" for row in rows):
        raise ValueError("The logs contain no complete event window")
    without = set(participants["participant"]) - {row["participant"] for row in rows}
    if without:
        raise ValueError(f"No complete window for the participants {sorted(without)}")

    frame_columns = {"anchor_frame": "Int64", "onset_frame": "Int64"}
    windows = pd.DataFrame(rows).astype(frame_columns)
    order = study_order(windows)
    return windows.iloc[order].reset_index(drop=True), np.stack(signals)[order]


def cut_windows(
    recording: pd.DataFrame,
) -> Iterator[tuple[str, dict, pd.DataFrame]]:
    """Find all windows that lie completely inside a recording.

    Yields:
        For each window its number in the recording (``E001`` for events, ``N001``
        for sampled normal driving), its place, and its 160 rows.
    """
    triggers = find_triggers(recording)
    if triggers.empty:
        raise ValueError("the recording has no trigger, so it cannot be used")
    events = place_event_windows(triggers)
    normal = sample_normal_windows(recording, events)
    rows = mark_onsets(recording).set_index("frame", drop=False)

    for source, letter, places in (("event", "E", events), ("sampled", "N", normal)):
        for number, place in enumerate(places.to_dict("records"), start=1):
            window = rows.loc[place["start_frame"] : place["end_frame"]]
            if len(window) == WINDOW_FRAMES:
                check_ranges(window)
                yield f"{letter}{number:03d}", {"source": source, **place}, window


def study_order(windows: pd.DataFrame) -> np.ndarray:
    """Return the row order that the study used.

    XGBoost grows each tree on a random subset of rows, so the trained models depend
    on this order. Windows with several class-defining signals come first, then those
    with none, those with one, and the sampled normal windows. Within these groups the
    order is split, participant, scenario and time.
    """
    is_event = windows["source"] == "event"
    signals_present = windows[list(EVIDENCE_COLUMNS)].sum(axis=1)
    groups = [
        is_event & (signals_present > 1),
        is_event & (signals_present == 0),
        is_event & (signals_present == 1),
        ~is_event,
    ]
    keys = pd.DataFrame(
        {
            "group": np.select(groups, range(4)),
            "split": windows["split"].map(SPLITS.index),
            "participant": windows["participant"].map(participant_number),
            "scenario": windows["scenario"],
            "start_frame": windows["start_frame"],
        }
    )
    return keys.sort_values(list(keys)).index.to_numpy()


def apply_review(windows: pd.DataFrame, reviewed: pd.DataFrame) -> None:
    """Include or withhold windows as decided in a separate review.

    Only the column ``included`` changes. Labels and onsets stay as they are, so a
    window without a class cannot be included.

    Args:
        windows: Window table from ``build_windows``; it is changed in place.
        reviewed: Table with the columns ``window_id`` and ``included``.
    """
    unknown = set(reviewed["window_id"]) - set(windows["window_id"])
    if unknown:
        raise ValueError(f"Reviewed windows that do not exist: {sorted(unknown)}")
    if reviewed["included"].isna().any():
        raise ValueError("Each reviewed window needs a decision (true or false)")
    decisions = to_flag(reviewed["included"])
    for window_id, included in zip(reviewed["window_id"], decisions):
        windows.loc[windows["window_id"] == window_id, "included"] = included

    without_class = windows["included"] & ~windows["label"].isin(CLASSES)
    if without_class.any():
        names = windows.loc[without_class, "window_id"].tolist()
        raise ValueError(f"Windows without a class cannot be included: {names}")
