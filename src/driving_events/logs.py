"""Read the participant table and the simulator logs."""

from math import inf
from pathlib import Path

import numpy as np
import pandas as pd

from driving_events.constants import SCENARIOS, SPLITS

# Column in the log -> name used in this package. See docs/data_format.md.
NUMBER_COLUMNS = {
    "Timestep": "frame",
    "Tailgate_Onset": "tailgate_onset",
    "TTC": "ttc",
    "Brake_Contr": "brake",
    "Throttle_Contr": "throttle",
    "Steer_Contr": "steering",
    "Veh_Speed": "speed",
    "Roll_Deg": "roll",
    "Pitch_Deg": "pitch",
    "Yaw_Deg": "yaw",
}
FLAG_COLUMNS = {
    "Warning": "warning",
    "Driver_TO": "manual_control",
    "Collision": "collision",
    "Sim_End": "ended",
}
LOG_COLUMNS = [
    "Participant",
    "Scenario_Name",
    "Lane_Inv",
    *NUMBER_COLUMNS,
    *FLAG_COLUMNS,
]

# Texts that stand for "no lane event" when windows are sampled and labelled, in any mix
# of upper and lower case.
NO_LANE_EVENT = ("nan", "none", "false", "0", "no")

# The simulator logs this TTC if there is no vehicle ahead.
NO_TTC = 1000.0

# Values outside these ranges point to a wrong unit or a damaged log. The limits of yaw
# leave room for rounding.
VALID_RANGES = {
    "brake": (0, 1),
    "throttle": (0, 1),
    "steering": (-1, 1),
    "speed": (0, inf),
    "yaw": (-180.0001, 180.0001),
}


def participant_number(participant: str) -> int:
    """Return the number in a participant ID, for example 901 for ``P901``."""
    if not participant.startswith("P") or not participant[1:].isdigit():
        raise ValueError(f"Participant IDs must look like 'P901', not {participant!r}")
    return int(participant[1:])


def check_columns(table: pd.DataFrame, needed: list[str], path: Path) -> None:
    """Raise an error that names the columns which a table lacks."""
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")


def read_participants(path: Path) -> pd.DataFrame:
    """Read the table that gives the split and the log file of each participant.

    Args:
        path: CSV file with the columns ``participant``, ``split`` and ``log_file``.

    Returns:
        One row per participant, sorted by participant number.
    """
    table = pd.read_csv(path, dtype=str)
    check_columns(table, ["participant", "split", "log_file"], path)
    if table["participant"].duplicated().any():
        raise ValueError(f"{path} lists a participant more than once")
    unknown = set(table["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits in {path}: {unknown}")
    order = table["participant"].map(participant_number).argsort()
    return table.iloc[order].reset_index(drop=True)


def read_log(path: Path, participant: str) -> dict[str, pd.DataFrame]:
    """Read one participant's log.

    Args:
        path: CSV file with the columns described in ``docs/data_format.md``.
        participant: ID that the log must belong to.

    Returns:
        One cleaned recording per scenario; see ``clean_recording``.
    """
    check_columns(pd.read_csv(path, nrows=0), LOG_COLUMNS, path)
    log = pd.read_csv(path, usecols=LOG_COLUMNS, low_memory=False)
    found = set(log["Participant"].astype(str).str.strip())
    if found != {participant}:
        raise ValueError(f"{path} must belong to {participant}, not to {found}")

    scenario_names = log["Scenario_Name"].astype(str).str.strip()
    recordings = {}
    for scenario in SCENARIOS:
        rows = log[scenario_names == scenario]
        if rows.empty:
            raise ValueError(f"{path} has no rows for scenario {scenario}")
        try:
            recordings[scenario] = clean_recording(rows)
        except ValueError as error:
            raise ValueError(f"{path}, scenario {scenario}: {error}") from error
    return recordings


def clean_recording(rows: pd.DataFrame) -> pd.DataFrame:
    """Convert the log rows of one scenario into a clean recording.

    The recording stops one frame before ``Sim_End`` first becomes true. If this
    never happens, all frames are kept. The frames after the end are checked as well.

    Args:
        rows: Rows of one scenario with the original column names.

    Returns:
        One row per frame with the short column names defined in this module and two
        extra columns. ``lane_message`` is true in each frame with a new lane text; this
        opens an event window. ``lane_event`` is used for sampling and labelling. It
        ignores upper and lower case and the texts in ``NO_LANE_EVENT``.
    """
    if to_number(rows["Timestep"]).isna().any():
        raise ValueError("Timestep has empty cells or text")
    for column in ("Warning", "Driver_TO", "Collision"):
        if rows[column].isna().any():
            raise ValueError(f"{column} has empty cells")
    rows = rows.sort_values("Timestep", key=to_number)
    recording = pd.DataFrame(
        {name: to_number(rows[column]) for column, name in NUMBER_COLUMNS.items()}
    )
    for column, name in FLAG_COLUMNS.items():
        recording[name] = to_flag(rows[column])
    lane_text = rows["Lane_Inv"].fillna("").astype(str).str.strip()
    recording["lane_message"] = new_messages(lane_text)
    lane_text = lane_text.str.lower()
    recording["lane_event"] = new_messages(
        lane_text.mask(lane_text.isin(NO_LANE_EVENT), "")
    )

    check_frames(recording)
    ended = recording.pop("ended").cummax()
    if ((recording["ttc"] < NO_TTC) | recording["warning"])[ended].any():
        raise ValueError("TTC or warning logged after the end of the simulation")
    recording = recording[~ended].reset_index(drop=True)
    if recording.empty:
        raise ValueError("no frames before the end of the simulation")

    tailgate_onsets = recording["tailgate_onset"].dropna().unique()
    if len(tailgate_onsets) != 1:
        raise ValueError("Tailgate_Onset must have exactly one value")
    return recording.assign(tailgate_onset=tailgate_onsets[0]).astype({"frame": int})


def to_number(values: pd.Series) -> pd.Series:
    """Convert a column to numbers; text becomes a missing value."""
    return pd.to_numeric(values, errors="coerce")


def to_flag(values: pd.Series) -> pd.Series:
    """Convert logged true/false or 1/0 values to booleans; empty means false."""
    text = values.astype("string").str.strip().str.lower()
    true, false = ("true", "1", "1.0"), ("false", "0", "0.0")
    unknown = values.notna() & ~text.isin([*true, *false])
    if unknown.any():
        value = values[unknown].iloc[0]
        raise ValueError(f"{values.name} must be true or false, not {value!r}")
    return text.isin(true)


def new_messages(text: pd.Series) -> pd.Series:
    """Mark the frames in which a text appears or changes; empty means none."""
    return text.ne("") & text.ne(text.shift(1, fill_value=""))


def check_frames(recording: pd.DataFrame) -> None:
    """Raise an error if frames or signal values are missing.

    The frames must have the numbers 1, 2, 3 and so on.
    """
    for name in NUMBER_COLUMNS.values():
        if name != "tailgate_onset" and not np.isfinite(recording[name]).all():
            raise ValueError(f"{name} has empty cells, text or infinite values")
    expected = np.arange(1, len(recording) + 1)
    wrong = recording.loc[recording["frame"] != expected, "frame"]
    if not wrong.empty:
        raise ValueError(f"frames are missing or repeated near frame {wrong.iloc[0]:g}")


def check_ranges(window: pd.DataFrame) -> None:
    """Raise an error if a window has values outside ``VALID_RANGES``."""
    for name, (low, high) in VALID_RANGES.items():
        if not window[name].between(low, high).all():
            raise ValueError(f"{name} has values outside {low} to {high}")
