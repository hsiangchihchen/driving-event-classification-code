"""Hand-made recordings that the tests share."""

import pandas as pd


def quiet_recording(frames: int = 1000) -> pd.DataFrame:
    """Return a recording of steady driving in which nothing happens."""
    return pd.DataFrame(
        {
            "frame": range(1, frames + 1),
            "tailgate_onset": 1,
            "ttc": 1000.0,
            "brake": 0.0,
            "throttle": 0.4,
            "steering": 0.0,
            "speed": 58.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "warning": False,
            "manual_control": False,
            "collision": False,
            "lane_message": False,
            "lane_event": False,
        }
    )


def change(recording: pd.DataFrame, signal: str, first: int, last: int, value) -> None:
    """Set a signal to a value from frame ``first`` to frame ``last``.

    A lane event always comes with a lane message.
    """
    signals = ["lane_event", "lane_message"] if signal == "lane_event" else signal
    recording.loc[recording["frame"].between(first, last), signals] = value
