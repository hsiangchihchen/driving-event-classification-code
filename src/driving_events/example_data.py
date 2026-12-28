"""Create artificial logs so that the code can be tried without study data.

The signals are simple shapes with random noise. They were not derived from any
recording, and results on them say nothing about the study.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from driving_events.constants import SCENARIOS
from driving_events.logs import NO_TTC

PARTICIPANTS = {"train": 10, "validation": 3, "test": 3}
FRAMES = 2400
TAILGATING_FRAME = 700

# Each recording gets one event near each of these frames. The gaps between them
# leave room for normal driving at 25% and 75% of the recording.
EVENT_FRAMES = (900, 1300, 2200)
EVENT_SHARES = {"close": 0.3, "brake": 0.3, "lane": 0.25, "crash": 0.15}


def write_example_logs(folder: Path, seed: int = 1) -> None:
    """Write one log per invented participant and the matching participant table.

    Args:
        folder: Receives ``participants.csv`` and the folder ``logs``.
        seed: The same seed always gives the same logs.
    """
    random = np.random.default_rng(seed)
    log_folder = Path(folder) / "logs"
    log_folder.mkdir(parents=True, exist_ok=True)

    splits = [split for split, count in PARTICIPANTS.items() for _ in range(count)]
    people = []
    for number, split in enumerate(splits, start=901):
        participant = f"P{number}"
        log = pd.concat(
            make_recording(random).assign(Scenario_Name=scenario)
            for scenario in SCENARIOS
        )
        log.insert(0, "Participant", participant)
        log.to_csv(log_folder / f"{participant}.csv", index=False, float_format="%.5f")
        people.append((participant, split, f"{participant}.csv"))
    table = pd.DataFrame(people, columns=["participant", "split", "log_file"])
    table.to_csv(Path(folder) / "participants.csv", index=False)


def make_recording(random: np.random.Generator) -> pd.DataFrame:
    """Make one recording: steady automated driving with three random events."""
    noise = random.normal(size=(5, FRAMES))
    curve = 20 * np.sin(np.arange(FRAMES) / 800 + random.uniform(0, 6))
    recording = pd.DataFrame(
        {
            "Timestep": np.arange(1, FRAMES + 1),
            "Tailgate_Onset": TAILGATING_FRAME,
            "TTC": NO_TTC,
            "Brake_Contr": 0.0,
            "Throttle_Contr": np.clip(0.45 + 0.02 * noise[0], 0, 1),
            "Steer_Contr": 0.01 * noise[1],
            "Veh_Speed": 58 + 0.3 * noise[2],
            "Roll_Deg": 0.05 * noise[3],
            "Pitch_Deg": 0.05 * noise[4],
            "Yaw_Deg": curve,
            "Warning": False,
            "Driver_TO": False,
            "Collision": False,
            "Sim_End": np.arange(FRAMES) >= FRAMES - 5,
            "Lane_Inv": "",
        }
    )
    kinds = random.choice(list(EVENT_SHARES), size=3, p=list(EVENT_SHARES.values()))
    for frame, kind in zip(EVENT_FRAMES, kinds):
        add_event(recording, kind, frame + random.integers(-50, 51), random)
    recording["Steer_Contr"] = recording["Steer_Contr"].clip(-1, 1)
    recording["Veh_Speed"] = recording["Veh_Speed"].clip(lower=0)
    return recording


def add_event(
    recording: pd.DataFrame, kind: str, start: int, random: np.random.Generator
) -> None:
    """Change the signals of ``recording`` so that an event starts at row ``start``.

    The driver takes over shortly before the event and steers less steadily than the
    automation. ``close`` lowers the time to collision, ``brake`` presses the brake,
    ``lane`` swerves over a lane marking and ``crash`` slows the vehicle abruptly. The
    strength varies so much that some events look alike in the vehicle signals.
    """
    length = random.integers(60, 90)
    rows = slice(start, start + length - 1)
    pulse = np.sin(np.linspace(0, np.pi, length))
    strength = random.uniform(0.1, 1.2)

    manual = slice(start - random.integers(5, 30), rows.stop)
    recording.loc[manual, "Driver_TO"] = True
    recording.loc[manual, "Steer_Contr"] *= 4
    if kind == "close":
        recording.loc[rows, "TTC"] = 4 - 2 * pulse
        recording.loc[rows, "Veh_Speed"] -= 8 * strength * pulse
        recording.loc[rows, "Pitch_Deg"] -= 0.4 * strength * pulse
    elif kind == "brake":
        recording.loc[rows, "Brake_Contr"] = np.minimum(1.3 * pulse, 1)
        recording.loc[rows, "Veh_Speed"] -= 20 * strength * pulse
        recording.loc[rows, "Pitch_Deg"] -= 1.2 * strength * pulse
    elif kind == "lane":
        swerve = np.sin(np.linspace(0, 2 * np.pi, length))
        recording.loc[rows, "Steer_Contr"] += 0.15 * strength * swerve
        recording.loc[rows, "Yaw_Deg"] += 4 * strength * pulse
        recording.loc[rows, "Roll_Deg"] += 0.8 * strength * pulse
        recording.loc[start + 20 : start + 25, "Lane_Inv"] = "Crossed line"
    elif kind == "crash":
        shaking = random.normal(size=length)
        recording.loc[rows, "Veh_Speed"] -= 45 * strength * np.sqrt(pulse)
        recording.loc[rows, "Roll_Deg"] += 2 * strength * pulse * shaking
        recording.loc[start : start + 10, "Collision"] = True
