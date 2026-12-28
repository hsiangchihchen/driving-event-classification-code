"""Tests for reading the simulator logs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from driving_events.constants import SCENARIOS
from driving_events.example_data import make_recording, write_example_logs
from driving_events.logs import (
    clean_recording,
    new_messages,
    read_log,
    read_participants,
    to_flag,
)


class CleanRecordingTest(unittest.TestCase):
    """Check how the rows of one scenario are cleaned."""

    def setUp(self):
        """Create one artificial recording with its original column names."""
        self.rows = make_recording(np.random.default_rng(0))

    def test_recording_stops_before_simulation_end(self):
        """The last frame is the one before Sim_End becomes true."""
        self.rows["Sim_End"] = self.rows["Timestep"] == 1001
        self.assertEqual(clean_recording(self.rows)["frame"].iloc[-1], 1000)

    def test_recording_without_end_marker_is_kept_whole(self):
        """All frames stay if Sim_End never becomes true."""
        self.rows["Sim_End"] = False
        self.assertEqual(len(clean_recording(self.rows)), len(self.rows))

    def test_lane_events_ignore_case_and_texts_without_an_event(self):
        """Each new text is a message, but only some messages are lane events."""
        texts = [np.nan, "None ", "Solid", " solid", "0", "solid", "solid", "False"]
        messages = [False, True, True, True, True, True, False, True]
        events = [False, False, True, False, False, True, False, False]
        self.rows["Lane_Inv"] = texts + [""] * (len(self.rows) - len(texts))
        recording = clean_recording(self.rows).head(len(texts))
        self.assertEqual(recording["lane_message"].tolist(), messages)
        self.assertEqual(recording["lane_event"].tolist(), events)

    def test_empty_cells_of_the_tailgating_onset_are_filled(self):
        """The one value of the recording is used for all frames."""
        self.rows.loc[5:20, "Tailgate_Onset"] = np.nan
        self.assertEqual(clean_recording(self.rows)["tailgate_onset"].nunique(), 1)

    def test_frames_after_the_end_are_checked(self):
        """After the end there must be no TTC, no warning and no missing value."""
        for column, value, message in (
            ("TTC", 2.0, "after the end of the simulation"),
            ("Warning", True, "after the end of the simulation"),
            ("Veh_Speed", np.nan, "speed has empty cells"),
        ):
            with self.subTest(column):
                rows = self.rows.copy()
                rows.loc[rows.index[-1], column] = value
                with self.assertRaisesRegex(ValueError, message):
                    clean_recording(rows)

    def test_damaged_recordings_are_rejected(self):
        """Missing frames, missing values and text raise an error."""
        for column, value, message in (
            ("Timestep", 9, "repeated near frame"),
            ("Timestep", 11.5, "repeated near frame"),
            ("Timestep", "x", "Timestep has empty cells or text"),
            ("TTC", np.nan, "ttc has empty cells"),
            ("TTC", "none", "ttc has empty cells, text"),
            ("Warning", "yes", "Warning must be true or false"),
            ("Warning", None, "Warning has empty cells"),
            ("Tailgate_Onset", 5, "exactly one value"),
        ):
            with self.subTest(message):
                rows = self.rows.astype({column: object})
                rows.loc[10, column] = value
                with self.assertRaisesRegex(ValueError, message):
                    clean_recording(rows)


class ColumnConversionTest(unittest.TestCase):
    """Check the conversion of single columns."""

    def test_flags(self):
        """True and 1 become true, empty cells become false."""
        values = pd.Series(["True", "1", "false", 0, None])
        self.assertEqual(to_flag(values).tolist(), [True, True, False, False, False])
        with self.assertRaises(ValueError):
            to_flag(pd.Series(["maybe"]))

    def test_only_new_messages_count(self):
        """A message counts once, and again if its text changes."""
        messages = pd.Series(["", "broken", "broken", "solid", "", "solid"])
        expected = [False, True, False, True, False, True]
        self.assertEqual(new_messages(messages).tolist(), expected)


class FileTest(unittest.TestCase):
    """Check reading from files."""

    def test_example_logs_can_be_read(self):
        """The first example log has all scenarios of the right participant."""
        with tempfile.TemporaryDirectory() as folder:
            write_example_logs(Path(folder))
            participants = read_participants(Path(folder) / "participants.csv")
            person = participants.iloc[0]
            path = Path(folder) / "logs" / person["log_file"]
            recordings = read_log(path, person["participant"])
            self.assertEqual(tuple(recordings), SCENARIOS)
            with self.assertRaisesRegex(ValueError, "must belong to P999"):
                read_log(path, "P999")

    def test_errors_name_the_file_and_the_scenario(self):
        """A gap in the frame numbers can be found with the error message."""
        last = SCENARIOS[-1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "P901.csv"
            log = pd.concat(
                make_recording(np.random.default_rng(0)).assign(Scenario_Name=name)
                for name in SCENARIOS
            )
            log["Participant"] = "P901"
            gap = (log["Scenario_Name"] == last) & (log["Timestep"] == 500)
            log[~gap].to_csv(path, index=False)
            message = f"P901.csv, scenario {last}.*frame 501"
            with self.assertRaisesRegex(ValueError, message):
                read_log(path, "P901")

    def test_missing_columns_are_named(self):
        """The error for an incomplete table says which columns it lacks."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "participants.csv"
            pd.DataFrame({"participant": ["P901"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "split.*log_file"):
                read_participants(path)


if __name__ == "__main__":
    unittest.main()
