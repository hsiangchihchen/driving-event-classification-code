"""Tests for finding, placing and labelling the windows."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from helpers import change, quiet_recording

from driving_events.constants import WINDOW_FRAMES
from driving_events.example_data import write_example_logs
from driving_events.features.channels import input_signals
from driving_events.logs import read_log, read_participants
from driving_events.preprocessing.event_windows import place_event_windows
from driving_events.preprocessing.label_rules import find_evidence, label_window
from driving_events.preprocessing.normal_windows import sample_normal_windows
from driving_events.preprocessing.triggers import find_triggers
from driving_events.preprocessing.windows import (
    apply_review,
    build_windows,
    cut_windows,
    study_order,
)


def label_first_event(recording: pd.DataFrame) -> dict:
    """Return the label of the first event window in a recording."""
    _, place, window = next(cut_windows(recording))
    return label_window(window, place["anchor_frame"], place["source"])


class EventWindowTest(unittest.TestCase):
    """Check triggers and the placement of event windows."""

    def test_window_reaches_from_5_s_before_to_3_s_after_the_anchor(self):
        """A trigger in frame 300 gives a window from frame 200 to 359."""
        recording = quiet_recording()
        change(recording, "brake", 300, 320, 0.9)
        event = place_event_windows(find_triggers(recording)).iloc[0]
        self.assertEqual(event["anchor_frame"], 300)
        self.assertEqual((event["start_frame"], event["end_frame"]), (200, 359))

    def test_triggers_up_to_2_s_apart_are_one_event(self):
        """A gap of 40 frames joins two triggers, a gap of 41 frames does not."""
        for gap, anchors in ((40, [300]), (41, [300, 341])):
            triggers = pd.DataFrame({"frame": [300, 300 + gap], "trigger": "warning"})
            events = place_event_windows(triggers)
            self.assertEqual(events["anchor_frame"].tolist(), anchors)

    def test_low_ttc_opens_a_window_only_during_tailgating(self):
        """A low TTC before the tailgating onset is not a trigger."""
        recording = quiet_recording()
        change(recording, "ttc", 300, 320, 2.0)
        self.assertEqual(find_triggers(recording)["trigger"].tolist(), ["low_ttc"])
        recording["tailgate_onset"] = 500
        self.assertTrue(find_triggers(recording).empty)

    def test_low_ttc_counts_in_the_frame_of_the_tailgating_onset(self):
        """A TTC that is already low then is a trigger in this frame."""
        recording = quiet_recording()
        change(recording, "ttc", 300, 320, 2.0)
        recording["tailgate_onset"] = 310
        self.assertEqual(find_triggers(recording)["frame"].tolist(), [310])

    def test_windows_beyond_the_recording_are_left_out(self):
        """An event in frame 50 has no complete window."""
        recording = quiet_recording(frames=300)
        change(recording, "warning", 50, 60, True)
        self.assertEqual(list(cut_windows(recording)), [])

    def test_a_recording_needs_a_trigger(self):
        """A recording in which nothing happens is rejected, as in the study."""
        with self.assertRaisesRegex(ValueError, "no trigger"):
            next(cut_windows(quiet_recording()))

    def test_values_out_of_range_are_rejected(self):
        """A brake input in percent raises an error."""
        recording = quiet_recording()
        change(recording, "brake", 300, 320, 80)
        with self.assertRaisesRegex(ValueError, "brake has values outside 0 to 1"):
            next(cut_windows(recording))


class LabelTest(unittest.TestCase):
    """Check the label rules on windows with an anchor in frame 300."""

    def setUp(self):
        """Start with steady driving; each test adds its own event."""
        self.recording = quiet_recording()

    def check(self, label: str, onset: int | None, included: bool = True) -> dict:
        """Compare the label of the first event window with the expectation."""
        result = label_first_event(self.recording)
        self.assertEqual(result["label"], label)
        self.assertEqual(result["onset_frame"], onset)
        self.assertEqual(result["included"], included, result["withheld_because"])
        return result

    def test_each_signal_gives_its_class(self):
        """Low TTC, hard braking, a lane event and a collision decide the class."""
        for signal, value, label in (
            ("ttc", 2.9, "close_following"),
            ("brake", 0.81, "abrupt_braking"),
            ("lane_event", True, "lane_departure"),
            ("collision", True, "collision"),
        ):
            with self.subTest(label):
                self.recording = quiet_recording()
                change(self.recording, signal, 300, 300, value)
                self.check(label, onset=300)

    def test_first_onset_wins(self):
        """Braking 1 s after a low TTC does not change the class."""
        change(self.recording, "ttc", 300, 340, 2.0)
        change(self.recording, "brake", 320, 340, 0.9)
        self.check("close_following", onset=300)

    def test_collision_has_priority(self):
        """A collision decides the class even if braking came first."""
        change(self.recording, "brake", 300, 340, 0.9)
        change(self.recording, "collision", 340, 345, True)
        self.check("collision", onset=340)

    def test_takeover_alone_is_normal_driving(self):
        """A takeover opens a window but is no event by itself."""
        change(self.recording, "manual_control", 300, 400, True)
        self.check("normal_driving", onset=None)

    def test_ttc_between_3_and_5_s_is_not_normal_driving(self):
        """Such a window stays without a class; a TTC above 5 s does not matter."""
        change(self.recording, "manual_control", 300, 400, True)
        for ttc in (3.0, 5.0):
            change(self.recording, "ttc", 310, 330, ttc)
            self.check("uncertain", onset=None, included=False)
        change(self.recording, "ttc", 310, 330, 5.1)
        self.check("normal_driving", onset=None)

    def test_several_collisions_are_withheld(self):
        """The first collision gives the onset, but the window is not used."""
        change(self.recording, "collision", 300, 305, True)
        change(self.recording, "collision", 320, 325, True)
        self.check("collision", onset=300, included=False)

    def test_events_that_began_earlier_are_withheld(self):
        """A collision or a low TTC in the first frame hides where it began."""
        for signal, value, label in (
            ("collision", True, "uncertain"),
            ("ttc", 2.0, "lane_departure"),
        ):
            with self.subTest(signal):
                recording = quiet_recording()
                change(recording, signal, 150, 230, value)
                change(recording, "lane_event", 300, 300, True)
                _, (_, place, window), *_ = cut_windows(recording)
                result = label_window(window, place["anchor_frame"], place["source"])
                self.assertEqual(result["label"], label)
                self.assertFalse(result["included"])
                self.assertFalse(find_evidence(window)["has_collision"])

    def test_simultaneous_onsets_are_withheld(self):
        """Two classes that start in the same frame are not resolved."""
        change(self.recording, "ttc", 300, 320, 2.0)
        change(self.recording, "brake", 300, 320, 0.9)
        result = self.check("uncertain", onset=None, included=False)
        self.assertEqual(
            result["withheld_because"], "two classes start in the same frame"
        )

    def test_second_event_of_another_class_is_withheld(self):
        """A lane event more than 2 s after braking makes the window ambiguous."""
        for lane_event, included in ((340, True), (341, False)):
            self.recording = quiet_recording()
            change(self.recording, "brake", 300, 310, 0.9)
            change(self.recording, "lane_event", lane_event, lane_event, True)
            self.check("abrupt_braking", onset=300, included=included)

    def test_onset_must_be_near_the_anchor(self):
        """An event that starts more than 2 s after the warning gives no label."""
        for frame, label in ((340, "abrupt_braking"), (341, "uncertain")):
            self.recording = quiet_recording()
            change(self.recording, "warning", 300, 300, True)
            change(self.recording, "brake", frame, frame + 10, 0.9)
            is_near = label != "uncertain"
            self.check(label, onset=frame if is_near else None, included=is_near)

    def test_labels_use_single_precision(self):
        """A brake input of exactly 0.8 is hard braking for the labels only."""
        change(self.recording, "brake", 299, 299, 0.8)
        change(self.recording, "brake", 300, 310, 0.9)
        self.assertEqual(find_triggers(self.recording)["frame"].tolist(), [300])
        self.check("abrupt_braking", onset=299)

    def test_disagreement_between_the_precisions_is_withheld(self):
        """The window is not used if only one precision shows a signal."""
        for signal, value, label, onset in (
            ("brake", 0.8, "abrupt_braking", 310),
            ("ttc", 2.99999999, "uncertain", None),
        ):
            with self.subTest(signal):
                self.recording = quiet_recording()
                change(self.recording, "warning", 300, 400, True)
                change(self.recording, signal, 310, 320, value)
                result = self.check(label, onset, included=False)
                self.assertIn("signals disagree", result["withheld_because"])

    def test_hard_braking_can_start_in_the_first_frame(self):
        """The log shows that it did not begin earlier, so its onset is visible."""
        change(self.recording, "brake", 200, 210, 0.9)
        change(self.recording, "lane_event", 300, 300, True)
        _, (_, place, window), *_ = cut_windows(self.recording)
        self.assertEqual(place["start_frame"], 200)
        result = label_window(window, place["anchor_frame"], place["source"])
        reason = result["withheld_because"]
        self.assertEqual(reason, "separate event of another class")

    def test_event_that_began_before_the_window_is_withheld(self):
        """The onset of braking is not visible if the window starts during it."""
        change(self.recording, "brake", 150, 230, 0.9)
        change(self.recording, "lane_event", 300, 300, True)
        _, (_, place, window), *_ = cut_windows(self.recording)
        result = label_window(window, place["anchor_frame"], place["source"])
        self.assertEqual(result["label"], "lane_departure")
        self.assertFalse(result["included"])


class NormalWindowTest(unittest.TestCase):
    """Check the sampling of normal driving.

    A warning in the first frame gives each recording an event that is out of the way.
    """

    def quiet_recording_with_event(self) -> pd.DataFrame:
        """Return 2,000 frames of steady driving after a short warning."""
        recording = quiet_recording(frames=2000)
        change(recording, "warning", 1, 1, True)
        return recording

    def sample(self, recording: pd.DataFrame) -> list[int]:
        """Return the first frames of the sampled windows."""
        events = place_event_windows(find_triggers(recording))
        return sample_normal_windows(recording, events)["start_frame"].tolist()

    def test_windows_lie_near_a_quarter_and_three_quarters(self):
        """If no event is near, the windows are centred on the two target positions."""
        starts = self.sample(self.quiet_recording_with_event())
        self.assertEqual([start + 79.5 for start in starts], [500.5, 1500.5])

    def test_unsuitable_places_are_not_sampled(self):
        """Each limit moves the first window away from the best place."""
        for signal, value, frames, is_allowed in (
            ("brake", 0.29, 1, True),
            ("brake", 0.3, 1, False),
            ("ttc", 7.0, 1, True),
            ("ttc", 6.9, 1, False),
            ("ttc", 0.0, 1, True),
            ("speed", 0.5, 16, True),
            ("speed", 0.5, 17, False),
            ("speed", 5.1, 400, True),
            ("speed", 5.0, 400, False),
            ("lane_event", True, 1, False),
        ):
            with self.subTest([signal, value, frames]):
                recording = self.quiet_recording_with_event()
                first = 500 - frames // 2
                change(recording, signal, first, first + frames - 1, value)
                events = place_event_windows(find_triggers(recording).head(1))
                starts = sample_normal_windows(recording, events)["start_frame"]
                self.assertEqual(421 in starts.tolist(), is_allowed)

    def test_the_place_farther_from_an_event_wins_a_tie(self):
        """With 1,959 frames, two starts are equally near to the first target."""
        for event_frame, start in ((150, 421), (850, 401)):
            recording = quiet_recording(frames=1959)
            change(recording, "warning", event_frame, event_frame, True)
            self.assertIn(start, self.sample(recording))

    def test_anchor_is_the_middle(self):
        """The middle lies between two frames; the even frame number is taken."""
        recording = self.quiet_recording_with_event()
        places = [place for _, place, _ in cut_windows(recording)]
        self.assertEqual([place["source"] for place in places], ["sampled"] * 2)
        self.assertEqual([place["anchor_frame"] for place in places], [500, 1500])

    def test_sampled_windows_must_be_normal_driving(self):
        """A sampled window with gentle braking is withheld."""
        recording = self.quiet_recording_with_event()
        change(recording, "brake", 500, 510, 0.1)
        result = label_first_event(recording)
        self.assertEqual(result["label"], "uncertain")
        self.assertIn("not normal driving", result["withheld_because"])

    def test_windows_keep_their_distance_from_events(self):
        """At least 2 s lie between a sampled window and an event window."""
        recording = quiet_recording(frames=2000)
        change(recording, "warning", 500, 510, True)
        for start in self.sample(recording):
            self.assertTrue(start > 559 + 40 or start + 159 < 400 - 40)

    def test_no_window_without_two_suitable_places(self):
        """If the automation drives long enough for only one window, none is taken."""
        recording = self.quiet_recording_with_event()
        change(recording, "manual_control", 1, 400, True)
        change(recording, "manual_control", 1000, 2000, True)
        self.assertEqual(len(self.sample(recording)), 2)
        change(recording, "manual_control", 800, 2000, True)
        self.assertEqual(self.sample(recording), [])


class BuildWindowsTest(unittest.TestCase):
    """Check the whole table on the artificial log of one participant."""

    def setUp(self):
        """Write the artificial logs to a temporary folder."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        write_example_logs(Path(folder.name))
        table = read_participants(Path(folder.name) / "participants.csv")
        self.participants = table.head(1)
        self.logs = Path(folder.name) / "logs"
        self.log_file = self.logs / table["log_file"].iloc[0]

    def test_signals_have_the_order_of_the_table(self):
        """The signals of each row come from the frames that the row names."""
        windows, signals = build_windows(self.participants, self.logs)
        self.assertEqual(signals.shape, (len(windows), 6, WINDOW_FRAMES))
        recordings = read_log(self.log_file, self.participants["participant"].iloc[0])
        for window, values in zip(windows.itertuples(), signals):
            rows = recordings[window.scenario]
            rows = rows[rows["frame"].between(window.start_frame, window.end_frame)]
            np.testing.assert_array_equal(values, input_signals(rows))

    def test_participants_without_a_window_are_named(self):
        """A person whose recordings are too short for a window raises an error."""
        log = pd.read_csv(self.log_file).query("Timestep <= 100")
        log.assign(Participant="P902", Warning=log["Timestep"] == 50, TTC=1000).to_csv(
            self.logs / "P902.csv", index=False
        )
        second = self.participants.assign(participant="P902", log_file="P902.csv")
        with self.assertRaisesRegex(ValueError, "No complete window.*P902"):
            build_windows(pd.concat([self.participants, second]), self.logs)

    def test_logs_without_an_event_window_are_rejected(self):
        """A trigger is needed in each recording, and one complete event window."""
        log = pd.read_csv(self.log_file)
        log = log.assign(TTC=1000, Brake_Contr=0, Lane_Inv="", Collision=False)
        log = log.assign(Driver_TO=False)
        for warning, message in (
            (False, "P901, scenario A: the recording has no trigger"),
            (log["Timestep"] == 1, "no complete event window"),
        ):
            with self.subTest(message):
                log.assign(Warning=warning).to_csv(self.log_file, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    build_windows(self.participants, self.logs)


class StudyOrderTest(unittest.TestCase):
    """Check the row order, on which the trained models depend."""

    def test_order_of_the_groups(self):
        """Several signals come first, then none, then one, then sampled windows."""
        windows = pd.DataFrame(
            {
                "source": ["sampled", "event", "event", "event"],
                "has_low_ttc": [False, True, False, True],
                "has_hard_brake": [False, False, False, True],
                "has_lane_event": False,
                "has_collision": False,
                "split": "train",
                "participant": "P901",
                "scenario": "A",
                "start_frame": [1, 200, 400, 600],
            }
        )
        self.assertEqual(study_order(windows).tolist(), [3, 2, 1, 0])


class ReviewTest(unittest.TestCase):
    """Check that decisions from a separate review are applied."""

    def setUp(self):
        """Create three windows, the last one without a class."""
        self.windows = pd.DataFrame(
            {
                "window_id": ["P901_A_E001", "P901_A_E002", "P901_A_E003"],
                "label": ["collision", "abrupt_braking", "uncertain"],
                "included": [True, False, False],
            }
        )

    def review(self, window_id: str, included: str | None) -> None:
        """Apply a review with one decision."""
        decision = {"window_id": [window_id], "included": [included]}
        apply_review(self.windows, pd.DataFrame(decision))

    def test_only_listed_windows_change(self):
        """A review can withhold one window and include another."""
        self.review("P901_A_E001", "false")
        self.review("P901_A_E002", "true")
        self.assertEqual(self.windows["included"].tolist(), [False, True, False])

    def test_impossible_decisions_are_rejected(self):
        """Unknown windows, unclear or missing decisions and missing classes fail."""
        for window_id, included in (
            ("P901_A_E009", "true"),
            ("P901_A_E001", "maybe"),
            ("P901_A_E001", None),
            ("P901_A_E003", "true"),
        ):
            with self.subTest([window_id, included]), self.assertRaises(ValueError):
                self.review(window_id, included)


if __name__ == "__main__":
    unittest.main()
