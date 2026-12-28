"""Tests for the files that the scripts share."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from driving_events.constants import CLASSES
from driving_events.dataset import check_split, load_split, save_values


class CheckSplitTest(unittest.TestCase):
    """Check that incomplete splits are not used."""

    def setUp(self):
        """Give each of two people one included window of every class."""
        self.windows = pd.DataFrame(
            {
                "split": "test",
                "participant": ["P901"] * 5 + ["P902"] * 5,
                "label": list(CLASSES) * 2,
                "included": True,
            }
        )

    def test_complete_split_is_accepted(self):
        """Nothing happens if every class and every person has a window."""
        check_split(self.windows, "test")

    def test_missing_class_is_rejected(self):
        """Withheld windows do not count."""
        self.windows.loc[self.windows["label"] == "collision", "included"] = False
        with self.assertRaisesRegex(ValueError, "no included window of .*collision"):
            check_split(self.windows, "test")

    def test_missing_participant_is_rejected(self):
        """A person whose windows are all withheld is named."""
        self.windows.loc[self.windows["participant"] == "P902", "included"] = False
        with self.assertRaisesRegex(ValueError, "no included window of .*P902"):
            check_split(self.windows, "test")

    def test_loading_a_split_includes_the_check(self):
        """Training and scoring both load their windows with this function."""
        self.windows["window_id"] = [f"window_{number}" for number in range(10)]
        with TemporaryDirectory() as name:
            folder = Path(name)
            self.windows.to_csv(folder / "windows.csv", index=False)
            save_values(folder / "engineered.npz", self.windows, np.eye(10))
            windows, features = load_split(folder, "test")
            self.assertEqual(windows["class_number"].tolist(), [0, 1, 2, 3, 4] * 2)
            self.assertEqual(features["engineered"].shape, (10, 10))

            self.windows.loc[5:, "included"] = False
            self.windows.to_csv(folder / "windows.csv", index=False)
            with self.assertRaisesRegex(ValueError, "no included window of .*P902"):
                load_split(folder, "test")


if __name__ == "__main__":
    unittest.main()
