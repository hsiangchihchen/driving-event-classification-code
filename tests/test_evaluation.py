"""Tests for the scores, the bootstrap and the closer look at the errors."""

import unittest

import numpy as np

from driving_events.constants import FEATURE_SETS
from driving_events.evaluation.bootstrap import compare_with_intervals
from driving_events.evaluation.diagnostics import (
    class_contributions,
    collision_errors,
    leave_one_participant_out,
    merged_class_scores,
    score_with_difference,
)
from driving_events.evaluation.metrics import count_confusions, score_each_class


class ComparisonTest(unittest.TestCase):
    """Check the comparison of two classifiers on ten invented windows."""

    def setUp(self):
        """Let MantisV2 miss the collision of person P901 and raise a false alarm."""
        self.classes = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        self.people = np.array(["P901"] * 5 + ["P902"] * 5)
        wrong = self.classes.copy()
        wrong[3], wrong[9] = 4, 3
        self.predicted = {"engineered": self.classes, "mantis": wrong}
        self.probabilities = {
            name: 0.1 + 0.5 * np.eye(5)[numbers]
            for name, numbers in self.predicted.items()
        }

    def test_scores_of_each_class(self):
        """One of two collisions is found, and one of two collision alarms is true."""
        table = score_each_class(self.classes, self.predicted["mantis"])
        table = table.set_index("label")
        self.assertEqual(table["windows"].tolist(), [2] * 5)
        for metric in ("precision", "recall", "f1"):
            self.assertAlmostEqual(table.loc["collision", metric], 0.5)
            self.assertAlmostEqual(table.loc["lane_departure", metric], 1)

    def test_confusion_matrix(self):
        """The rows are labels: one collision is predicted as normal driving."""
        table = count_confusions(self.classes, self.predicted["mantis"])
        counts = table.set_index("label")
        self.assertEqual(counts.loc["collision"].tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(counts.loc["close_following"].tolist(), [2, 0, 0, 0, 0])

    def test_collision_errors(self):
        """One collision is missed and one false alarm is raised."""
        errors = collision_errors(self.classes, self.predicted).set_index("features")
        self.assertEqual(errors.loc["engineered"].tolist(), [2, 0, 0, 0])
        self.assertEqual(errors.loc["mantis"].tolist(), [1, 1, 1, 0])

    def test_contributions_match_the_difference(self):
        """The contributions of the five classes add up to the difference."""
        parts = class_contributions(self.classes, self.predicted)
        scores = score_with_difference(self.classes, self.predicted)
        difference = scores.set_index("metric")["difference"]
        self.assertAlmostEqual(parts["macro_f1"].sum(), difference["macro_f1"])

    def test_missing_class(self):
        """Without P901's and P902's collisions, only the accuracy can be compared."""
        kept = self.classes != 3
        classes = self.classes[kept]
        predicted = {name: values[kept] for name, values in self.predicted.items()}
        for table in (
            score_with_difference(classes, predicted),
            merged_class_scores(classes, predicted),
        ):
            differences = table.set_index("metric")["difference"]
            missing = differences.index[differences.isna()].tolist()
            self.assertEqual(missing, ["macro_f1", "balanced_accuracy"])
        parts = class_contributions(classes, predicted).set_index("label")
        self.assertTrue(parts.loc["collision"].isna().all())
        # MantisV2 calls one of two normal windows a collision: recall 0.5 instead of 1.
        contribution = parts.loc["normal_driving", "balanced_accuracy"]
        self.assertAlmostEqual(contribution, -0.5 / 5)

    def test_leave_one_participant_out(self):
        """Each row leaves out one person, so one error remains in each."""
        table = leave_one_participant_out(self.classes, self.people, self.predicted)
        self.assertEqual(table["left_out"].tolist(), ["P901", "P902"])
        np.testing.assert_allclose(table["accuracy"], -0.2)

    def test_one_participant_is_not_enough(self):
        """Without a second person there is nothing to resample."""
        one_person = np.repeat("P901", 10)
        with self.assertRaisesRegex(ValueError, "at least two participants"):
            compare_with_intervals(self.classes, one_person, {})

    def test_bootstrap_of_the_difference(self):
        """MantisV2 makes one more error per person, so its accuracy is 0.2 lower."""
        table = compare_with_intervals(self.classes, self.people, self.probabilities)
        table = table.set_index(["metric", "features"])
        accuracy = table.loc[("accuracy", "difference")]
        np.testing.assert_allclose(accuracy, -0.2)
        macro_f1 = table.loc[("macro_f1", "difference")]
        self.assertLess(macro_f1["lower"], macro_f1["upper"])

    def test_bootstrap_of_equal_classifiers(self):
        """Two equal classifiers differ by exactly zero in every replicate."""
        same = dict.fromkeys(FEATURE_SETS, self.probabilities["mantis"])
        table = compare_with_intervals(self.classes, self.people, same)
        difference = table[table["features"] == "difference"]
        for column in ("estimate", "lower", "upper"):
            self.assertTrue((difference[column] == 0).all())
        others = table[table["features"] != "difference"]
        self.assertTrue((others["lower"] <= others["estimate"]).all())
        self.assertTrue((others["estimate"] <= others["upper"]).all())


if __name__ == "__main__":
    unittest.main()
