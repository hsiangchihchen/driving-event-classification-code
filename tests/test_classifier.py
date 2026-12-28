"""Tests for the choice of settings and the training of the classifiers."""

import unittest

import numpy as np

from driving_events.models.classifier import (
    SETTINGS_GRID,
    best_settings,
    class_weights,
    cross_validate,
    fit_classifier,
    predict_probabilities,
)


class ClassifierTest(unittest.TestCase):
    """Check training on random features in which the class is easy to see."""

    def setUp(self):
        """Create ten people with two windows of each class."""
        random = np.random.default_rng(0)
        self.classes = np.tile(np.arange(5), 20)
        self.people = np.repeat([f"P{number}" for number in range(901, 911)], 10)
        noise = random.normal(scale=0.3, size=(100, 3))
        self.features = (noise + self.classes[:, None]).astype(np.float32)

    def test_each_class_has_the_same_total_weight(self):
        """A rare class gets larger weights."""
        classes = np.array([0] * 10 + [1] * 5 + [2] * 2 + [3] * 2 + [4])
        totals = np.bincount(classes, weights=class_weights(classes))
        np.testing.assert_allclose(totals, 4, rtol=1e-6)

    def test_probabilities_add_up_to_one(self):
        """The trained model returns a probability for each of the five classes."""
        model = fit_classifier(self.features, self.classes, SETTINGS_GRID[0], seed=1)
        probabilities = predict_probabilities(model, self.features)
        self.assertEqual(probabilities.shape, (100, 5))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    def test_settings_are_ranked_by_macro_f1(self):
        """The best setting comes first and is one of the eight in the grid."""
        comparison = cross_validate(self.features, self.classes, self.people)
        self.assertEqual(len(comparison), 8)
        self.assertTrue(comparison["macro_f1"].is_monotonic_decreasing)
        self.assertIn(best_settings(comparison), SETTINGS_GRID)

    def test_too_little_data_is_rejected(self):
        """Every class and at least five participants are needed for training."""
        with self.assertRaisesRegex(ValueError, "no windows of .*collision"):
            class_weights(np.array([0, 1, 2, 4]))
        four_people = np.repeat(["P901", "P902", "P903", "P904"], 25)
        with self.assertRaisesRegex(ValueError, "at least 5 participants"):
            cross_validate(self.features, self.classes, four_people)

    def test_each_fold_needs_all_classes(self):
        """Collisions of only three people cannot be in all five folds."""
        classes = self.classes.copy()
        classes[30:][classes[30:] == 3] = 4
        with self.assertRaisesRegex(ValueError, "every part of each fold"):
            cross_validate(self.features, classes, self.people)


if __name__ == "__main__":
    unittest.main()
