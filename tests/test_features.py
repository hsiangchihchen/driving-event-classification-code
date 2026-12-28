"""Tests for the input signals and the engineered features."""

import unittest

import numpy as np
from helpers import quiet_recording

from driving_events.constants import CHANNELS
from driving_events.features.channels import input_signals
from driving_events.features.engineered import engineered_features


class InputSignalTest(unittest.TestCase):
    """Check the six input signals of a window."""

    def test_angles_start_at_zero_and_yaw_does_not_jump(self):
        """Turning from 179 to -179 degrees is a change of 2 degrees."""
        window = quiet_recording(frames=160)
        window["roll"] = 1.5
        window["yaw"] = [179.0] * 80 + [-179.0] * 80
        signals = dict(zip(CHANNELS, input_signals(window)))
        self.assertTrue((signals["relative_roll"] == 0).all())
        np.testing.assert_allclose(signals["relative_yaw"][[0, -1]], [0, 2], atol=1e-4)


class EngineeredFeatureTest(unittest.TestCase):
    """Check the nine statistics on a signal for which they are easy to work out."""

    def test_statistics_of_a_straight_line(self):
        """A signal that rises by 1 per frame rises by 20 per second."""
        signals = np.tile(np.arange(160, dtype=np.float32), (1, len(CHANNELS), 1))
        features = engineered_features(signals)
        self.assertEqual(features.shape, (1, 54))
        expected = {
            "mean": 79.5,
            "standard_deviation": np.sqrt((160**2 - 1) / 12),
            "minimum": 0,
            "maximum": 159,
            "range": 159,
            "change": 159,
            "mean_step": 1,
            "maximum_step": 1,
            "slope": 20,
        }
        for name, value in expected.items():
            self.assertAlmostEqual(features[f"speed_{name}"][0], value, places=4)


if __name__ == "__main__":
    unittest.main()
