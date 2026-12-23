"""Synthetic checks of batch 15 (explanation checks and electrode removal), without EEG data."""

import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import datasets, prepare_covariances


def fake_epochs(samples=1001, sampling_rate=250.0):
    """Stand-in for MNE epochs: 4 trials and 3 channels of noise, in volts."""
    signals = 1e-5 * np.random.default_rng(0).standard_normal((4, 3, samples))
    events = np.column_stack([np.arange(4), np.zeros(4, int), np.ones(4, int)])
    return types.SimpleNamespace(get_data=lambda: signals, ch_names=["C3", "Cz", "C4"], events=events,
                                 info={"sfreq": sampling_rate})


class WindowTests(unittest.TestCase):
    def test_the_two_windows_have_equal_counts_and_no_shared_sample(self):
        positions = np.arange(1001)[None, None, :]
        early = prepare_covariances.crop_window(positions, 250.0, (0.0, 2.0))
        late = prepare_covariances.crop_window(positions, 250.0, (2.0, 4.0))
        self.assertEqual(early.shape[-1], 500)
        self.assertEqual(late.shape[-1], 500)
        self.assertEqual((early.min(), early.max(), late.min(), late.max()), (0, 499, 500, 999))
        with self.assertRaises(ValueError):
            prepare_covariances.crop_window(positions, 250.0, (2.0, 5.0))

    def test_the_default_keeps_the_whole_epoch(self):
        epochs = fake_epochs()
        loaded = (epochs, np.array(["left_hand", "right_hand"] * 2), pd.DataFrame(
            {"session": ["0train"] * 4, "run": ["0"] * 4}))
        with patch("utilities.preprocessing.load_motor_imagery_epochs", return_value=loaded):
            whole, _ = prepare_covariances.subject_arrays(None, 1)
            early, _ = prepare_covariances.subject_arrays(None, 1, window=(0.0, 2.0))
        signals = epochs.get_data() * 1e6
        for arrays, part in ((whole, signals), (early, signals[..., :500])):
            centred = part[0] - part[0].mean(axis=1, keepdims=True)
            np.testing.assert_allclose(arrays["covariances"][0], centred @ centred.T / part.shape[-1])

    def test_window_datasets_use_the_source_of_bnci(self):
        for name, window in (("early", (0.0, 2.0)), ("late", (2.0, 4.0))):
            settings = datasets.settings(f"BNCI2014_001-{name}-window")
            self.assertEqual(settings.window, window)
            self.assertEqual(settings.moabb_name, "BNCI2014_001")
            self.assertEqual(settings.subjects, datasets.settings("BNCI2014_001").subjects)
        for name, settings in datasets.DATASETS.items():
            if not name.endswith("-window"):
                self.assertEqual(settings.window, ())


if __name__ == "__main__":
    unittest.main()
