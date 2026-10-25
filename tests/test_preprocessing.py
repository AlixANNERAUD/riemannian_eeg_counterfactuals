import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from utilities.preprocessing import load_motor_imagery_epochs


class PreprocessingTests(unittest.TestCase):
    def test_load_motor_imagery_epochs_uses_requested_settings(self):
        dataset = object()
        epochs = object()
        labels = ["left_hand", "right_hand"]
        metadata = pd.DataFrame(
            {"subject": [1, 1]}, index=[10, 20]
        )
        paradigm = Mock()
        paradigm.get_data.return_value = (epochs, labels, metadata)
        constructor = Mock(return_value=paradigm)
        moabb = types.ModuleType("moabb")
        paradigms = types.ModuleType("moabb.paradigms")
        paradigms.FilterBankMotorImagery = constructor
        moabb.paradigms = paradigms

        with patch.dict(sys.modules, {"moabb": moabb, "moabb.paradigms": paradigms}):
            result = load_motor_imagery_epochs(
                dataset, subjects=[1, 2], filters=[(7, 35)],
                events={"left_hand": 1},
            )

        constructor.assert_called_once_with(filters=[(7, 35)], events={"left_hand": 1})
        paradigm.get_data.assert_called_once_with(
            dataset=dataset, subjects=[1, 2], return_epochs=True
        )
        returned_epochs, returned_labels, returned_metadata = result
        self.assertIs(returned_epochs, epochs)
        self.assertIsInstance(returned_labels, np.ndarray)
        np.testing.assert_array_equal(returned_labels, labels)
        self.assertEqual(returned_metadata.index.tolist(), [0, 1])
        self.assertNotIn("index", returned_metadata.columns)


if __name__ == "__main__":
    unittest.main()
