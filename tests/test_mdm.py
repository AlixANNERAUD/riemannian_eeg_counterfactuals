import unittest

import numpy as np

from utilities.classification.mdm import evaluate_mdm


class MdmTests(unittest.TestCase):
    def test_evaluate_mdm_returns_fitted_model_predictions_and_fit_time(self):
        X_train = np.array([
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.1, 0.0], [0.0, 0.9]],
            [[4.0, 0.0], [0.0, 4.0]],
            [[4.1, 0.0], [0.0, 3.9]],
        ])
        y_train = np.array([0, 0, 1, 1])

        model, predictions, fit_seconds = evaluate_mdm(X_train, y_train, X_train)

        np.testing.assert_array_equal(model.classes_, [0, 1])
        np.testing.assert_array_equal(predictions, y_train)
        self.assertGreaterEqual(fit_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
