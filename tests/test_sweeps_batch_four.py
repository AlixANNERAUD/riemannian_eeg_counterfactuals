"""Synthetic checks of the batch 4 sweep jobs and of the margin limit (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import tasks
from tests.test_sweeps import shifted_subjects
from tests.test_sweeps_batch_three import fake_train_and_predict

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def random_spd(rng, n):
    A = rng.standard_normal((n, n))
    return A @ A.T + 0.3 * n * np.eye(n)


def random_problem(seed=0, n=5):
    from utilities.rank_one_margin_limit import RankOneMarginProblem
    rng = np.random.default_rng(seed)
    C, current, target = random_spd(rng, n), random_spd(rng, n), random_spd(rng, n)
    u = rng.standard_normal(n)
    return RankOneMarginProblem(C, current, target), C, current, target, u / np.linalg.norm(u)


class BatchFourTaskGridTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(tasks.task_count("mdm-margin-limit"), 9 * 10)
        self.assertEqual(tasks.task_count("procrustes-alignment-riemann"), 9 * 3)
        self.assertEqual(tasks.task_count("spdnet-margin-limit"), 9 * 5 * 3)


class MarginLimitTests(unittest.TestCase):
    def test_stable_margin_equals_the_pyriemann_distances(self):
        from pyriemann.geometry.distance import distance_riemann

        from utilities.rank_one_optimization import rank_one_counterfactual
        problem, C, current, target, u = random_problem()
        for sign in (1, -1):
            for distance in (0.0, 0.7, 4.0, 12.0):
                matrix = rank_one_counterfactual(C, u, sign, distance)
                expected = distance_riemann(matrix, current) - distance_riemann(matrix, target)
                self.assertAlmostEqual(problem.margins(u, sign, [distance])[0], expected, places=8)

    def test_margin_tends_to_the_limit_with_the_predicted_correction(self):
        problem, *_, u = random_problem(seed=1)
        for sign in (1, -1):
            limit, correction = problem.limit(u, sign), problem.limit_correction(u, sign)
            spreads = {name: problem.limit_spread(name, u, sign) for name in ("current", "target")}
            offsets = {name: problem.limit_offset(name, u, sign) for name in ("current", "target")}
            for distance in (1e3, 1e5):
                margin = problem.margins(u, sign, [distance])[0]
                # d(r) - r - offset = sqrt((r + offset)^2 + D^2) - (r + offset), up to terms in e^-r.
                expected = sum(sign_of_term * (np.hypot(distance + offsets[name], np.sqrt(spreads[name]))
                                               - distance - offsets[name])
                               for name, sign_of_term in (("current", 1), ("target", -1)))
                self.assertAlmostEqual(margin - limit, expected, delta=1e-9)
            self.assertAlmostEqual((problem.margins(u, sign, [1e6])[0] - limit) * 1e6, correction,
                                   delta=1e-3 * max(1.0, abs(correction)))
            far = problem.distances("current", u, sign, [1e7])[0] - 1e7
            self.assertAlmostEqual(far, problem.limit_offset("current", u, sign), places=5)

    def test_best_limit_is_the_largest_generalised_eigenvalue_and_does_not_depend_on_the_trial(self):
        from utilities.rank_one_margin_limit import RankOneMarginProblem, centre_statistics
        problem, C, current, target, _ = random_problem(seed=2)
        statistics = centre_statistics(current, target)
        rng = np.random.default_rng(3)
        other = RankOneMarginProblem(random_spd(rng, len(C)), current, target)
        for sign, name in ((1, "best_limit_positive"), (-1, "best_limit_negative")):
            value, axis = problem.best_limit(sign)
            self.assertAlmostEqual(value, statistics[name], places=8)
            self.assertAlmostEqual(other.best_limit(sign)[0], value, places=8)
            self.assertAlmostEqual(problem.limit(axis, sign), value, places=8)
            for _ in range(50):
                u = rng.standard_normal(len(C))
                self.assertLessEqual(problem.limit(u / np.linalg.norm(u), sign), value + 1e-10)
        self.assertAlmostEqual(statistics["centre_thompson_distance"],
                               max(statistics["best_limit_positive"], statistics["best_limit_negative"]))
        self.assertLessEqual(statistics["centre_thompson_distance"], statistics["centre_distance"])

    def test_supremum_and_first_crossing(self):
        problem, *_, u = random_problem(seed=4)
        for sign in (1, -1):
            found = problem.supremum(u, sign, 2.0)
            grid, values = problem.scan(u, sign, 2.0)
            self.assertGreaterEqual(found["supremum"], values.max() - 1e-12)
            self.assertGreaterEqual(found["supremum"], found["limit"])
            start = problem.margins(u, sign, [0.0])[0]
            kappa = (start + found["supremum"]) / 2
            if found["supremum"] - start < 1e-6:
                continue
            crossing = problem.first_crossing(u, sign, kappa, 2.0)
            self.assertTrue(np.isfinite(crossing))
            self.assertGreater(problem.margins(u, sign, [crossing])[0], kappa)
            self.assertLessEqual(problem.margins(u, sign, [crossing * (1 - 1e-6)])[0], kappa + 1e-9)
            self.assertEqual(problem.first_crossing(u, sign, found["supremum"] + 0.1, 2.0), np.inf)

    def test_ascent_never_decreases_the_supremum_and_approaches_the_best_limit(self):
        from pyriemann.classification import MDM

        from tests.test_counterfactuals import two_class_dataset
        from utilities.rank_one_margin_limit import RankOneMarginProblem, maximise_supremum
        from utilities.rank_one_optimization import gradient_axis, prepare_rank_one_problem
        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        model = MDM(metric="riemann").fit(X, y)
        C, target = X[0], model.classes_[1] if model.predict(X[:1])[0] == model.classes_[0] else model.classes_[0]
        index = list(model.classes_).index(target)
        problem = RankOneMarginProblem(C, model.covmeans_[1 - index], model.covmeans_[index])
        u, sign = gradient_axis(model, C, target)
        result = maximise_supremum(problem, prepare_rank_one_problem(model, C, target), u, int(sign), 2.0,
                                   max_iterations=40)
        self.assertGreaterEqual(result["supremum"], result["initial_supremum"])
        best = problem.best_limit(int(sign))[0]
        self.assertGreater(result["supremum"], result["initial_supremum"] + 0.5 * (best - result["initial_supremum"]))


class MarginLimitJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_margin_limit as job
        from tests.test_counterfactuals import two_class_dataset
        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        data = {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}
        with patch.object(job, "ASCENT_ITERATIONS", 5), patch.object(job, "MAX_ITERATIONS", 5):
            cls.rows = pd.DataFrame(job.compute(data, subject=1, split_seed=0))

    def test_rows_and_consistency(self):
        rows = self.rows
        self.assertTrue((rows["status"] == "ok").all())
        np.testing.assert_allclose(rows["gradient_margin_at_20"], rows["gradient_margin_at_20_pyriemann"], atol=1e-8)
        # The first crossing of kappa = 0 is the flip distance of the gradient axis (job 8), when it flips.
        flipped = np.isfinite(rows["gradient_flip_distance"])
        np.testing.assert_allclose(rows.loc[flipped, "gradient_crossing_0"], rows.loc[flipped, "gradient_flip_distance"],
                                   atol=1e-5)
        for axis in ("gradient", "optimised"):
            self.assertTrue((rows[f"{axis}_supremum"] >= rows[f"{axis}_limit"]).all())
        self.assertTrue((rows["best_supremum"] >= rows["gradient_supremum"]).all())
        self.assertTrue((rows["best_supremum"] >= rows[["best_limit_positive", "best_limit_negative"]].min(axis=1)).all())
        self.assertLess(rows[["best_limit_axis_check_positive", "best_limit_axis_check_negative"]].abs().max().max(),
                        1e-10)


class ProcrustesRiemannJobTests(unittest.TestCase):
    def test_rows_and_rotation_columns(self):
        from scripts.sweeps import procrustes_alignment_riemann as job
        data = shifted_subjects(subjects=(1, 2, 3, 4), trials_per_session=12, n_channels=4)
        with patch.object(job, "train_and_predict", fake_train_and_predict()):
            rows = pd.DataFrame(job.compute(data, test_subject=1, network_seed=0))
        self.assertEqual(list(rows["variant"]), list(job.VARIANTS))
        for metric in job.METRICS:
            self.assertLess(rows[f"rotation_{metric}_orthogonality_error"].max(), 1e-8)
            self.assertTrue((rows[f"rotation_{metric}_determinant_min"].abs() - 1).abs().max() < 1e-8)
            self.assertTrue((rows[f"rotation_{metric}_determinant_max"]
                             >= rows[f"rotation_{metric}_determinant_min"]).all())

    def test_the_riemann_rotation_recovers_a_known_rotation(self):
        from pyriemann.geometry.distance import distance_riemann
        from pyriemann.geometry.mean import mean_riemann

        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import rotate_sources
        data = shifted_subjects()
        mask = data["subjects"] == 1
        target = whiten(data["covariances"][mask], riemannian_mean(data["covariances"][mask]))
        labels = data["labels"][mask]
        rotation, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((4, 4)))
        source = rotation @ target @ rotation.T
        imaginary = {}
        rotated, _ = rotate_sources(source, labels, np.full(len(source), 2), target, labels, metric="riemann",
                                    imaginary_tolerance=1e-5, imaginary_parts=imaginary)
        self.assertEqual(list(imaginary), [2])
        for label in np.unique(labels):
            after = distance_riemann(mean_riemann(rotated[labels == label]), mean_riemann(target[labels == label]))
            self.assertLess(after, 1e-3)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class SpdnetMarginLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import common
        from scripts.sweeps import spdnet_margin_limit as job
        from tests.test_counterfactuals import two_class_dataset
        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        data = {"covariances": X, "labels": np.where(y == "a", "left_hand", "right_hand"),
                "subjects": np.ones(len(y), dtype=int)}
        with patch.object(common, "EPOCHS", 40):
            cls.rows = pd.DataFrame(job.compute(data, subject=1, split_seed=0, network_seed=0))

    def test_growing_directions_are_linear_and_shrinking_directions_converge(self):
        rows = self.rows
        self.assertGreater(len(rows), 0)
        self.assertTrue((rows["status"] == "ok").all())
        for name in ("first_axis", "second_axis", "rank_two"):
            growing = rows[f"{name}_growing"].astype(bool)
            np.testing.assert_allclose(rows.loc[growing, f"{name}_slope"], rows.loc[growing, f"{name}_slope_previous"],
                                       rtol=1e-2, atol=1e-3)
            np.testing.assert_allclose(rows.loc[~growing, f"{name}_margin_at_100"], rows.loc[~growing, f"{name}_limit"],
                                       atol=1e-6)
        opposite = rows["opposite_signs"].astype(bool)
        np.testing.assert_allclose(rows.loc[opposite, "rank_two_slope"], rows.loc[opposite, "rank_two_predicted_slope"],
                                   rtol=1e-2, atol=1e-3)

    def test_ray_matrices_follow_the_tangent_ray(self):
        from scripts.sweeps.spdnet_margin_limit import ray_matrices
        from utilities.counterfactuals import tangent_ray
        rng = np.random.default_rng(0)
        C = random_spd(rng, 4)
        axes, _ = np.linalg.qr(rng.standard_normal((4, 2)))
        weights = [0.8, -0.6]
        direction = sum(w * np.outer(axes[:, i], axes[:, i]) for i, w in enumerate(weights))
        np.testing.assert_allclose(ray_matrices(C, [axes[:, 0], axes[:, 1]], weights, [1.5])[0],
                                   tangent_ray(C, direction, 1.5), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
