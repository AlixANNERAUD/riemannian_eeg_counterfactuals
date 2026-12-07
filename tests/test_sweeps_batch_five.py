"""Synthetic checks of the minimal-rank utilities and of the batch 5 sweep jobs (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, minimal_rank_summary, tasks

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def random_spd(rng, n):
    A = rng.standard_normal((n, n))
    return A @ A.T + 0.3 * n * np.eye(n)


def random_symmetric(rng, n):
    A = rng.standard_normal((n, n))
    return (A + A.T) / 2


def fitted_mdm(seed=2, n_channels=4):
    """A two-class MDM, its test trials and the classes it predicts."""
    from pyriemann.classification import MDM

    from tests.test_counterfactuals import two_class_dataset
    X, y = two_class_dataset(seed=seed, n_per_class=20, n_channels=n_channels)
    model = MDM(metric="riemann").fit(X[::2], y[::2])
    return model, X[1::2], y[1::2]


def correct_trial(model, X, y, position=0):
    """A correctly classified trial, its target class and the margin functions of job 18."""
    from scripts.sweeps.mdm_minimal_rank import margin_functions
    correct = np.flatnonzero(model.predict(X) == y)
    C = X[correct[position]]
    target = model.classes_[model.classes_ != y[correct[position]]][0]
    return C, target, *margin_functions(model, target)


class BatchFiveTaskGridTests(unittest.TestCase):
    def test_counts_and_order(self):
        self.assertEqual(tasks.task_count("mdm-minimal-rank"), 2 * 9 * 10)
        self.assertEqual(tasks.task_count("spdnet-minimal-rank"), 2 * 9 * 5 * 3)
        # The tasks of kappa = 0 come first.
        self.assertEqual(tasks.task_parameters("spdnet-minimal-rank", 134)["minimum_margin"], 0.0)
        self.assertEqual(tasks.task_parameters("spdnet-minimal-rank", 135)["minimum_margin"], 0.1)
        self.assertEqual(tasks.result_file_name("mdm-minimal-rank", tasks.task_parameters("mdm-minimal-rank", 95)),
                         "minimum-margin-0.1_subject-01_split-05.csv")

    def test_output_tables_belong_to_their_jobs(self):
        self.assertEqual(merge_results._output_job("mdm_minimal_rank_summary.csv"), "mdm-minimal-rank")
        self.assertEqual(merge_results._output_job("spdnet_minimal_rank_trials.csv.gz"), "spdnet-minimal-rank")
        self.assertEqual(merge_results._output_job("mdm_minimum_margin_summary.csv"), "mdm-minimum-margin")


class TruncationTests(unittest.TestCase):
    def setUp(self):
        from utilities.minimal_rank import symmetric_components
        rng = np.random.default_rng(0)
        self.S = random_symmetric(rng, 6)
        self.G = random_symmetric(rng, 6)
        self.values, self.vectors = symmetric_components(self.S)

    def test_magnitude_order_and_truncation_rank(self):
        from utilities.minimal_rank import magnitude_order, truncated_direction
        order = magnitude_order(self.values)
        magnitudes = np.abs(self.values[order])
        self.assertTrue(np.all(np.diff(magnitudes) <= 0))
        for rank in range(1, 7):
            direction = truncated_direction(self.values, self.vectors, order, rank)
            self.assertEqual(np.linalg.matrix_rank(direction, tol=1e-10), rank)
            np.testing.assert_allclose(np.sort(np.abs(np.linalg.eigvalsh(direction)))[::-1][:rank], magnitudes[:rank],
                                       atol=1e-12)
        np.testing.assert_allclose(truncated_direction(self.values, self.vectors, order, 6), self.S, atol=1e-12)
        with self.assertRaises(ValueError):
            truncated_direction(self.values, self.vectors, order, 0)

    def test_contributions_add_up_to_the_inner_product_and_set_the_order(self):
        from utilities.minimal_rank import contribution_order, contributions, truncated_direction
        parts = contributions(self.values, self.vectors, self.G)
        self.assertAlmostEqual(parts.sum(), np.sum(self.S * self.G), places=12)
        order = contribution_order(self.values, self.vectors, self.G)
        self.assertTrue(np.all(np.diff(parts[order]) <= 0))
        # The first-order margin change of S_k is the sum of its k largest contributions.
        for rank in range(1, 7):
            direction = truncated_direction(self.values, self.vectors, order, rank)
            self.assertAlmostEqual(np.sum(direction * self.G), np.sort(parts)[::-1][:rank].sum(), places=12)

    def test_effective_ranks(self):
        from utilities.minimal_rank import effective_ranks
        single = effective_ranks([0.0, -3.0, 0.0])
        self.assertAlmostEqual(single["entropy"], 1.0)
        self.assertEqual(single["threshold"], 1)
        self.assertAlmostEqual(single["first_share"], 1.0)
        equal = effective_ranks([2.0, -2.0, 2.0, -2.0])
        self.assertAlmostEqual(equal["entropy"], 4.0)
        self.assertEqual(equal["threshold"], 4)
        self.assertAlmostEqual(equal["first_share"], 0.5)
        with self.assertRaises(ValueError):
            effective_ranks([0.0, 0.0])

    def test_smallest_ranks(self):
        from utilities.minimal_rank import smallest_rank, smallest_rank_near_full
        distances = [np.nan, 3.0, 1.0, 0.8]
        self.assertEqual(smallest_rank(distances), 2)
        self.assertEqual(smallest_rank(distances, 2.0), 3)
        self.assertTrue(np.isnan(smallest_rank(distances, 0.5)))
        self.assertEqual(smallest_rank_near_full(distances, 1.25), 3)
        self.assertEqual(smallest_rank_near_full(distances, 1.1), 4)
        self.assertTrue(np.isnan(smallest_rank_near_full([1.0, np.nan], 1.1)))

    def test_rebuild_on_ray_equals_the_tangent_ray(self):
        from utilities.counterfactuals import tangent_ray
        from utilities.minimal_rank import magnitude_order, rebuild_on_ray, truncated_direction
        C = random_spd(np.random.default_rng(3), 6)
        order = magnitude_order(self.values)
        for rank in (1, 3, 6):
            kept = order[:rank]
            direction = truncated_direction(self.values, self.vectors, order, rank)
            for distance in (0.3, 2.5):
                np.testing.assert_allclose(rebuild_on_ray(C, self.values[kept], self.vectors[:, kept], distance),
                                           tangent_ray(C, direction, distance), rtol=1e-10, atol=1e-10)


class RaySearchTests(unittest.TestCase):
    def test_grid_of_the_budget_is_a_subset_of_the_larger_grid(self):
        from utilities.minimal_rank import ray_grid
        budget = 1.2345678
        one = np.linspace(0, budget, 65)[1:]
        three = ray_grid(budget, 65, 3)
        self.assertEqual(len(three), 192)
        np.testing.assert_array_equal(three[:64], ray_grid(budget, 65, 1))
        np.testing.assert_allclose(three[:64], one, rtol=0, atol=1e-15)
        self.assertEqual(three[63], budget)

    def test_first_crossing_equals_the_search_of_notebook_05(self):
        from utilities.counterfactuals import mdm_margin_gradient, search_target_on_ray, whitened_log
        from utilities.minimal_rank import first_crossing, ray_grid
        model, X, y = fitted_mdm()
        for position in range(4):
            C, target, margins, *_ = correct_trial(model, X, y, position)
            budget = float(np.linalg.norm(whitened_log(C, model.covmeans_[list(model.classes_).index(target)])))
            gradient = mdm_margin_gradient(model, C, target)
            expected = search_target_on_ray(model, C, gradient, target, budget)
            found = first_crossing(margins, C, gradient, ray_grid(budget, 65, 3))
            self.assertEqual(found["success"], True)
            if expected["success"]:
                self.assertEqual(found["distance"], expected["distance"])
            else:
                self.assertGreater(found["distance"], budget)

    def test_first_crossing_with_a_minimum_margin(self):
        from utilities.counterfactuals import mdm_margin_gradient, tangent_ray
        from utilities.minimal_rank import first_crossing, ray_grid
        model, X, y = fitted_mdm()
        C, target, margins, *_ = correct_trial(model, X, y)
        gradient = mdm_margin_gradient(model, C, target)
        grid = ray_grid(1.0, 65, 5)
        zero = first_crossing(margins, C, gradient, grid)
        kappa = first_crossing(margins, C, gradient, grid, minimum_margin=0.2)
        self.assertGreater(kappa["distance"], zero["distance"])
        self.assertGreater(kappa["margin"], 0.2)
        before = margins(tangent_ray(C, gradient, kappa["distance"] - 2e-6)[None])[0]
        self.assertLessEqual(before, 0.2)
        with self.assertRaises(ValueError):
            first_crossing(margins, C, gradient, grid, minimum_margin=-10.0)
        missed = first_crossing(margins, C, gradient, ray_grid(0.01, 65, 1))
        self.assertFalse(missed["success"])
        self.assertTrue(np.isnan(missed["distance"]))


class MarginAscentTests(unittest.TestCase):
    def test_ascent_reaches_the_minimum_margin_and_converges_with_the_step(self):
        from pyriemann.geometry.distance import distance_riemann

        from utilities.minimal_rank import margin_ascent
        model, X, y = fitted_mdm()
        C, target, margins, gradient, _ = correct_trial(model, X, y)
        results = {}
        for step in (0.02, 0.005):
            for kappa in (0.0, 0.1):
                result = margin_ascent(margins, gradient, C, step=step, max_steps=2000, minimum_margin=kappa)
                self.assertTrue(result["success"])
                self.assertGreater(result["margin"], kappa)
                self.assertLess(result["margin"], kappa + 1e-4)
                self.assertAlmostEqual(result["distance"], distance_riemann(C, result["covariance"]), places=8)
                self.assertLessEqual(result["distance"], result["path_length"] + 1e-12)
                self.assertGreater(result["path_length"], (result["steps"] - 1) * step - 1e-12)
                results[step, kappa] = result
        for kappa in (0.0, 0.1):
            coarse, fine = results[0.02, kappa]["distance"], results[0.005, kappa]["distance"]
            self.assertLess(abs(coarse / fine - 1), 1e-2)

    def test_ascent_follows_the_geodesic_for_a_margin_linear_in_the_logarithm(self):
        # Margin <log X, D> - 1 with ||D|| = 1, start at the identity. On the path X = exp(t D), X commutes
        # with D, so the gradient in the whitened coordinates of X is D, and the margin is t - 1: the
        # ascent follows the geodesic and flips at the AIRM distance 1.
        from pyriemann.geometry.base import logm

        from utilities.minimal_rank import margin_ascent
        n = 4
        direction = random_symmetric(np.random.default_rng(5), n)
        direction /= np.linalg.norm(direction)

        def margins(matrices):
            return np.array([np.sum(logm(matrix) * direction) - 1.0 for matrix in matrices])

        result = margin_ascent(margins, lambda matrix: direction, np.eye(n), step=0.03, max_steps=500)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["distance"], 1.0, places=5)
        self.assertAlmostEqual(result["path_length"], 1.0, places=5)
        self.assertEqual(result["steps"], 34)

    def test_ascent_failure_and_argument_checks(self):
        from utilities.minimal_rank import margin_ascent
        model, X, y = fitted_mdm()
        C, target, margins, gradient, _ = correct_trial(model, X, y)
        failed = margin_ascent(margins, gradient, C, step=1e-3, max_steps=2)
        self.assertFalse(failed["success"])
        self.assertTrue(np.isnan(failed["distance"]))
        with self.assertRaises(ValueError):
            margin_ascent(margins, gradient, C, step=0.0, max_steps=2)
        with self.assertRaises(ValueError):
            margin_ascent(margins, gradient, C, step=0.1, max_steps=2, minimum_margin=-10.0)



class TrialRowBranchTests(unittest.TestCase):
    """Branches of `trial_row` that the sweeps did not reach: nothing flips, or a flip only after the budget."""

    def setUp(self):
        from utilities.counterfactuals import whitened_log
        model, X, y = fitted_mdm()
        self.C, self.target, self.margins, self.gradient_function, self.independent = correct_trial(model, X, y)
        centre = model.covmeans_[list(model.classes_).index(self.target)]
        self.budget = float(np.linalg.norm(whitened_log(self.C, centre)))

    def row(self, budget):
        from scripts.sweeps.minimal_rank_rows import trial_row
        return trial_row(self.C, self.target, budget, self.gradient_function(self.C), margin_function=self.margins,
                         gradient_function=self.gradient_function, independent_check=self.independent)

    def test_nothing_flips(self):
        # A budget of 1e-4 allows one ascent step and rays of 3e-4: no search reaches the boundary.
        from scripts.sweeps.minimal_rank_rows import METHODS
        row = self.row(1e-4)
        self.assertFalse(row["ascent_success"])
        self.assertFalse(row["ascent_check_passed"])
        self.assertTrue(np.isnan(row["ascent_check_spd"]))
        self.assertEqual(row["counterfactual_eigenvalues"], "")
        self.assertTrue(np.isnan(row["counterfactual_effective_rank_entropy"]))
        for method in METHODS:
            self.assertTrue(np.isnan(row[f"{method}_k01_distance"]), method)
            self.assertTrue(np.isnan(row[f"{method}_k04_distance"]), method)
            for limit in ("1x", "3x"):
                self.assertTrue(np.isnan(row[f"{method}_kmin_{limit}"]), method)
                self.assertFalse(row[f"{method}_kmin_{limit}_check_passed"], method)
            self.assertTrue(np.isnan(row[f"{method}_k_within_10_percent"]), method)

    def test_flip_between_one_and_three_budgets(self):
        # With a budget of 0.6 times the shortest flip distance, no truncation flips within 1 budget,
        # and at least one flips within 3 budgets.
        first = self.row(self.budget)
        distances = np.array([first[f"gradient_k{rank:02d}_distance"] for rank in range(1, 5)], dtype=float)
        budget = 0.6 * np.nanmin(distances)
        row = self.row(budget)
        self.assertTrue(np.isnan(row["gradient_kmin_1x"]))
        self.assertFalse(row["gradient_kmin_1x_check_passed"])
        self.assertTrue(np.isfinite(row["gradient_kmin_3x"]))
        self.assertTrue(row["gradient_kmin_3x_check_passed"])
        distance = row[f"gradient_k{int(row['gradient_kmin_3x']):02d}_distance"]
        self.assertGreater(distance, budget)
        self.assertLessEqual(distance, 3 * budget)


class SummaryFailureTests(unittest.TestCase):
    def test_rank_distribution_counts_a_missing_rank_as_infinite(self):
        row = minimal_rank_summary.rank_distribution(pd.Series([1.0, 2.0, np.nan, 5.0]), "kmin")
        self.assertEqual(row["kmin_trials"], 4)
        for label in ("1", "2", "4_or_more", "none"):
            self.assertAlmostEqual(row[f"kmin_share_{label}"], 0.25, msg=label)
        self.assertAlmostEqual(row["kmin_share_3"], 0.0)

class MdmMinimalRankJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_directions, mdm_minimal_rank, mdm_minimum_margin
        from tests.test_counterfactuals import two_class_dataset
        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        data = {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}
        frames = []
        for kappa in (0.0, 0.1):
            rows = mdm_minimal_rank.compute(data, minimum_margin=kappa, subject=1, split_seed=0)
            frames.append(pd.DataFrame(rows).assign(minimum_margin=kappa, subject=1, split_seed=0))
        cls.rows = pd.concat(frames, ignore_index=True)
        with patch.object(mdm_directions.common, "RANDOM_DIRECTIONS", 1):
            cls.directions = pd.DataFrame(mdm_directions.compute(data, subject=1, split_seed=0)).assign(
                subject=1, split_seed=0)
        margin_frames = []
        with patch.object(mdm_minimum_margin, "MAX_ITERATIONS", 2):
            for kappa in (0.0, 0.1):
                rows = mdm_minimum_margin.compute(data, subject=1, split_seed=0, minimum_margin=kappa)
                margin_frames.append(pd.DataFrame(rows).assign(subject=1, split_seed=0, minimum_margin=kappa))
        cls.minimum_margin = pd.concat(margin_frames, ignore_index=True)

    def test_rows(self):
        rows = self.rows
        self.assertTrue((rows["status"] == "ok").all())
        self.assertTrue((rows["initial_margin"] < 0).all())
        for method in minimal_rank_summary.METHODS:
            distances = minimal_rank_summary.rank_distances(rows, method)
            self.assertEqual(distances.shape[1], 4)
            kmin = rows[f"{method}_kmin_3x"].astype(float)
            # The smallest rank is the first finite distance.
            first = distances.apply(lambda row: next((k + 1 for k, value in enumerate(row) if np.isfinite(value)),
                                                     np.nan), axis=1)
            np.testing.assert_array_equal(kmin.fillna(-1), first.fillna(-1))
            self.assertTrue((rows[f"{method}_kmin_1x"].fillna(99) >= kmin.fillna(99)).all())
        # The last truncation of the iterative counterfactual flips no further than the counterfactual.
        succeeded = rows["ascent_success"].astype(bool)
        self.assertTrue((rows.loc[succeeded, "magnitude_k04_distance"]
                         <= rows.loc[succeeded, "ascent_distance"] + 1e-6).all())
        np.testing.assert_array_equal(rows["magnitude_k04_distance"], rows["contribution_k04_distance"])
        self.assertTrue((rows.loc[succeeded, "ascent_margin"] > rows.loc[succeeded, "minimum_margin"]).all())

    def test_checks_pass(self):
        rows = self.rows
        for name in minimal_rank_summary.CHECKED:
            exists = rows[f"{name}_check_spd"].notna()
            self.assertTrue(rows.loc[exists, f"{name}_check_passed"].astype(bool).all(), name)
        self.assertTrue((rows["gradient_kmin_1x_check_change_rank"].dropna()
                         <= rows["gradient_kmin_1x"].dropna()).all())

    def test_merge_and_agreement_with_jobs_one_and_eight(self):
        earlier = {"mdm-directions": self.directions, "mdm-minimum-margin": self.minimum_margin}
        tables = minimal_rank_summary.merge_minimal_rank("mdm", self.rows, earlier)
        agreement = tables["mdm_minimal_rank_agreement.csv"]
        self.assertGreaterEqual(len(agreement), 5)
        for _, row in agreement.iterrows():
            self.assertEqual(row["paired_trials"], row["trials"], row["comparison"])
            if "budget" in row["comparison"]:
                self.assertEqual(row["largest_difference"], 0.0)
                continue
            self.assertEqual(row["same_success"], row["paired_trials"], row["comparison"])
            tolerance = 0.0 if "job 1" in row["comparison"] else 1e-5
            self.assertLessEqual(row["largest_difference"], tolerance, row["comparison"])
        summary = tables["mdm_minimal_rank_summary.csv"]
        overall = summary[(summary["scope"] == "all") & (summary["minimum_margin"] == 0)].set_index("method")
        self.assertEqual(set(overall.index), {"gradient", "magnitude", "contribution", "ascent"})
        trials = int((self.rows["minimum_margin"] == 0).sum())
        shares = [overall.loc["gradient", f"kmin_1x_share_{label}"] for label in ("1", "2", "3", "4_or_more", "none")]
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertEqual(overall.loc["gradient", "trials"], trials)
        checks = tables["mdm_minimal_rank_checks.csv"]
        self.assertTrue((checks["passed"] == checks["counterfactuals"]).all())
        comparisons = tables["mdm_minimal_rank_comparisons.csv"]
        self.assertEqual(set(comparisons["minimum_margin"]), {0.0, 0.1})

    def test_summary_with_failed_searches(self):
        # One trial where no truncation of the gradient flips and the ascent fails: the shares count it as
        # "none", and the ratios use only the trials where both distances are finite.
        rows = self.rows[self.rows["minimum_margin"] == 0].copy()
        failed = rows.index[0]
        for rank in range(1, 5):
            rows.loc[failed, f"gradient_k{rank:02d}_distance"] = np.nan
        for column in ("gradient_kmin_1x", "gradient_kmin_3x", "gradient_k_within_10_percent",
                       "gradient_k_within_25_percent"):
            rows.loc[failed, column] = np.nan
        rows.loc[failed, "ascent_success"] = False
        method = minimal_rank_summary.summarise_method(rows, "gradient")
        self.assertEqual(method["trials"], len(rows))
        self.assertAlmostEqual(method["kmin_1x_share_none"], rows["gradient_kmin_1x"].isna().mean())
        self.assertGreaterEqual(method["kmin_1x_share_none"], 1 / len(rows))
        distances = minimal_rank_summary.rank_distances(rows, "gradient")
        both = np.isfinite(distances.iloc[:, 0]) & np.isfinite(distances.iloc[:, -1])
        self.assertEqual(method["ratio_to_full_k01_trials"], int(both.sum()))
        self.assertLess(method["ratio_to_full_k01_trials"], len(rows))
        ascent = minimal_rank_summary.summarise_ascent(rows)
        self.assertLess(ascent["ascent_success_rate"], 1.0)
        self.assertLess(ascent["rank_one_cost_trials"], len(rows))

    def test_merge_all_writes_the_tables(self):
        import tempfile
        from pathlib import Path

        from scripts.sweeps import common
        with tempfile.TemporaryDirectory() as directory:
            for (kappa, subject, split), group in self.rows.groupby(["minimum_margin", "subject", "split_seed"]):
                index = tasks.all_tasks("mdm-minimal-rank").index(
                    {"minimum_margin": kappa, "subject": subject, "split_seed": split})
                common.write_rows(group.to_dict("records"), tasks.result_path(directory, "mdm-minimal-rank", index))
            tables, manifest = merge_results.merge_all(Path(directory))
        self.assertIn("mdm_minimal_rank_summary.csv", tables)
        self.assertEqual(manifest["mdm-minimal-rank"]["tasks_with_result"], 2)
        self.assertIn("mdm_minimal_rank_checks.csv", manifest["mdm-minimal-rank"]["outputs"])


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class SpdnetMinimalRankJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import common
        from scripts.sweeps import spdnet_minimal_rank as job
        from scripts.sweeps import spdnet_rank_two
        from tests.test_counterfactuals import two_class_dataset
        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        data = {"covariances": X, "labels": np.where(y == "a", "left_hand", "right_hand"),
                "subjects": np.ones(len(y), dtype=int)}
        keys = dict(subject=1, split_seed=0, network_seed=0)
        with patch.object(common, "EPOCHS", 20):
            cls.rows = pd.DataFrame(job.compute(data, minimum_margin=0.0, **keys)).assign(minimum_margin=0.0, **keys)
            cls.rank_two = pd.DataFrame(spdnet_rank_two.compute(data, **keys)).assign(**keys)

    def test_rows_and_float32_check(self):
        rows = self.rows
        self.assertGreater(len(rows), 0)
        self.assertTrue((rows["status"] == "ok").all())
        for name in minimal_rank_summary.CHECKED:
            exists = rows[f"{name}_check_spd"].notna()
            self.assertTrue(rows.loc[exists, f"{name}_check_passed"].astype(bool).all(), name)
            margin = rows.loc[exists, f"{name}_check_float32_margin"].astype(float)
            # The float32 network gives the same margin to about 1e-5.
            np.testing.assert_allclose(margin, rows.loc[exists, f"{name}_check_independent_margin"], atol=1e-3)

    def test_agreement_with_job_six(self):
        tables = minimal_rank_summary.merge_minimal_rank("spdnet", self.rows, {"spdnet-rank-two": self.rank_two})
        agreement = tables["spdnet_minimal_rank_agreement.csv"]
        self.assertEqual(len(agreement), 4)
        for _, row in agreement.iterrows():
            self.assertEqual(row["paired_trials"], len(self.rows))
            if "budget" in row["comparison"]:
                self.assertEqual(row["largest_difference"], 0.0)
            else:
                self.assertEqual(row["same_success"], len(self.rows), row["comparison"])
                self.assertLessEqual(row["largest_difference"], 1e-9, row["comparison"])
        checks = tables["spdnet_minimal_rank_checks.csv"]
        self.assertIn("float32_predicted_target", checks.columns)


if __name__ == "__main__":
    unittest.main()
