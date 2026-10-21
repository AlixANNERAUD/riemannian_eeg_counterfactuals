"""Fixed-ray counterfactual probes for a binary AIRM MDM (not R-PGD)."""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import expm, invsqrtm, logm, sqrtm

from utilities.classification import validate_covariances


def _symmetric(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("expected a non-empty square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix must be finite")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric")
    return (matrix + matrix.T) / 2


def _spd(matrix) -> np.ndarray:
    matrix = _symmetric(matrix)
    return validate_covariances(matrix[None])[0]


def whitened_log(C, target) -> np.ndarray:
    """Return log(C^-1/2 target C^-1/2), in C's whitened tangent coordinates."""
    C, target = _spd(C), _spd(target)
    if C.shape != target.shape:
        raise ValueError("C and target must have the same shape")
    inverse_root = invsqrtm(C)
    whitened = inverse_root @ target @ inverse_root
    return _symmetric(logm((whitened + whitened.T) / 2))


def dominant_rank_one(S) -> tuple[float, np.ndarray, np.ndarray]:
    """Extract the eigencomponent largest in absolute value, keeping its sign.

    This is a geometric approximation, not a score-optimized direction. Ties
    and repeated eigenvalues can make the selected spatial direction unstable.
    """
    S = _symmetric(S)
    values, vectors = np.linalg.eigh(S)
    index = np.argmax(np.abs(values))
    eigenvalue = float(values[index])
    if eigenvalue == 0:
        raise ValueError("a zero tangent has no dominant direction")
    u = vectors[:, index]
    return eigenvalue, u, eigenvalue * np.outer(u, u)


def tangent_ray(C, S, distance: float) -> np.ndarray:
    """Move an AIRM distance >= 0 along S, normalized in the whitened tangent.

    C(r) = C^1/2 exp(r S / ||S||_F) C^1/2. The direction carries the
    sign: S and -S explore opposite rays. No eigenvalue clipping is applied.
    """
    C, S = _spd(C), _symmetric(S)
    if C.shape != S.shape:
        raise ValueError("C and S must have the same shape")
    norm = float(np.linalg.norm(S, "fro"))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("S must have finite non-zero Frobenius norm")
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("distance must be finite and non-negative")
    root = sqrtm(C)
    candidate = root @ expm(distance * (S / norm)) @ root
    return _spd((candidate + candidate.T) / 2)


def _target_index(model, target) -> int:
    from pyriemann.classification import MDM

    if not isinstance(model, MDM) or not hasattr(model, "covmeans_"):
        raise ValueError("expected a fitted pyRiemann MDM")
    if model.metric != "riemann":
        raise ValueError("this prototype requires MDM(metric='riemann')")
    if len(model.classes_) != 2:
        raise ValueError("this prototype requires exactly two classes")
    matches = np.flatnonzero(model.classes_ == target)
    if len(matches) != 1:
        raise ValueError("target must be one of the model's classes")
    return int(matches[0])


def mdm_margin(model, C, target) -> float:
    """Distance to the other centre minus distance to the target centre.

    Positive means closer to target. This is not a probability. Column order
    follows model.classes_, not an assumed label encoding.
    """
    target_index = _target_index(model, target)
    distances = model.transform(_spd(C)[None])[0]
    return float(distances[1 - target_index] - distances[target_index])


def search_target_on_ray(
    model,
    C,
    S,
    target,
    max_distance: float,
    *,
    grid_size: int = 65,
    tolerance: float = 1e-6,
) -> dict:
    """Scan a fixed ray, then refine its first *detected* target bracket.

    The returned successful endpoint is on the target side, not exactly on
    the boundary. A grid can miss excursions between samples; bisection does
    not certify monotonicity or a global minimum. Failure means only that no
    target point was detected on this signed ray within the given budget.
    """
    _target_index(model, target)
    C = _spd(C)
    # Also validate S before beginning the search.
    tangent_ray(C, S, 0)
    if model.predict(C[None])[0] == target:
        raise ValueError("target must differ from the initial prediction")
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    evaluations = 0

    def evaluate(distance):
        nonlocal evaluations
        matrix = tangent_ray(C, S, distance)
        margin = mdm_margin(model, matrix, target)
        prediction = model.predict(matrix[None])[0]
        evaluations += 1
        return prediction == target and margin > 0, matrix, margin

    lower = 0.0
    for upper in np.linspace(0, max_distance, grid_size)[1:]:
        success, candidate, margin = evaluate(upper)
        if success:
            while upper - lower > tolerance:
                middle = (lower + upper) / 2
                if middle == lower or middle == upper:
                    break  # Floating-point resolution reached.
                middle_success, middle_C, middle_margin = evaluate(middle)
                if middle_success:
                    upper, candidate, margin = middle, middle_C, middle_margin
                else:
                    lower = middle
            return {
                "success": True,
                "covariance": candidate,
                "distance": float(upper),
                "margin": margin,
                "bracket_width": float(upper - lower),
                "evaluations": evaluations,
            }
        lower = float(upper)
    return {
        "success": False,
        "covariance": None,
        "distance": None,
        "margin": None,
        "bracket_width": None,
        "evaluations": evaluations,
    }


def evaluate_mdm_counterfactuals(
    model, X_test, y_test, *, grid_size: int = 65, tolerance: float = 1e-6,
) -> list[dict]:
    """Probe every initially correct trial with the fixed single-trial protocol.

    Does not fit or modify the model. Each selected trial gets a record, even
    when a ray fails or a numerical error occurs. Unevaluated successes are
    None; missing distances/ratios are NaN, never zero or infinity. Profiles
    are retained for every extracted direction, not only successful rays.
    """
    if not hasattr(model, 'classes_') or len(model.classes_) == 0:
        raise ValueError('expected a fitted binary AIRM MDM')
    _target_index(model, model.classes_[0])
    matrices = validate_covariances(X_test, expected_channels=model.covmeans_.shape[1])
    labels = np.asarray(y_test)
    if labels.ndim != 1 or len(labels) != len(matrices):
        raise ValueError('X_test and y_test must have aligned trials')
    if not np.isin(labels, model.classes_).all():
        raise ValueError('test labels must belong to the fitted classes')
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError('grid_size must be an integer >= 2')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    predictions = model.predict(matrices)
    records = []
    for index in np.flatnonzero(predictions == labels):
        C = matrices[index]
        initial = predictions[index]
        target = model.classes_[model.classes_ != initial][0]
        centre = model.covmeans_[_target_index(model, target)]
        row = {
            'trial_index': int(index), 'initial_class': initial, 'target_class': target,
            'reference_success': False, 'projection_success': None, 'rank1_success': None,
            'budget': np.nan, 'reference_distance': np.nan, 'projection_distance': np.nan,
            'rank1_distance': np.nan, 'ratio': np.nan, 'retained_energy': np.nan,
            'eigenvalue': np.nan, 'spectral_gap': np.nan, 'variance_factor': np.nan,
            'reference_margin': np.nan, 'rank1_margin': np.nan,
            'sensor_profile': None, 'status': 'reference_not_found', 'error': '',
        }
        stage = 'reference'
        try:
            S = whitened_log(C, centre)
            row['budget'] = float(np.linalg.norm(S, 'fro'))
            reference = search_target_on_ray(
                model, C, S, target, row['budget'], grid_size=grid_size, tolerance=tolerance,
            )
            row['reference_success'] = reference['success']
            if reference['success']:
                row['reference_distance'] = reference['distance']
                row['reference_margin'] = reference['margin']
                stage = 'rank1'
                S_cf = whitened_log(C, reference['covariance'])
                eigenvalue, u, S1 = dominant_rank_one(S_cf)
                row['eigenvalue'] = eigenvalue
                row['projection_distance'] = abs(eigenvalue)
                magnitudes = np.sort(np.abs(np.linalg.eigvalsh(S_cf)))[::-1]
                row['retained_energy'] = float(eigenvalue**2 / np.sum(magnitudes**2))
                row['spectral_gap'] = float(
                    (magnitudes[0] - magnitudes[1]) / magnitudes[0]
                ) if len(magnitudes) > 1 else 1.0
                v = sqrtm(C) @ u
                row['sensor_profile'] = v**2 / np.sum(v**2)
                projected = tangent_ray(C, S1, abs(eigenvalue))
                row['projection_success'] = bool(
                    model.predict(projected[None])[0] == target
                    and mdm_margin(model, projected, target) > 0
                )
                result = search_target_on_ray(
                    model, C, S1, target, row['budget'], grid_size=grid_size, tolerance=tolerance,
                )
                row['rank1_success'] = result['success']
                row['status'] = 'ok' if result['success'] else 'rank1_not_found'
                if result['success']:
                    row['rank1_distance'] = result['distance']
                    row['rank1_margin'] = result['margin']
                    row['ratio'] = result['distance'] / reference['distance']
                    row['variance_factor'] = float(np.exp(np.sign(eigenvalue) * result['distance']))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            row['status'] = stage + '_error'
            row['error'] = f'{type(error).__name__}: {error}'
        records.append(row)
    return records
