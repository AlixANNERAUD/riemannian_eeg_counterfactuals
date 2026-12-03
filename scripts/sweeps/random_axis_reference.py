"""Reference values for the axis comparisons: random unit axes in the space of the 22 electrodes.

Two numbers, for ``samples`` random draws with a fixed seed:

- the median ``|cos|`` between two independent random unit axes;
- the median norm of the projection of a random unit axis on the plane of two
  independent random orthonormal axes (the "plane" values of sections 3 and 13).

Command line::

    python -m scripts.sweeps.random_axis_reference
"""

from __future__ import annotations

import argparse

import numpy as np

DIMENSION = 22
SAMPLES = 1_000_000
SEED = 0


def unit_vectors(rng, samples: int, dimension: int) -> np.ndarray:
    vectors = rng.standard_normal((samples, dimension))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def random_axis_reference(dimension: int = DIMENSION, samples: int = SAMPLES, seed: int = SEED) -> dict:
    """Median ``|cos|`` of two random unit axes and median plane projection of a random unit axis."""
    rng = np.random.default_rng(seed)
    first, second, axis = (unit_vectors(rng, samples, dimension) for _ in range(3))
    cosine = np.abs(np.sum(first * second, axis=1))
    # Orthonormal basis (first, orthogonal) of a random plane, then the projection of ``axis`` on it.
    orthogonal = second - np.sum(first * second, axis=1, keepdims=True) * first
    orthogonal /= np.linalg.norm(orthogonal, axis=1, keepdims=True)
    projection = np.sqrt(np.sum(axis * first, axis=1) ** 2 + np.sum(axis * orthogonal, axis=1) ** 2)
    return {"dimension": dimension, "samples": samples, "seed": seed,
            "median_cosine": float(np.median(cosine)), "median_plane_projection": float(np.median(projection))}


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dimension", type=int, default=DIMENSION)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args(arguments)
    result = random_axis_reference(options.dimension, options.samples, options.seed)
    print(f"dimension {result['dimension']}, {result['samples']} draws, seed {result['seed']}: "
          f"median |cos| {result['median_cosine']:.3f}, "
          f"median plane projection {result['median_plane_projection']:.3f}")


if __name__ == "__main__":
    main()
