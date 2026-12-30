"""Batch 16: SPDNet counterfactuals along the sum of the gradient and the geodesic, for one task.

Same models, splits, trials and stops as `spdnet_explanation_checks`.
`scripts.sweeps.explanation_check_rows` lists the directions and the columns
of ``mixed=True``. The protocol is in results/sweeps/README.md, section 26.
"""

from __future__ import annotations

from scripts.sweeps import common, spdnet_explanation_checks


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    return spdnet_explanation_checks.compute(data, subject, split_seed, network_seed, mixed=True)


def main(arguments=None) -> None:
    common.run_task("spdnet-mixed-directions", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
