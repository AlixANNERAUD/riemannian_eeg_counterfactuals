"""Batch 16: MDM counterfactuals along the sum of the gradient and the geodesic, for one task.

Same models, splits, trials and stops as `mdm_explanation_checks`.
`scripts.sweeps.explanation_check_rows` lists the directions and the columns
of ``mixed=True``. The protocol is in results/sweeps/README.md, section 26.
"""

from __future__ import annotations

from scripts.sweeps import common, mdm_explanation_checks


def compute(data, subject: int, split_seed: int) -> list[dict]:
    return mdm_explanation_checks.compute(data, subject, split_seed, mixed=True)


def main(arguments=None) -> None:
    common.run_task("mdm-mixed-directions", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
