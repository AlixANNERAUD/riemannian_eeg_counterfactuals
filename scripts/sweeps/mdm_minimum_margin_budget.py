"""Job 11: MDM rank-one counterfactuals with a minimum margin kappa and larger budgets.

Same MDM, splits, trials, axes and checks as job 8 (`mdm_minimum_margin`),
for kappa 0.1, 0.25 and 0.5. Job 8 searches inside the budget of job 1 (the
AIRM distance to the opposite class centre). For kappa 0.25 and 0.5, most
searches fail inside this budget. This job multiplies the search budget by
``budget_multiplier`` (1, 2, 3 or 5) to measure whether these margins are
reachable along the gradient axis and the optimised axis, and at what
distance.

The search grid keeps the step of the 1x budget (``64 x budget_multiplier + 1``
points), so the grid of the 1x budget is a subset of every larger grid. The
``budget`` column stays the 1x budget, so that ``distance / budget`` has the
same meaning for every multiplier. With ``budget_multiplier = 1`` the rows
repeat job 8.
"""

from __future__ import annotations

from scripts.sweeps import common
from scripts.sweeps.mdm_minimum_margin import compute


def main(arguments=None) -> None:
    common.run_task("mdm-minimum-margin-budget", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
