"""Batch 10: fixed block taken later in the second session, to separate a warm-up from a drift.

Batch 9 (`scripts.sweeps.causal_alignment_window`) found that a sliding window of
40 trials has a higher balanced accuracy than the fixed block of the first
40 trials of the second session, on the trials 41 to 144. Two causes give this
result:

- a drift of the covariances during the session: a fixed block is old for the
  late trials, and the older it is, the worse it fits;
- a start-of-session effect (a warm-up of the subject): the first 40 trials
  are the whole first run (24 trials) and 16 trials of the second run, and
  they may differ from the rest of the session whatever the distance in time.

The alignment ``block_40_from_40`` is the Riemannian mean (the Karcher mean of
the block and of the windows) of the trials 41 to 80 of the second session,
applied from trial 81. The trials 1 to 80 are calibration trials: they are
not evaluated. Like the block of the first 40 trials, it uses no label of the
second session, and no trial from trial 81.

Reading. If a warm-up is the cause, ``block_40_from_40`` is close to
``window_40`` and ``block_40`` is lower. If a drift is the cause,
``block_40_from_40`` is below ``window_40``, and the fixed blocks get worse
with the distance from their trials.

This job runs the whole list of batch 7 and the windows of batch 9 (same
models, seeds and settings), then the late block, in this order. The late
block comes last in the stacked test set, so that the rows of batch 7 and
batch 9 stay at the same place. The merge
(`scripts.sweeps.causal_alignment_late_block_summary`) compares these rows with
the committed rows of both batches: they must be equal.

One row per model, alignment and trial of the second session, with the
columns of batch 9 and the column ``block_start``.
"""

from __future__ import annotations

from scripts.sweeps import common
from scripts.sweeps.causal_alignment import (
    Alignment,
    alignments,
    compute_alignments,
    late_block_alignments,
    window_alignments,
)

JOB = "causal-alignment-late-block"


def job_alignments() -> list[Alignment]:
    """The alignments of batch 7, the sliding windows of batch 9, then the late block."""
    return alignments() + window_alignments() + late_block_alignments()


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    return compute_alignments(data, test_subject, network_seed, job_alignments())


def main(arguments=None) -> None:
    common.run_task(JOB, __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
