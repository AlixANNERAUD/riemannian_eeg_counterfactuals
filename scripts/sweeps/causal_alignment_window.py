"""Batch 9: sliding window alignment of the second session of the left-out subject.

Batch 7 (`scripts.sweeps.causal_alignment`) found that a fixed block of the
first 40 trials of the second session does worse than the incremental mean
on the trials 41 to 144. Two causes are possible:

- a drift of the covariances during the second session (a fixed block is
  old for the late trials, a recent window is not);
- more trials in the mean (the incremental mean has up to 143 trials).

A sliding window of W trials has the number of trials of the block (W = 40)
and the recency of an incremental mean. Before trial n of the second session
(counted from 1), the window alignment ``window_<W>`` uses the Riemannian
mean of the trials n - W to n - 1 (fewer at the start). It never uses trial
n, a later trial or a label of the second session. W = 20 and W = 80 show
the trend.

This job runs the whole list of batch 7 (same models, seeds and settings) and
then the window alignments, in this order. The window alignments come last
in the stacked test set, so that the batch 7 rows stay at the same place.
The merge (`scripts.sweeps.causal_alignment_window_summary`) compares the
batch 7 rows computed here with the committed rows of batch 7: they must be
equal.

One row per model, alignment and trial of the second session, with the
columns of batch 7 and the column ``window_size``.
"""

from __future__ import annotations

from scripts.sweeps import common
from scripts.sweeps.causal_alignment import Alignment, alignments, compute_alignments, window_alignments

JOB = "causal-alignment-window"


def job_alignments() -> list[Alignment]:
    """The alignments of batch 7, then the sliding windows."""
    return alignments() + window_alignments()


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    return compute_alignments(data, test_subject, network_seed, job_alignments())


def main(arguments=None) -> None:
    common.run_task(JOB, __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
