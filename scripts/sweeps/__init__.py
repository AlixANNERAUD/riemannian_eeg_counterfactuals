"""Parameter sweeps of the notebook protocols, run on a Slurm cluster.

Each sweep job has one entry point that computes one task (for example one
subject and one split) and writes one result file. `merge_results` combines
the result files into the CSV tables of `results/sweeps/`.
"""
