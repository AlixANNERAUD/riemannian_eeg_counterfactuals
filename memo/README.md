# Project memo

This directory contains the project memo in the PAI2R "Full Paper" format. The memo is written in Typst.

## Files

- `main.typ`: the text of the memo.
- `pai2r.typ`: the page layout. It is a port of the PAI2R LaTeX class `pai2r.cls` to Typst.
- `references.bib`: the bibliography.
- `make_figures.py`: the script that makes the figures.
- `compute_reference_trial.py`: the script that computes the components of the reference trial.
- `tables/`: the output of `compute_reference_trial.py`.
- `figures/`: the figures in vector PDF format.

## Build the memo

Requirements:

- Typst 0.15 or later.
- The Typst package `@preview/cetz:0.5.3`. Typst downloads it at the first build. Figure 1 uses it.
- The fonts URW Gothic, Latin Modern Roman, Latin Modern Sans, Latin Modern Mono and Latin Modern Math.

Run this command from the repository root:

```sh
typst compile memo/main.typ
```

The command writes `memo/main.pdf`. The repository does not keep this file.

## Make the figures again

The figures 2 to 11 come from the committed tables in `results/sweeps/` and `memo/tables/`. The scalp maps use the `colin27_1005` montage of MNE, which is part of the MNE package. The script downloads no data.

Run this command from the repository root:

```sh
PYTHONPATH=. uv run python memo/make_figures.py
```

The script writes the eleven PDF files to `memo/figures/`. The options `--results-directory` and `--output-directory` change the input and output directories.

| Figure in the memo | File | Input tables |
|---|---|---|
| 1 | drawn in `main.typ` | none |
| 2 | `mdm-directions.pdf` | `mdm_directions_summary.csv` |
| 3 | `components.pdf` | `mdm_minimal_rank_trials.csv.gz`, `spdnet_minimal_rank_trials.csv.gz` |
| 4 | `reference-trial.pdf` | `memo/tables/reference_trial_components.csv`, `memo/tables/reference_trial_full_gradient.csv` |
| 5 | `margin-ceiling.pdf` | `mdm_minimum_margin_budget_summary.csv`, `mdm_margin_limit_summary.csv`, `mdm_margin_limit_centres.csv` |
| 6 | `scalp-maps.pdf` | `*_electrode_maps_electrodes.csv` for the three data sets |
| 7 | `montage-differences.pdf` | `control20_readings.csv` |
| 8 | `plausibility.pdf` | `explanation_checks_comparisons.csv` |
| 9 | `mixed-directions.pdf` | `mixed_directions_comparisons.csv` |
| 10 | `class-pairs.pdf` | `class_power_differences.csv`, `class_pairs_subjects.csv`, `*_explanation_checks_maps.csv.gz` for the three class pairs of BNCI2014_001 |
| 11 | `simulated-sources.pdf` | `simulated_sources_maps.csv.gz`, `simulated_sources_subjects.csv` |
| 12 | `rank-two.pdf` | `mdm_rank_two_optimisation_trials.csv.gz`, `spdnet_rank_two_optimisation_trials.csv.gz` |

## Compute the reference trial again

The figure of the reference trial uses two tables in `memo/tables/`. This command computes them again:

```sh
PYTHONPATH=. uv run python memo/compute_reference_trial.py
```

The script downloads subject 1 of BNCI2014_001 with MOABB and trains the SPDNet on CPU (about 6 minutes on a small virtual machine). It stops if the eigenvalues or the flip distances differ from the committed tables of the sweeps.

## Fonts

The class `pai2r.cls` uses TeX Gyre Adventor for the PAI2R wordmark and the paper type. `pai2r.typ` uses URW Gothic in its place. URW Gothic has the same design. It is part of the URW base 35 fonts (Debian package `fonts-urw-base35`). The text uses Latin Modern, as the LaTeX class does.

## Sources of the numbers

All numbers in the memo come from `RESULTS.md`, `results/sweeps/README.md` and the notebooks. The figure of the reference trial comes from `memo/tables/`.
