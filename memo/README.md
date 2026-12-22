# Project memo

This directory contains the project memo in the PAI2R "Full Paper" format. The memo is written in Typst.

## Files

- `main.typ`: the text of the memo.
- `pai2r.typ`: the page layout. It is a port of the PAI2R LaTeX class `pai2r.cls` to Typst.
- `references.bib`: the bibliography.
- `make_figures.py`: the script that makes the figures.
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

The figures 2 to 7 come from the committed tables in `results/sweeps/`. The scalp maps use the `colin27_1005` montage of MNE, which is part of the MNE package. The script downloads no data.

Run this command from the repository root:

```sh
PYTHONPATH=. uv run python memo/make_figures.py
```

The script writes the six PDF files to `memo/figures/`. The options `--results-directory` and `--output-directory` change the input and output directories.

| Figure in the memo | File | Input tables |
|---|---|---|
| 1 | drawn in `main.typ` | none |
| 2 | `mdm-directions.pdf` | `mdm_directions_summary.csv` |
| 3 | `components.pdf` | `mdm_minimal_rank_trials.csv.gz`, `spdnet_minimal_rank_trials.csv.gz` |
| 4 | `margin-ceiling.pdf` | `mdm_minimum_margin_budget_summary.csv`, `mdm_margin_limit_summary.csv`, `mdm_margin_limit_centres.csv` |
| 5 | `scalp-maps.pdf` | `*_electrode_maps_electrodes.csv` for the three data sets |
| 6 | `montage-differences.pdf` | `control20_readings.csv` |
| 7 | `rank-two.pdf` | `mdm_rank_two_optimisation_trials.csv.gz`, `spdnet_rank_two_optimisation_trials.csv.gz` |

## Fonts

The class `pai2r.cls` uses TeX Gyre Adventor for the PAI2R wordmark and the paper type. `pai2r.typ` uses URW Gothic in its place. URW Gothic has the same design. It is part of the URW base 35 fonts (Debian package `fonts-urw-base35`). The text uses Latin Modern, as the LaTeX class does.

## Sources of the numbers

All numbers in the memo come from `RESULTS.md`, `results/sweeps/README.md` and the notebooks. The memo does not contain new computations.
