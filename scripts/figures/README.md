# Figure scripts

These scripts make the PNG figures 01 to 18 of the supervisor report. The text of the figures is in French.

## Requirements

- Install the environment as described in the main `README.md` (`uv sync --extra cpu`).
- Figures 11 to 14 and 16 to 18 load the dataset BNCI2014_001 through MOABB. The first run downloads it.
- `make_projections.py` (figures 11 to 14) and `make_method_heatmaps.py` (figures 17 and 18) each train one SPDNet on the CPU. This takes about 1 to 2 minutes.
- No script needs the cluster. Apart from the dataset, all inputs are in `results/`, `notebooks/` and `utilities/`.

## Regenerate all figures

Run this command from the repository root:

```bash
for script in make_figures make_projections make_method_two make_method_heatmaps; do
    uv run python scripts/figures/$script.py
done
```

The scripts write to `figures/` at the repository root. Use `--output-directory DIRECTORY` to write somewhere else:

```bash
uv run python scripts/figures/make_figures.py --output-directory /path/to/directory
```

Run the scripts one at a time on a machine with little memory.

## Figures

| File | Script | What it shows |
|---|---|---|
| `01-precision-par-sujet.png` | `make_figures.py` | Accuracy of the MDM and of the SPDNet for each of the 9 subjects. |
| `02-mdm-directions-rang1.png` | `make_figures.py` | MDM: flip rate and flip distance of five counterfactual directions. |
| `03-mdm-marge-minimale-kappa.png` | `make_figures.py` | MDM: share of trials that reach the margin kappa, as a function of the budget. |
| `04-plafond-thompson-par-sujet.png` | `make_figures.py` | Thompson distance between the class centres of each subject. It limits the margin of a rank-one change. |
| `05-entre-sujets-alignement.png` | `make_figures.py` | Accuracy between subjects, with and without alignment. The alignment uses the statistics of the whole test session (offline); figure 25 shows the causal version. |
| `06-spdnet-rang2-contre-rang1.png` | `make_figures.py` | SPDNet: flip distance of the rank-two change compared with the rank-one change. |
| `07-notebook05-essai-exemple.png` | `make_figures.py` | MDM: decision margin along two rays for trial 0 of the test set of subject 1. Image copied from the saved output of notebook 05. |
| `08-notebook05-filtre-et-motif.png` | `make_figures.py` | MDM: covariance change M − C (µV²) of three candidate counterfactuals. Image copied from notebook 05. The file name is kept for compatibility. |
| `09-notebook05-filtre-et-motif-suite.png` | `make_figures.py` | MDM: pattern v and filter w of the rank-one change, drawn as scalp maps with one shared colour scale. Second image of the same cell of notebook 05. |
| `10-notebook09-motifs-rang2.png` | `make_figures.py` | Normalised pattern v (top) and filter w (bottom) of SPDNet axis 1, SPDNet axis 2 and the MDM axis, for one trial of subject 1. Image copied from notebook 09. |
| `11-projection-mdm-plan-des-distances.png` | `make_projections.py` | MDM: counterfactual paths in the plane of the distances to the two class centres. |
| `12-coupe-mdm-autour-d-un-essai.png` | `make_projections.py` | MDM: exact slice of the decision margin around one trial. |
| `13-coupe-spdnet-rang2.png` | `make_projections.py` | SPDNet: exact slice of the margin in the plane of the two strongest gradient axes. |
| `14-projection-3d-espace-tangent.png` | `make_projections.py` | Approximate 3D view of the paths. Principal component analysis in the tangent space. |
| `15-comparaison-dimitri-oceane.png` | `make_figures.py` | Accuracy of the code of Océane and of Dimitri compared with the code of this project. |
| `16-methode-2-axe-optimise.png` | `make_method_two.py` | Method 2: flip distance when the rank-one axis turns away from the gradient axis, and the descent. |
| `17-mdm-changements-par-methode.png` | `make_method_heatmaps.py` | MDM: change of the covariance matrix made by each method, on one trial. |
| `18-spdnet-changements-par-methode.png` | `make_method_heatmaps.py` | SPDNet: same as figure 17. |

## Notes

- `figure_tools.py` holds the command line, the style and the save code that the scripts share, and the reference trials of figures 11 to 14 and 16 to 18.
- Figures 07 to 10 are not computed. The script extracts them from the saved cell outputs of notebooks 05 and 09. It finds each cell by its nbformat cell id and stops if the cell or the number of images is wrong. Keep these cell ids when you edit the notebooks.
- Figures 11 to 14 and 16 to 18 use subject 1 and split seed 0 of the 80/20 split, as the notebooks do.
- Figures 17 and 18 take the counterfactual at the first flip. The "full gradient" column follows the Riemannian gradient (affine-invariant metric) along the geodesic, as the Riemannian fast gradient method of Dimitri does. Its amplitude is searched, not fixed.
- Re-running a script rewrites its PNG files. The data and the seeds are fixed, so the figures are the same on the same software versions.
