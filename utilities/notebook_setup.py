"""Common setup of the notebooks: warning filters, figure style and MNE log level."""

import warnings


def configure_notebook() -> None:
    """Prepare a notebook session.

    - Hide two harmless warnings that MOABB and MNE repeat at each loading.
    - Select the seaborn style `whitegrid` for every figure.
    - Keep only the warnings and errors of MNE.

    The function does not change the path of the Python modules. A notebook
    adds the repository root to `sys.path` before it imports `utilities`.
    """
    import mne
    import seaborn as sns

    warnings.filterwarnings("ignore", message="Montage name 'standard_1005'")
    warnings.filterwarnings("ignore", message="IProgress not found")
    sns.set_theme(style="whitegrid")
    mne.set_log_level("WARNING")
