"""Project-wide paths and constants.

Quick mode
----------
Setting the environment variable ``MIDAS_QUICK=1`` (or passing ``--quick`` to
``python -m src.run_experiments``, which sets it) switches to a reduced protocol
of 1 trial x 5 folds and three cut-offs. It writes to ``results/quick/`` so the
full results are never overwritten. A full run takes several hours; quick mode
reproduces every table, at lower precision, in about 22 minutes on an
8-core laptop; the main model comparison alone (`--quick main`) takes about 2.
"""
import os
from pathlib import Path

QUICK = os.environ.get("MIDAS_QUICK", "") not in ("", "0")

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / ("quick" if QUICK else "")
FIGURES_DIR = RESULTS_DIR / "figures"

KEYS = ["code_module", "code_presentation", "id_student"]
LABEL = "at_risk"

# Default simulated "midterm" cut-off, as a fraction of each presentation's length.
DEFAULT_CUTOFF = 0.5

# Main experiment protocol (README): 25 trials x 10-fold stratified CV.
N_TRIALS = 1 if QUICK else 25
N_FOLDS = 5 if QUICK else 10
# Secondary analyses (cut-off sweep, ablation, imbalance handling) use a lighter
# protocol to keep total compute reasonable; the main comparison uses the full one.
N_TRIALS_SECONDARY = 1 if QUICK else 5

# Cut-offs for the sweep stage, as fractions of the presentation length.
CUTOFFS = [0.25, 0.5, 0.75] if QUICK else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]

BASE_SEED = 329

MODEL_NAMES = ["Random Forest", "XGBoost", "Logistic Regression", "SVM", "Naive Bayes"]

for d in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
