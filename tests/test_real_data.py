"""Checks against the real OULAD data and the saved results.

Skipped automatically when data/raw/ is empty (for example on CI). Run only these:

    pytest -m realdata
"""
import pandas as pd
import pytest

from src.config import KEYS, LABEL, ROOT
from src.evaluate import run_cv, summarize

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not (RAW / "studentInfo.csv").exists(),
                       reason="real OULAD data not found in data/raw/"),
]


@pytest.fixture(scope="module")
def mid():
    from src.features import build_features
    return build_features(0.5)


def test_raw_data_has_all_enrolments():
    info = pd.read_csv(RAW / "studentInfo.csv", na_values="?")
    assert len(info) == 32_593
    assert not info.duplicated(KEYS).any()


def test_midpoint_population_matches_report(mid):
    """Numbers quoted in the report: 24,612 enrolments, 37.5% at risk."""
    assert len(mid) == 24_612
    assert mid[LABEL].mean() == pytest.approx(0.375, abs=0.001)


def test_no_early_withdrawals_remain(mid):
    reg = pd.read_csv(RAW / "studentRegistration.csv", na_values="?")
    m = mid[KEYS + ["cutoff_day"]].merge(reg, on=KEYS)
    assert not (m["date_unregistration"] < m["cutoff_day"]).any()


@pytest.mark.slow
def test_model_quality_on_real_data(mid):
    """The model test: one trial of 10-fold CV. XGBoost must reach ROC-AUC 0.88
    and F1 0.72, and beat the best rule-based baseline (AUC 0.824, F1 0.697)."""
    from src.features import ALL_FEATURES
    folds, _ = run_cv(mid, ALL_FEATURES, ["XGBoost"], n_trials=1)
    s = summarize(folds).set_index("model").loc["XGBoost"]
    assert s["roc_auc_mean"] >= 0.88
    assert s["f1_mean"] >= 0.72
    assert s["roc_auc_mean"] > 0.824 and s["f1_mean"] > 0.697


@pytest.mark.skipif(not (RESULTS / "main_folds.csv").exists(), reason="no saved results")
def test_saved_main_results_are_complete_and_consistent():
    """The saved full run has every fold of every trial for every model, and
    the summary agrees with the folds."""
    folds = pd.read_csv(RESULTS / "main_folds.csv")
    assert len(folds) == 25 * 10 * 5
    assert folds.groupby("model").size().eq(250).all()
    summary = pd.read_csv(RESULTS / "main_summary.csv").set_index("model")
    recomputed = folds.groupby("model")["roc_auc"].mean()
    pd.testing.assert_series_equal(summary["roc_auc_mean"], recomputed, check_names=False)
    assert summary.loc["XGBoost", "roc_auc_mean"] == pytest.approx(0.905, abs=0.002)
