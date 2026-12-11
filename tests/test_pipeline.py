"""Model pipelines, cross-validation splits and statistics."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import LABEL, MODEL_NAMES
from src.evaluate import (friedman_nemenyi, metrics, pairwise_wilcoxon, run_cv, splits,
                          summarize)
from src.features import ALL_FEATURES
from src.models import make_pipeline, needs_scaling


class Recorder(BaseEstimator, ClassifierMixin):
    """Stand-in classifier that records what the pipeline feeds it."""

    def fit(self, X, y):
        self.fit_counts_ = np.bincount(np.asarray(y).astype(int))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        self.predict_n_ = len(X)
        return np.tile([0.5, 0.5], (len(X), 1))

    def predict(self, X):
        self.predict_n_ = len(X)
        return np.zeros(len(X), dtype=int)


def _imbalanced(n=400, pos=0.2, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, 4)) + y[:, None], columns=list("abcd"))
    X.iloc[::17, 0] = np.nan  # the imputer must cope with gaps
    return X, y


# --- SMOTE and pipelines ---------------------------------------------------------

def test_smote_resamples_training_data_only():
    """SMOTE must balance the classes the classifier is fitted on, but never
    touch the data it predicts on: test folds keep their real class mix."""
    X, y = _imbalanced()
    pipe = make_pipeline("Logistic Regression", imbalance="smote")
    pipe.set_params(clf=Recorder())
    pipe.fit(X.iloc[:300], y[:300])
    counts = pipe.named_steps["clf"].fit_counts_
    assert counts[0] == counts[1], "classifier should be trained on balanced data"
    assert counts.sum() > 300, "SMOTE should have added synthetic minority rows"

    pipe.predict(X.iloc[300:])
    assert pipe.named_steps["clf"].predict_n_ == 100, "test rows must not be resampled"


@pytest.mark.parametrize("imbalance,has_smote", [("smote", True), ("none", False),
                                                 ("weight", False)])
def test_imbalance_options(imbalance, has_smote):
    pipe = make_pipeline("Random Forest", imbalance=imbalance)
    assert ("smote" in pipe.named_steps) == has_smote
    cw = pipe.named_steps["clf"].class_weight
    assert cw == ("balanced" if imbalance == "weight" else None)


def test_xgboost_class_weight_uses_pos_weight():
    pipe = make_pipeline("XGBoost", imbalance="weight", pos_weight=1.7)
    assert pipe.named_steps["clf"].get_params()["scale_pos_weight"] == 1.7


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_and_scores(name):
    X, y = _imbalanced()
    pipe = make_pipeline(name, seed=1).fit(X.iloc[:300], y[:300])
    assert ("scale" in pipe.named_steps) == needs_scaling(name)
    pred = pipe.predict(X.iloc[300:])
    assert set(np.unique(pred)) <= {0, 1}


# --- splits ----------------------------------------------------------------------

@pytest.fixture
def features_df(oulad):
    return oulad(cutoff=0.5).reset_index(drop=True)


def test_folds_partition_the_data(features_df):
    folds = splits(features_df, trial=0)
    tests = np.concatenate([te for _, te in folds])
    assert sorted(tests) == list(range(len(features_df)))
    for tr, te in folds:
        assert not set(tr) & set(te)


def test_no_student_in_both_train_and_test(features_df):
    """The synthetic data has the same students in two presentations, like
    students who retake a module. They must never straddle a split."""
    ids = features_df["id_student"].to_numpy()
    assert features_df["id_student"].duplicated().any(), "fixture needs repeat students"
    for t in range(3):
        for tr, te in splits(features_df, trial=t):
            assert not set(ids[tr]) & set(ids[te])


def test_folds_are_stratified(features_df):
    rate = features_df[LABEL].mean()
    for _, te in splits(features_df, trial=0):
        assert abs(features_df[LABEL].iloc[te].mean() - rate) < 0.15


def test_splits_are_reproducible_and_differ_between_trials(features_df):
    a = [te.tolist() for _, te in splits(features_df, trial=0)]
    b = [te.tolist() for _, te in splits(features_df, trial=0)]
    c = [te.tolist() for _, te in splits(features_df, trial=1)]
    assert a == b
    assert a != c


# --- end to end --------------------------------------------------------------------

def test_cross_validation_end_to_end_beats_chance_and_is_reproducible(features_df):
    models = ["XGBoost", "Logistic Regression"]
    r1, oof = run_cv(features_df, ALL_FEATURES, models, n_trials=1, oof_trial=0, n_jobs=1)
    r2, _ = run_cv(features_df, ALL_FEATURES, models, n_trials=1, n_jobs=1)
    pd.testing.assert_frame_equal(r1, r2)

    summary = summarize(r1).set_index("model")
    assert (summary["roc_auc_mean"] > 0.75).all()
    # Out-of-fold predictions cover every row exactly once.
    for m in models:
        assert oof[f"score::{m}"].notna().all()


# --- metrics and statistics -----------------------------------------------------------

def test_metrics_on_a_known_case():
    y = np.array([1, 1, 0, 0])
    m = metrics(y, score=np.array([0.9, 0.4, 0.6, 0.1]), pred=np.array([1, 0, 1, 0]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["roc_auc"] == 0.75 and m["accuracy"] == 0.5


def _fake_folds(n_trials=10):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(n_trials):
        for f in range(5):
            for model, base in [("A", 0.9), ("B", 0.8), ("C", 0.7)]:
                rows.append({"trial": t, "fold": f, "model": model,
                             "roc_auc": base + rng.normal(0, 0.005)})
    return pd.DataFrame(rows)


def test_friedman_ranks_the_clearly_best_model_first():
    res = friedman_nemenyi(_fake_folds(), "roc_auc")
    assert res["avg_ranks"] == {"A": 1.0, "B": 2.0, "C": 3.0}
    assert res["p_value"] < 0.001
    assert res["n_blocks"] == 10


def test_holm_correction_is_monotone_and_conservative():
    res = pairwise_wilcoxon(_fake_folds(), "roc_auc")
    assert len(res) == 3
    assert (res["p_holm"] >= res["p_raw"]).all()
    assert res["p_holm"].is_monotonic_increasing
    assert res["significant_05"].all()
