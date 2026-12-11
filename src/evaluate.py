"""Repeated stratified, student-grouped cross-validation and statistical tests."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from .config import BASE_SEED, LABEL, N_FOLDS
from .models import make_pipeline


def scores_of(pipe, X):
    """Continuous risk score: probability where available, else SVM margin."""
    if hasattr(pipe[-1], "predict_proba"):  # False for SVC(probability=False)
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def metrics(y, score, pred):
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "accuracy": accuracy_score(y, pred),
    }


def splits(df, trial, n_folds=N_FOLDS):
    """Stratified 10-fold CV, grouped by student so that a student who took the
    same module twice never appears in both train and test. Each trial reshuffles."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=BASE_SEED + trial)
    return list(cv.split(df, df[LABEL], groups=df["id_student"]))


def _fit_eval(X, y, tr, te, model, trial, fold, imbalance, keep_scores):
    seed = BASE_SEED + 1000 * trial + fold
    pos_weight = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
    pipe = make_pipeline(model, seed=seed, imbalance=imbalance, pos_weight=pos_weight)
    pipe.fit(X.iloc[tr], y[tr])
    s = scores_of(pipe, X.iloc[te])
    p = pipe.predict(X.iloc[te])
    row = {"trial": trial, "fold": fold, "model": model, **metrics(y[te], s, p)}
    return row, ((te, s, p) if keep_scores else None)


def run_cv(df, features, models, n_trials, imbalance="smote", oof_trial=None, n_jobs=-1,
           tags=None):
    """Return (per-fold metrics DataFrame, out-of-fold predictions or None).

    All models see identical folds within a trial, so comparisons are paired.
    ``oof_trial``: trial index whose out-of-fold scores/predictions are returned.
    """
    X = df[features].reset_index(drop=True)
    y = df[LABEL].to_numpy()
    tasks = []
    for t in range(n_trials):
        for f, (tr, te) in enumerate(splits(df, t)):
            for m in models:
                tasks.append((tr, te, m, t, f, t == oof_trial))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_fit_eval)(X, y, tr, te, m, t, f, imbalance, keep) for tr, te, m, t, f, keep in tasks)

    rows = pd.DataFrame([r for r, _ in out])
    for k, v in (tags or {}).items():
        rows[k] = v

    oof = None
    if oof_trial is not None:
        oof = df[["code_module", "code_presentation", "id_student", LABEL]].reset_index(drop=True).copy()
        for (_, _, m, *_), (_, extra) in zip(tasks, out):
            if extra is None:
                continue
            te, s, p = extra
            oof.loc[te, f"score::{m}"] = s
            oof.loc[te, f"pred::{m}"] = p
    return rows, oof


def summarize(folds, by=("model",), metric_cols=("precision", "recall", "f1", "roc_auc", "pr_auc")):
    """Mean and std across all folds of all trials."""
    by = list(by)
    g = folds.groupby(by)[list(metric_cols)]
    mean, std = g.mean(), g.std()
    out = mean.join(std, lsuffix="_mean", rsuffix="_std")
    cols = [f"{m}_{s}" for m in metric_cols for s in ("mean", "std")]
    return out[cols].reset_index()


# Critical values of the studentised range / sqrt(2) for alpha = 0.05 (Demsar, 2006).
_Q_ALPHA_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
               9: 3.102, 10: 3.164}


def friedman_nemenyi(folds, metric):
    """Friedman test over per-trial mean scores (trials = blocks), plus Nemenyi
    critical difference and average ranks (rank 1 = best)."""
    per_trial = folds.groupby(["trial", "model"])[metric].mean().unstack()
    stat, p = stats.friedmanchisquare(*[per_trial[c] for c in per_trial.columns])
    ranks = per_trial.rank(axis=1, ascending=False).mean().sort_values()
    k, n = per_trial.shape[1], per_trial.shape[0]
    cd = _Q_ALPHA_05[k] * np.sqrt(k * (k + 1) / (6 * n))
    return {"metric": metric, "friedman_chi2": stat, "p_value": p, "n_blocks": n,
            "cd": cd, "avg_ranks": ranks.to_dict()}


def pairwise_wilcoxon(folds, metric):
    """Paired Wilcoxon signed-rank tests on per-trial means, Holm-corrected."""
    per_trial = folds.groupby(["trial", "model"])[metric].mean().unstack()
    cols = list(per_trial.columns)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = per_trial[cols[i]], per_trial[cols[j]]
            stat, p = stats.wilcoxon(a, b)
            rows.append({"metric": metric, "model_a": cols[i], "model_b": cols[j],
                         "mean_diff": float((a - b).mean()), "p_raw": p})
    res = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    m = len(res)
    adj = np.maximum.accumulate([min(1.0, p * (m - i)) for i, p in enumerate(res["p_raw"])])
    res["p_holm"] = adj
    res["significant_05"] = res["p_holm"] < 0.05
    return res
