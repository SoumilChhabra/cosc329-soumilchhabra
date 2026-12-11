"""Run every experiment and write results to results/.

Usage:
    python -m src.run_experiments              # all stages (several hours)
    python -m src.run_experiments main sweep   # selected stages
    python -m src.run_experiments --quick      # 1 trial x 5 folds, ~22 min (main: ~2),
                                               # written to results/quick/

Stages:
    main            5 classifiers, 25 trials x 10-fold CV at the midterm cut-off
    baselines       naive and rule-based baselines on the same folds
    sweep           performance vs cut-off (10% ... 75% of the course)
    ablation        feature-group ablation (each group alone / all but one group)
    imbalance       SMOTE vs no resampling vs class weights
    generalization  train on 2013 -> test on 2014, and leave-one-module-out
    explain         SHAP values for XGBoost on a held-out split
    fairness        subgroup error rates, with and without demographic features
    threshold       precision/recall trade-off for the best model
    mitigation      per-group thresholds that equalise false alarms or recall
                    across deprivation (IMD) bands; needs the main stage
"""
import json
import os
import sys
import time

# --quick must be seen before src.config is imported, because the protocol
# constants are read once at import time.
if "--quick" in sys.argv:
    os.environ["MIDAS_QUICK"] = "1"

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from .config import (BASE_SEED, CUTOFFS, KEYS, LABEL, MODEL_NAMES, N_TRIALS, N_TRIALS_SECONDARY,
                     QUICK, RESULTS_DIR)
from .evaluate import (friedman_nemenyi, metrics, pairwise_wilcoxon, run_cv, scores_of,
                       splits, summarize)
from .features import ALL_FEATURES, FEATURE_GROUPS, build_features
from .models import make_pipeline

R = RESULTS_DIR
BEST = "XGBoost"  # confirmed by the main stage; used by explain/fairness/threshold


def _save(df, name):
    df.to_csv(R / name, index=False)
    print(f"  wrote results/{name} ({len(df)} rows)")


def stage_main():
    df = build_features(0.5)
    folds, oof = run_cv(df, ALL_FEATURES, MODEL_NAMES, N_TRIALS, oof_trial=0)
    _save(folds, "main_folds.csv")
    _save(summarize(folds), "main_summary.csv")
    _save(oof, "main_oof_trial0.csv")

    tests = {m: friedman_nemenyi(folds, m) for m in ("roc_auc", "f1", "recall", "precision")}
    (R / "main_friedman.json").write_text(json.dumps(tests, indent=2))
    _save(pd.concat([pairwise_wilcoxon(folds, m) for m in ("roc_auc", "f1")]), "main_wilcoxon.csv")


def stage_baselines():
    """Baselines need no training, so they're scored on the test folds of the
    same 25 trials as the models."""
    df = build_features(0.5)
    y = df[LABEL].to_numpy()
    rules = {
        # name: (risk score for AUC, binary prediction)
        "Flag everyone": (np.zeros(len(df)), np.ones(len(df), dtype=int)),
        "Missed any assessment": (df["n_missing"].to_numpy(),
                                  (df["n_missing"] > 0).astype(int).to_numpy()),
        "Low engagement (< half median clicks)": (-df["relative_clicks"].to_numpy(),
                                                  (df["relative_clicks"] < 0.5).astype(int).to_numpy()),
        "Missed assessment OR low engagement": (
            df["n_missing"].to_numpy() - df["relative_clicks"].to_numpy(),
            ((df["n_missing"] > 0) | (df["relative_clicks"] < 0.5)).astype(int).to_numpy()),
    }
    rows = []
    for t in range(N_TRIALS):
        for f, (_, te) in enumerate(splits(df, t)):
            for name, (s, p) in rules.items():
                m = metrics(y[te], s[te], p[te])
                if name == "Flag everyone":
                    m["roc_auc"], m["pr_auc"] = 0.5, y[te].mean()
                rows.append({"trial": t, "fold": f, "model": name, **m})
    folds = pd.DataFrame(rows)
    _save(folds, "baselines_folds.csv")
    _save(summarize(folds), "baselines_summary.csv")


def stage_sweep():
    all_folds, pop = [], []
    for c in CUTOFFS:
        df = build_features(c)
        print(f"  cut-off {c:.0%}: n={len(df)}, at-risk={df[LABEL].mean():.3f}")
        pop.append({"cutoff": c, "n_students": len(df), "at_risk_rate": df[LABEL].mean(),
                    "median_cutoff_day": df["cutoff_day"].median()})
        folds, _ = run_cv(df, ALL_FEATURES, MODEL_NAMES, N_TRIALS_SECONDARY, tags={"cutoff": c})
        all_folds.append(folds)
    folds = pd.concat(all_folds)
    _save(folds, "sweep_folds.csv")
    _save(summarize(folds, by=("cutoff", "model")), "sweep_summary.csv")
    _save(pd.DataFrame(pop), "sweep_population.csv")

    # What happens if students who already withdrew are NOT excluded? (inflation check)
    df_all = build_features(0.5, exclude_early_withdrawals=False)
    folds, _ = run_cv(df_all, ALL_FEATURES, [BEST, "Logistic Regression"], N_TRIALS_SECONDARY,
                      tags={"population": "incl. early withdrawals"})
    _save(summarize(folds, by=("population", "model")), "sweep_inclusion_check.csv")


def _ablation_sets():
    sets = {"All features": ALL_FEATURES}
    for g, cols in FEATURE_GROUPS.items():
        sets[f"{g} only"] = cols
    for g in FEATURE_GROUPS:
        sets[f"All except {g}"] = [c for c in ALL_FEATURES if c not in FEATURE_GROUPS[g]]
    return sets


def stage_ablation():
    df = build_features(0.5)
    models = ["XGBoost", "Random Forest", "Logistic Regression"]
    all_folds = []
    for name, cols in _ablation_sets().items():
        print(f"  {name} ({len(cols)} features)")
        folds, _ = run_cv(df, cols, models, N_TRIALS_SECONDARY, tags={"feature_set": name})
        all_folds.append(folds)
    folds = pd.concat(all_folds)
    _save(folds, "ablation_folds.csv")
    _save(summarize(folds, by=("feature_set", "model")), "ablation_summary.csv")


def stage_imbalance():
    df = build_features(0.5)
    models = ["XGBoost", "Random Forest", "Logistic Regression", "SVM"]
    all_folds = []
    for strategy in ("smote", "none", "weight"):
        print(f"  {strategy}")
        folds, _ = run_cv(df, ALL_FEATURES, models, N_TRIALS_SECONDARY, imbalance=strategy,
                          tags={"imbalance": strategy})
        all_folds.append(folds)
    folds = pd.concat(all_folds)
    _save(folds, "imbalance_folds.csv")
    _save(summarize(folds, by=("imbalance", "model")), "imbalance_summary.csv")


def _train_test(df, train_mask, test_mask, model, tags):
    tr, te = df[train_mask], df[test_mask]
    pipe = make_pipeline(model, seed=BASE_SEED)
    pipe.fit(tr[ALL_FEATURES], tr[LABEL])
    s, p = scores_of(pipe, te[ALL_FEATURES]), pipe.predict(te[ALL_FEATURES])
    return {**tags, "model": model, "n_train": len(tr), "n_test": len(te),
            "test_at_risk_rate": te[LABEL].mean(), **metrics(te[LABEL], s, p)}


def stage_generalization():
    df = build_features(0.5)
    rows = []
    year = df["code_presentation"].str[:4]
    for m in MODEL_NAMES:
        rows.append(_train_test(df, year == "2013", year == "2014", m,
                                {"setting": "Temporal (2013 -> 2014)", "held_out": "2014"}))
    for mod in sorted(df["code_module"].unique()):
        for m in MODEL_NAMES:
            rows.append(_train_test(df, df["code_module"] != mod, df["code_module"] == mod, m,
                                    {"setting": "Leave-one-module-out", "held_out": mod}))
        print(f"  held out module {mod}")
    _save(pd.DataFrame(rows), "generalization.csv")


def stage_explain():
    """Fit XGBoost (with SMOTE) on 80% and explain the held-out 20% with SHAP."""
    df = build_features(0.5)
    tr, te = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=BASE_SEED)
    pipe = make_pipeline("XGBoost", seed=BASE_SEED)
    pipe.fit(tr[ALL_FEATURES], tr[LABEL])
    X_te = pd.DataFrame(pipe.named_steps["impute"].transform(te[ALL_FEATURES]),
                        columns=ALL_FEATURES, index=te.index)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    sv = explainer(X_te)
    pd.to_pickle({"values": sv.values, "base_values": sv.base_values, "data": X_te,
                  "raw": te[ALL_FEATURES], "meta": te.drop(columns=ALL_FEATURES),
                  "score": pipe.predict_proba(te[ALL_FEATURES])[:, 1]},
                 R / "shap_xgboost.pkl")

    imp = pd.DataFrame({"feature": ALL_FEATURES, "mean_abs_shap": np.abs(sv.values).mean(0)})
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    imp["group"] = imp["feature"].map(group_of)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    _save(imp, "shap_importance.csv")
    _save(imp.groupby("group", as_index=False)["mean_abs_shap"].sum()
          .sort_values("mean_abs_shap", ascending=False), "shap_group_importance.csv")


def _subgroups(meta):
    imd = meta["imd_band"].str.extract(r"^(\d+)")[0].astype(float)
    return {
        "Gender": meta["gender"].map({"M": "Male", "F": "Female"}),
        "Age band": meta["age_band"],
        "Disability": meta["disability_raw"].map({"Y": "Yes", "N": "No"}),
        "IMD band (deprivation)": pd.cut(imd, [-1, 19, 39, 59, 79, 100],
                                         labels=["0-20% (most deprived)", "20-40%", "40-60%",
                                                 "60-80%", "80-100% (least deprived)"]).astype(str)
                                  .replace("nan", "Unknown"),
        "Highest education": meta["highest_education"],
    }


def stage_fairness():
    df = build_features(0.5).reset_index(drop=True)
    demo = FEATURE_GROUPS["Demographics"]
    variants = {"With demographics": ALL_FEATURES,
                "Without demographics": [c for c in ALL_FEATURES if c not in demo]}
    rows = []
    for vname, cols in variants.items():
        _, oof = run_cv(df, cols, [BEST], 1, oof_trial=0)
        y, s, p = oof[LABEL], oof[f"score::{BEST}"], oof[f"pred::{BEST}"].astype(int)
        for attr, groups in _subgroups(df).items():
            for g in sorted(groups.dropna().unique()):
                mask = (groups == g).to_numpy()
                if mask.sum() < 50:
                    continue
                yy, pp = y[mask], p[mask]
                tp = ((yy == 1) & (pp == 1)).sum()
                fp = ((yy == 0) & (pp == 1)).sum()
                fn = ((yy == 1) & (pp == 0)).sum()
                tn = ((yy == 0) & (pp == 0)).sum()
                rows.append({"variant": vname, "attribute": attr, "group": g, "n": int(mask.sum()),
                             "at_risk_rate": yy.mean(), "flag_rate": pp.mean(),
                             "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                             "false_positive_rate": fp / max(fp + tn, 1),
                             **{"roc_auc": metrics(yy, s[mask], pp)["roc_auc"]}})
    _save(pd.DataFrame(rows), "fairness.csv")


def stage_threshold():
    oof = pd.read_csv(R / "main_oof_trial0.csv")
    y, s = oof[LABEL], oof[f"score::{BEST}"]
    prec, rec, thr = precision_recall_curve(y, s)
    _save(pd.DataFrame({"threshold": np.r_[thr, np.nan], "precision": prec, "recall": rec}),
          "threshold_pr_curve.csv")
    rows = []
    for t in np.round(np.arange(0.1, 0.91, 0.05), 2):
        p = (s >= t).astype(int)
        tp = ((y == 1) & (p == 1)).sum()
        rows.append({"threshold": t, "flagged_pct": p.mean(), "precision": tp / max(p.sum(), 1),
                     "recall": tp / (y == 1).sum(),
                     "missed_at_risk": int(((y == 1) & (p == 0)).sum()),
                     "false_alarms": int(((y == 0) & (p == 1)).sum())})
    _save(pd.DataFrame(rows), "threshold_table.csv")


def _rates(y, p):
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    return {"n": len(y), "flag_rate": p.mean(), "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1), "false_positive_rate": fp / max(fp + tn, 1),
            "missed_at_risk": fn, "false_alarms": fp}


def stage_mitigation():
    """Group-specific thresholds for the IMD (deprivation) bands.

    Policies: one threshold of 0.5 for everyone; per-band thresholds that give
    every band the overall false-positive rate (equal false alarms); and per-band
    thresholds that give every band the overall recall (equal opportunity).
    Thresholds are cross-fitted: chosen on one half of the students and applied
    to the other half, then swapped, so the result is not tuned on its own data."""
    df = build_features(0.5).reset_index(drop=True)
    oof = pd.read_csv(R / "main_oof_trial0.csv")
    m = df[KEYS + ["gender", "age_band", "highest_education", "imd_band", "disability_raw"]].merge(
        oof[KEYS + [LABEL, f"score::{BEST}"]], on=KEYS)
    group = _subgroups(m)["IMD band (deprivation)"].fillna("Unknown").astype(str).to_numpy()
    y, s = m[LABEL].to_numpy(), m[f"score::{BEST}"].to_numpy()

    rng = np.random.default_rng(BASE_SEED)
    ids = m["id_student"].unique()
    half_a = set(rng.choice(ids, len(ids) // 2, replace=False))
    in_a = m["id_student"].isin(half_a).to_numpy()

    def thresholds(fit, policy):
        base = s[fit] >= 0.5
        target_fpr = base[y[fit] == 0].mean()
        target_rec = base[y[fit] == 1].mean()
        out = {}
        for g in np.unique(group):
            gm = fit & (group == g)
            if policy == "equal_fpr":
                out[g] = np.quantile(s[gm & (y == 0)], 1 - target_fpr)
            else:
                out[g] = np.quantile(s[gm & (y == 1)], 1 - target_rec)
        return out

    preds = {"single_0.5": (s >= 0.5).astype(int)}
    used = []
    for policy in ("equal_fpr", "equal_recall"):
        p = np.zeros(len(m), dtype=int)
        for fit, apply in ((in_a, ~in_a), (~in_a, in_a)):
            th = thresholds(fit, policy)
            for g, t in th.items():
                sel = apply & (group == g)
                p[sel] = (s[sel] >= t).astype(int)
                used.append({"policy": policy, "group": g, "threshold": t})
        preds[policy] = p

    rows = []
    for policy, p in preds.items():
        rows.append({"policy": policy, "group": "All students", **_rates(y, p)})
        for g in np.unique(group):
            gm = group == g
            rows.append({"policy": policy, "group": g, **_rates(y[gm], p[gm])})
    _save(pd.DataFrame(rows), "mitigation.csv")
    _save(pd.DataFrame(used).groupby(["policy", "group"], as_index=False)["threshold"].mean(),
          "mitigation_thresholds.csv")


STAGES = {
    "main": stage_main, "baselines": stage_baselines, "sweep": stage_sweep,
    "ablation": stage_ablation, "imbalance": stage_imbalance,
    "generalization": stage_generalization, "explain": stage_explain,
    "fairness": stage_fairness, "threshold": stage_threshold, "mitigation": stage_mitigation,
}

if __name__ == "__main__":
    chosen = [a for a in sys.argv[1:] if a != "--quick"] or list(STAGES)
    unknown = [c for c in chosen if c not in STAGES]
    if unknown:
        sys.exit(f"unknown stage(s): {', '.join(unknown)}. Choose from: {', '.join(STAGES)}")
    if QUICK:
        print(f"QUICK MODE: {N_TRIALS} trial(s) x 5 folds, writing to {R}")
    for name in chosen:
        t = time.time()
        print(f"== {name}")
        STAGES[name]()
        print(f"   done in {time.time() - t:.0f}s")
