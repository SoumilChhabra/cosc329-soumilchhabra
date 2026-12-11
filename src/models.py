"""Classifier pipelines.

Every model is an ``imblearn`` Pipeline, so imputation, scaling and SMOTE are
fitted inside each training fold only. Test folds keep the real class balance and
are never resampled.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _classifier(name, seed, class_weight=None):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=1,
                                      class_weight=class_weight, random_state=seed)
    if name == "XGBoost":
        spw = class_weight if isinstance(class_weight, float) else 1.0
        return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=1,
                             scale_pos_weight=spw, eval_metric="logloss", random_state=seed)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=class_weight)
    if name == "SVM":
        # RBF kernel; scores come from decision_function (no Platt scaling needed
        # for ROC-AUC, and it avoids an extra internal CV per fit).
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=class_weight,
                   random_state=seed)
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError(name)


def needs_scaling(name):
    return name not in ("Random Forest", "XGBoost")


def make_pipeline(name, seed=0, imbalance="smote", pos_weight=None):
    """imbalance: 'smote' (default), 'none', or 'weight' (class weights, no resampling)."""
    cw = None
    if imbalance == "weight":
        cw = pos_weight if name == "XGBoost" else "balanced"
    steps = [("impute", SimpleImputer(strategy="median"))]
    if needs_scaling(name):
        # Yeo-Johnson + standardisation: click counts are extremely right-skewed.
        steps.append(("scale", PowerTransformer(method="yeo-johnson")))
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("clf", _classifier(name, seed, cw)))
    return Pipeline(steps)
