"""Building one feature row per student x module presentation at a cut-off.

Only information dated strictly before the cut-off day is used. The cut-off is a
fraction of each presentation's length (``courses.module_presentation_length``),
so ``cutoff=0.5`` is the course midpoint.

See ``docs/feature_engineering.md`` for the reasoning behind each decision.
"""
import numpy as np
import pandas as pd

from . import data
from .config import DEFAULT_CUTOFF, KEYS, LABEL, PROCESSED_DIR

# Label: 1 = Fail or Withdrawn, 0 = Pass or Distinction.
AT_RISK = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}

EDUCATION_ORDER = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}
AGE_ORDER = {"0-35": 0, "35-55": 1, "55<=": 2}

ENGAGEMENT_GROUPS = ["content", "resource", "subpage", "homepage", "quiz", "url", "other"]

FEATURE_GROUPS = {
    "Demographics": [
        "gender_male", "age_band_ord", "education_ord", "imd_band_ord", "imd_missing",
        "disability", "num_of_prev_attempts", "studied_credits", "date_registration",
    ],
    "Engagement": [
        "total_clicks", "relative_clicks", "active_days", "active_weeks", "clicks_per_week",
        "precourse_clicks", "last14_clicks", "days_since_last_active", "first_active_day",
        "engagement_trend",
    ] + [f"clicks_{g}" for g in ENGAGEMENT_GROUPS],
    "Forum": ["forum_clicks", "forum_active_days", "forum_share", "forum_relative"],
    "Assessment": [
        "n_assess_due", "n_submitted", "n_missing", "missing_rate", "n_late",
        "mean_submission_delay", "mean_score", "weighted_score", "min_score", "n_failed",
        "first_score", "first_missed", "has_score",
    ],
}
ALL_FEATURES = [f for fs in FEATURE_GROUPS.values() for f in fs]

# Raw columns kept alongside the features for EDA and the fairness analysis.
META = ["gender", "age_band", "highest_education", "imd_band", "disability_raw",
        "final_result", "cutoff_day", "module_presentation_length"]


def _population(cutoff, exclude_early_withdrawals):
    info = data.load_student_info()
    reg = data.load_registration()
    courses = data.load_courses()
    df = info.merge(reg, on=KEYS, how="left").merge(
        courses, on=["code_module", "code_presentation"], how="left")
    df["cutoff_day"] = np.round(cutoff * df["module_presentation_length"]).astype(int)
    df["withdrew_before_cutoff"] = df["date_unregistration"] < df["cutoff_day"]
    if exclude_early_withdrawals:
        df = df[~df["withdrew_before_cutoff"]].copy()
    df[LABEL] = df["final_result"].map(AT_RISK).astype(int)
    return df.reset_index(drop=True)


def _demographics(df):
    out = pd.DataFrame(index=df.index)
    out["gender_male"] = (df["gender"] == "M").astype(int)
    out["age_band_ord"] = df["age_band"].map(AGE_ORDER)
    out["education_ord"] = df["highest_education"].map(EDUCATION_ORDER)
    # "0-10%", "10-20" (sic, no % in the raw data), ... "90-100%" -> 0..9
    imd_lower = df["imd_band"].str.extract(r"^(\d+)")[0].astype(float)
    out["imd_band_ord"] = imd_lower / 10
    out["imd_missing"] = df["imd_band"].isna().astype(int)
    out["disability"] = (df["disability"] == "Y").astype(int)
    out["num_of_prev_attempts"] = df["num_of_prev_attempts"]
    out["studied_credits"] = df["studied_credits"]
    out["date_registration"] = df["date_registration"]
    return out


def _engagement(df):
    daily = data.load_daily_clicks()
    pop = df[KEYS + ["cutoff_day"]]
    d = daily.merge(pop, on=KEYS, how="inner")
    d = d[d["date"] < d["cutoff_day"]]

    per_day = d.groupby(KEYS + ["date", "cutoff_day"], as_index=False)["sum_click"].sum()
    g = per_day.groupby(KEYS)
    agg = pd.DataFrame({
        "total_clicks": g["sum_click"].sum(),
        "active_days": g["date"].nunique(),
        "first_active_day": g["date"].min(),
        "last_active_day": g["date"].max(),
    })
    per_day["week"] = np.floor_divide(per_day["date"], 7)
    agg["active_weeks"] = per_day[per_day["date"] >= 0].groupby(KEYS)["week"].nunique()
    in_course = per_day[per_day["date"] >= 0]
    agg["course_clicks"] = in_course.groupby(KEYS)["sum_click"].sum()
    agg["precourse_clicks"] = per_day[per_day["date"] < 0].groupby(KEYS)["sum_click"].sum()
    agg["last14_clicks"] = (
        per_day[per_day["date"] >= per_day["cutoff_day"] - 14].groupby(KEYS)["sum_click"].sum())
    agg["second_half_clicks"] = (
        in_course[in_course["date"] >= in_course["cutoff_day"] / 2].groupby(KEYS)["sum_click"].sum())

    by_group = d.pivot_table(index=KEYS, columns="activity_group", values="sum_click",
                             aggfunc="sum", fill_value=0)
    forum_days = d[d["activity_group"] == "forum"].groupby(KEYS)["date"].nunique()

    out = df[KEYS + ["cutoff_day"]].merge(agg.reset_index(), on=KEYS, how="left")
    out = out.merge(by_group.reset_index(), on=KEYS, how="left")
    out = out.merge(forum_days.rename("forum_active_days").reset_index(), on=KEYS, how="left")

    count_cols = ["total_clicks", "active_days", "active_weeks", "course_clicks",
                  "precourse_clicks", "last14_clicks", "second_half_clicks",
                  "forum_active_days"] + list(by_group.columns)
    out[count_cols] = out[count_cols].fillna(0)

    res = pd.DataFrame(index=df.index)
    res["total_clicks"] = out["total_clicks"]
    # Clicks relative to the median student in the same presentation: makes
    # modules with very different VLE designs comparable.
    med = out.groupby(["code_module", "code_presentation"])["total_clicks"].transform("median")
    res["relative_clicks"] = out["total_clicks"] / med.replace(0, 1)
    res["active_days"] = out["active_days"]
    res["active_weeks"] = out["active_weeks"]
    res["clicks_per_week"] = out["course_clicks"] / (out["cutoff_day"] / 7)
    res["precourse_clicks"] = out["precourse_clicks"]
    res["last14_clicks"] = out["last14_clicks"]
    # Never active -> treat as inactive since before the course started.
    res["days_since_last_active"] = (out["cutoff_day"] - out["last_active_day"]).fillna(
        out["cutoff_day"] + 30)
    res["first_active_day"] = out["first_active_day"].fillna(out["cutoff_day"])
    res["engagement_trend"] = out["second_half_clicks"] / (out["course_clicks"] + 1)
    for grp in ENGAGEMENT_GROUPS:
        res[f"clicks_{grp}"] = out[grp] if grp in out else 0

    forum = out["forum"] if "forum" in out else 0
    res["forum_clicks"] = forum
    res["forum_active_days"] = out["forum_active_days"]
    res["forum_share"] = forum / (out["total_clicks"] + 1)
    fmed = pd.Series(forum).groupby([out["code_module"], out["code_presentation"]]).transform("median")
    res["forum_relative"] = forum / fmed.replace(0, 1)
    return res


def _assessment(df):
    assess = data.load_assessments()
    sa = data.load_student_assessment()
    # Coursework only (TMA = tutor-marked, CMA = computer-marked). Exams fall at the
    # end of the course, and assessments with no due date can't be placed in time.
    assess = assess[(assess["assessment_type"] != "Exam") & assess["date"].notna()]
    pop = df[KEYS + ["cutoff_day"]]
    due = pop.merge(assess, on=["code_module", "code_presentation"])
    due = due[due["date"] < due["cutoff_day"]]
    due = due.merge(sa, on=["id_assessment", "id_student"], how="left")

    # A submission only counts if it was made before the cut-off.
    submitted = due["date_submitted"].notna() & (due["date_submitted"] < due["cutoff_day"])
    due["submitted"] = submitted.astype(int)
    due["late"] = (submitted & (due["date_submitted"] > due["date"])).astype(int)
    due["delay"] = np.where(submitted, due["date_submitted"] - due["date"], np.nan)
    due["score_known"] = np.where(submitted, due["score"], np.nan)
    due["failed"] = (due["score_known"] < 40).astype(int)
    due["w"] = np.where(due["score_known"].notna(), due["weight"], 0)
    due["ws"] = due["score_known"].fillna(0) * due["w"]

    g = due.groupby(KEYS)
    agg = pd.DataFrame({
        "n_assess_due": g.size(),
        "n_submitted": g["submitted"].sum(),
        "n_late": g["late"].sum(),
        "mean_submission_delay": g["delay"].mean(),
        "mean_score": g["score_known"].mean(),
        "min_score": g["score_known"].min(),
        "n_failed": g["failed"].sum(),
        "wsum": g["w"].sum(),
        "wssum": g["ws"].sum(),
    })
    first = due.sort_values("date").groupby(KEYS).first()
    agg["first_score"] = first["score_known"]
    agg["first_missed"] = 1 - first["submitted"]

    out = df[KEYS].merge(agg.reset_index(), on=KEYS, how="left")
    res = pd.DataFrame(index=df.index)
    for c in ["n_assess_due", "n_submitted", "n_late", "n_failed"]:
        res[c] = out[c].fillna(0)
    res["n_missing"] = res["n_assess_due"] - res["n_submitted"]
    res["missing_rate"] = res["n_missing"] / res["n_assess_due"].replace(0, np.nan)
    res["missing_rate"] = res["missing_rate"].fillna(0)
    res["mean_submission_delay"] = out["mean_submission_delay"]
    res["mean_score"] = out["mean_score"]
    # Weighted by assessment weight; falls back to the plain mean when every known
    # score has weight 0 (some CMAs are formative).
    res["weighted_score"] = np.where(out["wsum"] > 0, out["wssum"] / out["wsum"], out["mean_score"])
    res["min_score"] = out["min_score"]
    res["first_score"] = out["first_score"]
    res["first_missed"] = out["first_missed"].fillna(0)
    res["has_score"] = out["mean_score"].notna().astype(int)
    # Remaining NaNs (no score known yet) are imputed inside the CV pipeline.
    return res


def build_features(cutoff=DEFAULT_CUTOFF, exclude_early_withdrawals=True, use_cache=True):
    """Return a DataFrame with KEYS, LABEL, META columns and ALL_FEATURES."""
    tag = f"features_cut{int(round(cutoff * 100)):02d}_{'excl' if exclude_early_withdrawals else 'all'}.pkl"
    cache = PROCESSED_DIR / tag
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    df = _population(cutoff, exclude_early_withdrawals)
    feats = pd.concat([_demographics(df), _engagement(df), _assessment(df)], axis=1)
    meta = df[["gender", "age_band", "highest_education", "imd_band", "final_result",
               "cutoff_day", "module_presentation_length"]].copy()
    meta["disability_raw"] = df["disability"]
    out = pd.concat([df[KEYS + [LABEL]], meta, feats[ALL_FEATURES]], axis=1)
    out.to_pickle(cache)
    return out
