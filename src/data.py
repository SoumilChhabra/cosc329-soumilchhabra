"""Loading the raw OULAD tables.

The UCI distribution of OULAD encodes missing values as "?", so every table is
read with ``na_values="?"``. ``studentVle.csv`` (10.6M rows) is aggregated once to
one row per student x day x activity type and cached, which makes every later
feature build fast.
"""
import pandas as pd

from .config import KEYS, PROCESSED_DIR, RAW_DIR


def _read(name, **kw):
    return pd.read_csv(RAW_DIR / f"{name}.csv", na_values="?", **kw)


def load_student_info():
    return _read("studentInfo")


def load_registration():
    return _read("studentRegistration")


def load_courses():
    return _read("courses")


def load_assessments():
    return _read("assessments")


def load_student_assessment():
    return _read("studentAssessment")


def load_vle():
    return _read("vle")


# Activity types are grouped into a handful of interpretable categories.
ACTIVITY_GROUPS = {
    "forumng": "forum",
    "oucontent": "content",
    "resource": "resource",
    "subpage": "subpage",
    "homepage": "homepage",
    "quiz": "quiz",
    "externalquiz": "quiz",
    "url": "url",
}


def load_daily_clicks():
    """Clicks per student per day per activity group (cached)."""
    cache = PROCESSED_DIR / "daily_clicks.pkl"
    if cache.exists():
        return pd.read_pickle(cache)

    vle = load_vle()[["id_site", "activity_type"]]
    vle["activity_group"] = vle["activity_type"].map(ACTIVITY_GROUPS).fillna("other")

    sv = _read(
        "studentVle",
        dtype={"code_module": "category", "code_presentation": "category",
               "id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"},
    )
    sv = sv.merge(vle[["id_site", "activity_group"]], on="id_site", how="left")
    sv["activity_group"] = sv["activity_group"].fillna("other")
    daily = (
        sv.groupby(KEYS + ["date", "activity_group"], observed=True)["sum_click"]
        .sum()
        .reset_index()
    )
    daily["code_module"] = daily["code_module"].astype(str)
    daily["code_presentation"] = daily["code_presentation"].astype(str)
    daily.to_pickle(cache)
    return daily
