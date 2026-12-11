"""Feature building: label, population, cut-off, leakage and feature semantics.

All tests here run on the synthetic OULAD (tests/synthetic.py), so they need no
raw data.
"""
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from src.config import KEYS, LABEL
from src.features import ALL_FEATURES, AT_RISK, FEATURE_GROUPS


def _cutoff_days(tables, cutoff):
    c = tables["courses"]
    return dict(zip(zip(c["code_module"], c["code_presentation"]),
                    np.round(cutoff * c["module_presentation_length"]).astype(int)))


def _feats(df):
    return df.set_index(KEYS)[ALL_FEATURES].sort_index()


# --- feature list -------------------------------------------------------------

def test_feature_groups_are_disjoint_and_complete():
    names = [f for fs in FEATURE_GROUPS.values() for f in fs]
    assert len(names) == len(set(names)) == len(ALL_FEATURES) == 43
    assert {g: len(fs) for g, fs in FEATURE_GROUPS.items()} == {
        "Demographics": 9, "Engagement": 17, "Forum": 4, "Assessment": 13}


def test_build_returns_one_numeric_row_per_enrolment(oulad):
    df = oulad()
    assert not df.duplicated(KEYS).any()
    assert list(df[ALL_FEATURES].columns) == ALL_FEATURES
    assert all(pd.api.types.is_numeric_dtype(df[c]) for c in ALL_FEATURES)
    # Some NaN is expected (no score yet; imputed in the pipeline), but never a whole column.
    assert not df[ALL_FEATURES].isna().all().any()


# --- label and population -----------------------------------------------------

def test_label_mapping():
    assert AT_RISK == {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}


def test_label_matches_final_result(oulad):
    df = oulad()
    assert (df[LABEL] == df["final_result"].map(AT_RISK)).all()
    assert set(df[LABEL]) == {0, 1}


@pytest.mark.parametrize("cutoff", [0.25, 0.5, 0.75])
def test_cutoff_day_is_fraction_of_presentation_length(oulad, tables, cutoff):
    df = oulad(tables, cutoff=cutoff)
    days = _cutoff_days(tables, cutoff)
    expected = [days[(m, p)] for m, p in zip(df["code_module"], df["code_presentation"])]
    assert (df["cutoff_day"].to_numpy() == expected).all()


def test_students_who_withdrew_before_cutoff_are_excluded(oulad, tables):
    days = _cutoff_days(tables, 0.5)
    reg = tables["studentRegistration"]
    early = reg[reg["date_unregistration"] < [days[(m, p)] for m, p in
                                               zip(reg["code_module"], reg["code_presentation"])]]
    assert len(early) > 0, "fixture should contain early withdrawals"

    kept = oulad(tables, cutoff=0.5)
    everyone = oulad(tables, cutoff=0.5, exclude_early_withdrawals=False)
    early_keys = set(map(tuple, early[KEYS].to_numpy()))
    assert early_keys.isdisjoint(map(tuple, kept[KEYS].to_numpy()))
    assert len(everyone) == len(tables["studentInfo"])
    assert len(kept) == len(everyone) - len(early)


# --- leakage ------------------------------------------------------------------

def _scramble_future(tables, cutoff, seed=1):
    """Change everything dated on or after the cut-off, and nothing before it."""
    rng = np.random.default_rng(seed)
    t = {k: v.copy() for k, v in tables.items()}
    days = _cutoff_days(t, cutoff)

    def cut(df):
        return np.array([days[(m, p)] for m, p in zip(df["code_module"], df["code_presentation"])])

    # 1. Clicks after the cut-off: multiplied, plus new future activity for everyone,
    #    including students who never logged in before the cut-off.
    sv = t["studentVle"]
    future = sv["date"] >= cut(sv)
    sv.loc[future, "sum_click"] *= 10
    extra = t["studentInfo"][KEYS].copy()
    extra["id_site"] = t["vle"]["id_site"].iloc[0]
    extra["date"] = cut(extra) + 3
    extra["sum_click"] = 99
    t["studentVle"] = pd.concat([sv, extra], ignore_index=True)

    # 2. Submissions made after the cut-off: new scores. Also add after-cut-off
    #    submissions for every missed assessment that was due before the cut-off.
    a = t["assessments"]
    a_cut = dict(zip(a["id_assessment"], cut(a)))
    sa = t["studentAssessment"]
    sub_cut = sa["id_assessment"].map(a_cut)
    late = sa["date_submitted"] >= sub_cut
    sa.loc[late, "score"] = rng.uniform(0, 100, late.sum())
    have = set(zip(sa["id_assessment"], sa["id_student"]))
    info = t["studentInfo"]
    add = []
    for _, r in a[(a["assessment_type"] != "Exam") & (a["date"] < cut(a))].iterrows():
        for sid in info.loc[(info["code_module"] == r["code_module"]) &
                            (info["code_presentation"] == r["code_presentation"]), "id_student"]:
            if (r["id_assessment"], sid) not in have:
                add.append({"id_assessment": r["id_assessment"], "id_student": sid,
                            "date_submitted": a_cut[r["id_assessment"]] + 1, "is_banked": 0,
                            "score": 100.0})
    t["studentAssessment"] = pd.concat([sa, pd.DataFrame(add)], ignore_index=True)

    # 3. Assessments due after the cut-off: different weights, plus one extra
    #    assessment per presentation, due 10 days after the cut-off.
    a.loc[a["date"] >= cut(a), "weight"] = 77
    new = t["courses"][["code_module", "code_presentation"]].copy()
    new["id_assessment"] = range(90_000, 90_000 + len(new))
    new["assessment_type"] = "TMA"
    new["date"] = cut(new) + 10
    new["weight"] = 25
    t["assessments"] = pd.concat([a, new], ignore_index=True)

    # 4. Withdrawal dates after the cut-off: moved, but still after it.
    reg = t["studentRegistration"]
    later = reg["date_unregistration"] >= cut(reg)
    reg.loc[later, "date_unregistration"] += 5
    return t


@pytest.mark.parametrize("cutoff", [0.25, 0.5])
def test_no_feature_uses_data_from_after_the_cutoff(oulad, tables, cutoff):
    """The leakage test: scrambling every record dated on or after the cut-off
    must leave every feature of every student unchanged."""
    before = oulad(tables, cutoff=cutoff)
    after = oulad(_scramble_future(tables, cutoff), cutoff=cutoff)
    pdt.assert_frame_equal(_feats(before), _feats(after), check_dtype=False)


def test_leakage_check_is_not_vacuous(oulad, tables):
    """Control for the test above: changing data from *before* the cut-off must
    change the features, or the leakage test would prove nothing."""
    t = {k: v.copy() for k, v in tables.items()}
    sv = t["studentVle"]
    sv.loc[sv["date"] < 50, "sum_click"] += 5
    a, b = _feats(oulad(tables)), _feats(oulad(t))
    assert (a["total_clicks"] != b["total_clicks"]).any()


# --- feature semantics ----------------------------------------------------------

def test_assessment_features_for_a_hand_built_student(oulad, tables):
    """One student in AAA (length 200, cut-off day 100), coursework due on days
    30 (TMA, weight 20), 60 (CMA, weight 0) and 90 (TMA, weight 20):
      day 30: submitted day 25, score 80 (on time)
      day 60: submitted day 65, score 50 (late)
      day 90: submitted day 150, after the cut-off -> counts as missing."""
    sid = 10_001
    a = tables["assessments"]
    aaa = a[(a["code_module"] == "AAA") & (a["assessment_type"] != "Exam")]
    ids = dict(zip(aaa["date"], aaa["id_assessment"]))
    assert {30, 60, 90} <= set(ids)
    sa = tables["studentAssessment"]
    sa = sa[~((sa["id_student"] == sid) & sa["id_assessment"].isin(aaa["id_assessment"]))]
    mine = pd.DataFrame([
        {"id_assessment": ids[30], "id_student": sid, "date_submitted": 25, "is_banked": 0, "score": 80.0},
        {"id_assessment": ids[60], "id_student": sid, "date_submitted": 65, "is_banked": 0, "score": 50.0},
        {"id_assessment": ids[90], "id_student": sid, "date_submitted": 150, "is_banked": 0, "score": 90.0},
    ])
    tables["studentAssessment"] = pd.concat([sa, mine], ignore_index=True)

    df = oulad(tables, cutoff=0.5)
    row = df[(df["code_module"] == "AAA") & (df["id_student"] == sid)].iloc[0]
    assert row["cutoff_day"] == 100
    expected = {"n_assess_due": 3, "n_submitted": 2, "n_missing": 1, "missing_rate": 1 / 3,
                "n_late": 1, "mean_score": 65.0, "weighted_score": 80.0, "min_score": 50.0,
                "n_failed": 0, "first_score": 80.0, "first_missed": 0, "has_score": 1,
                "mean_submission_delay": (-5 + 5) / 2}
    for k, v in expected.items():
        assert row[k] == pytest.approx(v), k


def test_student_who_never_logged_in(oulad):
    df = oulad(cutoff=0.5)
    never = df[(df["id_student"] - 10_000) % 25 == 0]
    assert len(never) > 0
    assert (never["total_clicks"] == 0).all()
    assert (never["active_days"] == 0).all()
    assert (never["days_since_last_active"] == never["cutoff_day"] + 30).all()
    assert (never["first_active_day"] == never["cutoff_day"]).all()


def test_later_cutoff_never_sees_less(oulad, tables):
    """Moving the cut-off later can only add records, so cumulative counts can't fall."""
    early = _feats(oulad(tables, cutoff=0.25))
    late = _feats(oulad(tables, cutoff=0.5)).loc[early.index.intersection(
        _feats(oulad(tables, cutoff=0.5)).index)]
    early = early.loc[late.index]
    for c in ["total_clicks", "active_days", "n_assess_due", "n_submitted", "forum_clicks"]:
        assert (late[c] >= early[c]).all(), c


def test_engagement_signal_survives_in_synthetic_data(oulad):
    """Sanity check on the fixture itself: at-risk students click less."""
    df = oulad()
    means = df.groupby(LABEL)["total_clicks"].mean()
    assert means[1] < means[0]
