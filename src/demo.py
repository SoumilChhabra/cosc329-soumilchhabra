"""MIDAS demo: a risk report for one student at one or more cut-offs.

The model is trained on every *other* student (the demo student is held out), then
asked to score the demo student using only data from before the cut-off. SHAP gives
the top reasons. The real outcome is revealed last.

    python -m src.demo                                  # default example student
    python -m src.demo --student 123456 --module BBB --presentation 2014J --cutoff 0.25 0.5
"""
import argparse
import time

import numpy as np
import pandas as pd
import shap

from .config import BASE_SEED, LABEL
from .features import ALL_FEATURES, FEATURE_GROUPS, build_features
from .models import make_pipeline

DEFAULT = dict(student=537700, module="FFF", presentation="2013B")  # an at-risk student who looked fine early on

PLAIN = {
    "missing_rate": ("share of coursework missed", lambda v: f"{v:.0%}"),
    "n_missing": ("assignments missed", lambda v: f"{v:.0f}"),
    "n_submitted": ("assignments submitted", lambda v: f"{v:.0f}"),
    "n_assess_due": ("assignments due so far", lambda v: f"{v:.0f}"),
    "weighted_score": ("weighted coursework score", lambda v: "none yet" if np.isnan(v) else f"{v:.0f}"),
    "mean_score": ("average score", lambda v: "none yet" if np.isnan(v) else f"{v:.0f}"),
    "min_score": ("lowest score", lambda v: "none yet" if np.isnan(v) else f"{v:.0f}"),
    "first_score": ("first assignment score", lambda v: "none yet" if np.isnan(v) else f"{v:.0f}"),
    "days_since_last_active": ("days since last login", lambda v: f"{v:.0f}"),
    "last14_clicks": ("clicks in the last 2 weeks", lambda v: f"{v:.0f}"),
    "engagement_trend": ("share of clicks in the recent half", lambda v: f"{v:.0%}"),
    "active_weeks": ("weeks active", lambda v: f"{v:.0f}"),
    "active_days": ("days active", lambda v: f"{v:.0f}"),
    "relative_clicks": ("clicks vs course median", lambda v: f"{v:.2f}x"),
    "total_clicks": ("total clicks", lambda v: f"{v:.0f}"),
    "education_ord": ("prior education level (0-4)", lambda v: f"{v:.0f}"),
    "imd_band_ord": ("area deprivation (0 most - 9 least)", lambda v: f"{v:.0f}"),
    "studied_credits": ("credits taken this term", lambda v: f"{v:.0f}"),
    "n_late": ("late submissions", lambda v: f"{v:.0f}"),
}
OUTCOME = {1: "AT RISK", 0: "NOT AT RISK"}


def bar(p, width=30):
    n = int(round(p * width))
    return "#" * n + "." * (width - n)


def report(row_key, cutoff, top=4):
    df = build_features(cutoff)
    k = ["code_module", "code_presentation", "id_student"]
    me = df[(df.id_student == row_key[2]) & (df.code_module == row_key[0]) & (df.code_presentation == row_key[1])]
    if me.empty:
        print(f"\n  Cut-off {cutoff:.0%}: student had already left the course, so there is nobody to flag.")
        return
    train = df[df.id_student != row_key[2]]
    t0 = time.time()
    pipe = make_pipeline("XGBoost", seed=BASE_SEED).fit(train[ALL_FEATURES], train[LABEL])
    p = pipe.predict_proba(me[ALL_FEATURES])[0, 1]
    X = pd.DataFrame(pipe.named_steps["impute"].transform(me[ALL_FEATURES]), columns=ALL_FEATURES)
    sv = shap.TreeExplainer(pipe.named_steps["clf"])(X).values[0]

    day = int(me.cutoff_day.iloc[0]) if "cutoff_day" in me else None
    print(f"\n  CUT-OFF {cutoff:.0%} OF COURSE" + (f"  (day {day})" if day else "")
          + f"   trained on {len(train):,} other students in {time.time() - t0:.0f}s")
    print(f"  Risk score  [{bar(p)}]  {p:.0%}   ->  {'FLAG for follow-up' if p >= 0.5 else 'no flag'}")
    print("  Top reasons:")
    order = np.argsort(-np.abs(sv))[:top]
    for j in order:
        f = ALL_FEATURES[j]
        name, show = PLAIN.get(f, (f, lambda v: f"{v:.2f}"))
        v = me[f].iloc[0]
        arrow = "raises risk" if sv[j] > 0 else "lowers risk"
        print(f"    - {name:<36} {show(v):>9}   {arrow}")
    return str(me["final_result"].iloc[0]) if "final_result" in me else OUTCOME[int(me[LABEL].iloc[0])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", type=int)
    ap.add_argument("--module")
    ap.add_argument("--presentation")
    ap.add_argument("--cutoff", type=float, nargs="+", default=[0.25, 0.5])
    a = ap.parse_args()
    key = (a.module or DEFAULT["module"], a.presentation or DEFAULT["presentation"], a.student or DEFAULT["student"])
    print("=" * 66)
    print(f"  MIDAS risk report   student {key[2]}   module {key[0]} {key[1]}")
    print("=" * 66)
    truth = None
    for c in a.cutoff:
        truth = report(key, c) if truth is None else (report(key, c) or truth)
    if truth is not None:
        print(f"\n  Actual result at the end of the course: {truth.upper()}")
    print("=" * 66)


if __name__ == "__main__":
    main()
