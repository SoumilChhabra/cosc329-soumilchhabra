"""Lead-time analysis and data export for the MIDAS advisor page.

For every cut-off in the sweep, XGBoost scores every student out-of-fold
(5-fold CV, grouped by student), so no student is scored by a model that saw
them. From those scores:

* **Lead time.** For each student who withdrew, the first cut-off at which MIDAS
  flagged them, and how many days that was before they left.
* **Advisor page data.** For a sample of students: their risk at each cut-off, the
  top SHAP reasons, and "what if" scores (the same student re-scored by the same
  model with missed coursework submitted, or with recent activity). What-ifs are
  model sensitivity, not causal effects.

    python -m src.export_advisor            # writes results/lead_time*.{csv,json}
                                            # and advisor/advisor.json (the page's data)
"""
import json
import time

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedGroupKFold

from . import data
from .config import BASE_SEED, KEYS, LABEL, RESULTS_DIR, ROOT
from .demo import PLAIN
from .features import ALL_FEATURES, FEATURE_GROUPS, build_features
from .models import make_pipeline

CUTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]
THRESHOLD = 0.5
N_SPLITS = 5
PER_OUTCOME = 50          # sample size per final result for the page
TOP_REASONS = 5
SHOWN = list(PLAIN) + ["forum_clicks", "first_missed", "n_failed"]
GROUP_OF = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}


def _what_ifs(row, med_last14):
    """Actionable changes to one student's feature row. None = no change possible."""
    out = {}
    if row["n_missing"] > 0:
        r = row.copy()
        r["n_missing"], r["missing_rate"], r["first_missed"] = 0, 0.0, 0
        r["n_submitted"] = r["n_assess_due"]
        out["submit"] = r
    if row["days_since_last_active"] > 7 or row["last14_clicks"] < med_last14:
        r = row.copy()
        r["days_since_last_active"] = min(row["days_since_last_active"], 2)
        r["last14_clicks"] = max(row["last14_clicks"], med_last14)
        out["active"] = r
    if "submit" in out and "active" in out:
        r = out["submit"].copy()
        r["days_since_last_active"] = out["active"]["days_since_last_active"]
        r["last14_clicks"] = out["active"]["last14_clicks"]
        out["both"] = r
    return out


def _num(v, nd=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def _sample():
    base = build_features(CUTS[0])
    rng = np.random.default_rng(BASE_SEED)
    picks = []
    for res, g in base.groupby("final_result"):
        picks.append(g.iloc[rng.choice(len(g), min(PER_OUTCOME, len(g)), replace=False)])
    return set(map(tuple, pd.concat(picks)[KEYS].to_numpy()))


def run():
    sample = _sample()
    snaps = {k: [] for k in sample}
    oof_all = []
    for c in CUTS:
        t0 = time.time()
        df = build_features(c).reset_index(drop=True)
        X, y = df[ALL_FEATURES], df[LABEL].to_numpy()
        keys = list(map(tuple, df[KEYS].to_numpy()))
        in_sample = np.array([k in sample for k in keys])
        oof = np.full(len(df), np.nan)
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=BASE_SEED)
        for fold, (tr, te) in enumerate(cv.split(df, y, groups=df["id_student"])):
            pipe = make_pipeline("XGBoost", seed=BASE_SEED + fold).set_params(clf__n_jobs=-1)
            pipe.fit(X.iloc[tr], y[tr])
            oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]

            rows = te[in_sample[te]]
            if not len(rows):
                continue
            med14 = float(X.iloc[tr]["last14_clicks"].median())
            imp = pipe.named_steps["impute"]
            sv = shap.TreeExplainer(pipe.named_steps["clf"])(
                pd.DataFrame(imp.transform(X.iloc[rows]), columns=ALL_FEATURES)).values
            for i, r in enumerate(rows):
                raw = X.iloc[r]
                wi = {name: _num(pipe.predict_proba(pd.DataFrame([alt]))[0, 1])
                      for name, alt in _what_ifs(raw, med14).items()}
                order = np.argsort(-np.abs(sv[i]))[:TOP_REASONS]
                snaps[keys[r]].append({
                    "c": c, "day": int(df.at[r, "cutoff_day"]), "score": _num(oof[r]),
                    "reasons": [[ALL_FEATURES[j], _num(sv[i][j]), _num(raw.iloc[j])] for j in order],
                    "wi": wi, "v": {f: _num(raw[f]) for f in SHOWN},
                })
        part = df[KEYS + [LABEL, "final_result", "cutoff_day"]].copy()
        part["cutoff"], part["score"] = c, oof
        oof_all.append(part)
        print(f"  cut-off {c:.0%}: {len(df):,} students scored in {time.time() - t0:.0f}s")

    oof_all = pd.concat(oof_all, ignore_index=True)
    oof_all.to_csv(RESULTS_DIR / "sweep_oof_xgboost.csv.gz", index=False)
    summary = lead_time(oof_all)
    export_page(oof_all, snaps, summary)


def lead_time(oof):
    reg = data.load_registration()
    courses = data.load_courses()
    flagged = oof[oof["score"] >= THRESHOLD]
    first = flagged.groupby(KEYS)["cutoff_day"].min().rename("first_flag_day")
    seen = oof.groupby(KEYS).agg(final_result=("final_result", "first"),
                                 first_seen_day=("cutoff_day", "min"),
                                 n_cutoffs_seen=("cutoff", "size"))
    per = seen.join(first).reset_index().merge(reg, on=KEYS, how="left").merge(
        courses, on=["code_module", "code_presentation"])
    per["lead_days"] = per["date_unregistration"] - per["first_flag_day"]
    per.to_csv(RESULTS_DIR / "lead_time.csv", index=False)

    w = per[(per["final_result"] == "Withdrawn") & per["date_unregistration"].notna()]
    wf = w[w["first_flag_day"].notna()]
    fail = per[per["final_result"] == "Fail"]
    ok = per[per["final_result"].isin(["Pass", "Distinction"])]
    all_info = data.load_student_info()
    summary = {
        "threshold": THRESHOLD,
        "cutoffs": CUTS,
        "withdrawn_total": int((all_info["final_result"] == "Withdrawn").sum()),
        "withdrawn_before_first_cutoff": int(
            (all_info["final_result"] == "Withdrawn").sum() - len(w)),
        "withdrawn_seen": int(len(w)),
        "withdrawn_flagged_before_leaving": int(len(wf)),
        "withdrawn_flagged_share": float(len(wf) / len(w)),
        "lead_days_median": float(wf["lead_days"].median()),
        "lead_days_q1": float(wf["lead_days"].quantile(0.25)),
        "lead_days_q3": float(wf["lead_days"].quantile(0.75)),
        "lead_share_of_course_median": float((wf["lead_days"] / wf["module_presentation_length"]).median()),
        "fail_flagged_share": float(fail["first_flag_day"].notna().mean()),
        "fail_first_flag_share_of_course_median": float(
            (fail["first_flag_day"] / fail["module_presentation_length"]).median()),
        "pass_ever_flagged_share": float(ok["first_flag_day"].notna().mean()),
    }
    (RESULTS_DIR / "lead_time_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def export_page(oof, snaps, summary):
    reg = data.load_registration().set_index(KEYS)
    courses = data.load_courses().set_index(["code_module", "code_presentation"])
    info = data.load_student_info().set_index(KEYS)
    students = []
    for k, s in snaps.items():
        if not s:
            continue
        students.append({
            "id": int(k[2]), "module": k[0], "pres": k[1],
            "length": int(courses.loc[(k[0], k[1]), "module_presentation_length"]),
            "outcome": info.loc[k, "final_result"],
            "unreg": _num(reg.loc[k, "date_unregistration"], 0),
            "snaps": sorted(s, key=lambda d: d["c"]),
        })
    students.sort(key=lambda d: (d["module"], d["pres"], d["id"]))
    page = {
        "summary": summary,
        "features": {f: {"label": PLAIN.get(f, (f.replace("_", " "),))[0], "group": GROUP_OF[f]}
                     for f in ALL_FEATURES},
        "students": students,
    }
    out = ROOT / "advisor"
    out.mkdir(exist_ok=True)
    (out / "advisor.json").write_text(json.dumps(page, separators=(",", ":"), allow_nan=False))
    print(f"  wrote advisor/advisor.json ({len(students)} students)")


if __name__ == "__main__":
    run()
