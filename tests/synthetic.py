"""A tiny synthetic dataset with the same tables, columns and "?" missing-value
coding as the real OULAD files.

The real data can't be committed, so the tests run on this instead. It is
deliberately small (a few hundred enrolments) and it builds in a signal: at-risk
students click less and miss more coursework, so a model trained on it should
beat chance. That makes it possible to test the whole pipeline end to end on any
machine, including CI.

    python -m tests.synthetic data/synthetic   # write the CSVs to a folder
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRESENTATIONS = [("AAA", "2013J", 200), ("BBB", "2014B", 240)]
RESULTS = ["Pass", "Distinction", "Fail", "Withdrawn"]
ACTIVITIES = ["forumng", "oucontent", "resource", "subpage", "homepage", "quiz", "url",
              "dataplus"]  # dataplus is not in ACTIVITY_GROUPS -> "other"


def make_tables(n_per=120, seed=0):
    """Return a dict of table name -> DataFrame, using NaN for missing values."""
    rng = np.random.default_rng(seed)
    courses, info, reg, assess, sa, vle, svle = [], [], [], [], [], [], []
    next_assessment, next_site = 1000, 50000

    for module, pres, length in PRESENTATIONS:
        courses.append({"code_module": module, "code_presentation": pres,
                        "module_presentation_length": length})

        # Coursework spread over the course, plus an exam with no due date ("?").
        tasks = []
        for frac, kind, weight in [(0.15, "TMA", 20), (0.3, "CMA", 0), (0.45, "TMA", 20),
                                   (0.7, "TMA", 30), (0.9, "TMA", 30)]:
            tasks.append({"code_module": module, "code_presentation": pres,
                          "id_assessment": next_assessment, "assessment_type": kind,
                          "date": int(frac * length), "weight": weight})
            next_assessment += 1
        tasks.append({"code_module": module, "code_presentation": pres,
                      "id_assessment": next_assessment, "assessment_type": "Exam",
                      "date": np.nan, "weight": 100})
        next_assessment += 1
        assess += tasks

        sites = []
        for act in ACTIVITIES:
            vle.append({"id_site": next_site, "code_module": module, "code_presentation": pres,
                        "activity_type": act, "week_from": np.nan, "week_to": np.nan})
            sites.append(next_site)
            next_site += 1

        for i in range(n_per):
            sid = 10_000 + i  # the same ids recur in both presentations (repeat students)
            result = RESULTS[i % 4]
            at_risk = result in ("Fail", "Withdrawn")
            info.append({
                "code_module": module, "code_presentation": pres, "id_student": sid,
                "gender": "M" if rng.random() < 0.5 else "F",
                "region": "Somewhere",
                "highest_education": rng.choice(["Lower Than A Level", "A Level or Equivalent",
                                                 "HE Qualification"]),
                "imd_band": np.nan if rng.random() < 0.05 else rng.choice(
                    ["0-10%", "10-20", "20-30%", "50-60%", "90-100%"]),
                "age_band": rng.choice(["0-35", "35-55", "55<="]),
                "num_of_prev_attempts": int(rng.random() < 0.1),
                "studied_credits": int(rng.choice([30, 60, 120])),
                "disability": "Y" if rng.random() < 0.1 else "N",
                "final_result": result,
            })
            # Half the withdrawals leave in the first quarter (before any cut-off >= 0.25).
            unreg = np.nan
            if result == "Withdrawn":
                unreg = int(length * (0.1 if i % 8 == 3 else 0.8))
            reg.append({"code_module": module, "code_presentation": pres, "id_student": sid,
                        "date_registration": int(-rng.integers(5, 60)),
                        "date_unregistration": unreg})

            for t in tasks:
                if t["assessment_type"] == "Exam":
                    continue
                if rng.random() < (0.45 if at_risk else 0.05):
                    continue  # never submitted
                delay = int(rng.integers(-5, 3)) if not at_risk else int(rng.integers(-2, 10))
                sa.append({"id_assessment": t["id_assessment"], "id_student": sid,
                           "date_submitted": t["date"] + delay, "is_banked": 0,
                           "score": np.nan if rng.random() < 0.02 else float(
                               np.clip(rng.normal(45 if at_risk else 72, 12), 0, 100))})

            # Daily clicks from 10 days before the start to the end of the course.
            # Every 25th student never logs in.
            if i % 25 == 0:
                continue
            rate = 0.15 if at_risk else 0.45
            for day in range(-10, length):
                if rng.random() < rate:
                    svle.append({"code_module": module, "code_presentation": pres,
                                 "id_student": sid, "id_site": int(rng.choice(sites)),
                                 "date": day, "sum_click": int(rng.integers(1, 8))})

    return {
        "courses": pd.DataFrame(courses),
        "studentInfo": pd.DataFrame(info),
        "studentRegistration": pd.DataFrame(reg),
        "assessments": pd.DataFrame(assess),
        "studentAssessment": pd.DataFrame(sa),
        "vle": pd.DataFrame(vle),
        "studentVle": pd.DataFrame(svle),
    }


def write_tables(tables, folder):
    """Write tables as CSVs with "?" for missing values, like the UCI files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False, na_rep="?")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"
    write_tables(make_tables(), out)
    print(f"wrote synthetic OULAD tables to {out}/")
