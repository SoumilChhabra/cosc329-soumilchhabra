# Feature engineering and design decisions

This document records every non-obvious choice made when turning the raw OULAD
tables into one feature row per student × module presentation, with the
alternatives that were considered and why they were rejected. The code is in
[`src/features.py`](../src/features.py) and [`src/data.py`](../src/data.py).

## 1. Data source and loading

- **Source:** the UCI Machine Learning Repository copy of OULAD (dataset 349), identical
  to the Kaggle and Open University copies. 7 tables, 32,593 enrolments, 10.6M VLE rows.
- **Missing values** are coded as `"?"` in this distribution and are read as `NaN`.
- `studentVle.csv` is aggregated once to *student × day × activity group* clicks and cached
  in `data/processed/`. This shrinks it ~4× and makes rebuilding features at any cut-off take
  seconds.

## 2. Label

| `final_result` | Label |
|---|---|
| Fail, Withdrawn | **1 — at risk** |
| Pass, Distinction | 0 — not at risk |

Overall 52.8% of enrolments are at risk. Fail and Withdrawn are merged because both are
outcomes an early intervention aims to prevent; a three-class or withdrawal-only model is
noted as future work.

## 3. The cut-off

**Decision:** cut-off day = `round(fraction × module_presentation_length)`; the main
analysis uses fraction = 0.5 (day 117–135 depending on the presentation). Every feature
uses only records with `date < cutoff_day`.

- *Alternative:* a fixed calendar day (e.g. day 120) for every module. Rejected because
  presentations run 234–269 days, so a fixed day is a different point in each course.
- *Alternative:* cut-off at the *n*-th assessment. Attractive pedagogically, but the number
  and spacing of assessments differ between modules, which would make the cut-off sweep
  hard to interpret.
- The sweep stage repeats everything at 10%, 20%, 30%, 40%, 50%, 60% and 75%.

## 4. Who is in the population? (the most important decision)

**Decision:** students whose `date_unregistration` is *before* the cut-off are **excluded**.

79% of all withdrawals (7,986 of 10,156) happen before the midpoint
([figure](../results/figures/eda_withdrawal_timing.png)). At the cut-off those students
have *already left*: there is nothing left to predict and nobody left to help, but they are
trivially easy to "predict" (near-zero recent activity). Keeping them would inflate every
metric while describing a useless task. The `sweep` stage reports the inflated numbers
for comparison (`results/sweep_inclusion_check.csv`).

After exclusion at the midpoint: **24,612 enrolments, 37.5% at risk.** Students who
withdraw *after* the cut-off stay in the data as positives, as do students who never
formally unregistered (93 "Withdrawn" students have no date).

## 5. Features (43, in 4 groups)

### Demographics & enrolment (9)
| Feature | Encoding |
|---|---|
| `gender_male` | binary |
| `age_band_ord` | 0-35 → 0, 35-55 → 1, 55+ → 2 (ordinal) |
| `education_ord` | No formal quals → 0 … Post-graduate → 4 (ordinal) |
| `imd_band_ord` | deprivation band 0–10% → 0 … 90–100% → 9; the raw data writes "10-20" without "%", handled by parsing the leading number |
| `imd_missing` | 1 if IMD band unknown (3.8% of rows) |
| `disability` | binary |
| `num_of_prev_attempts`, `studied_credits` | numeric |
| `date_registration` | days before course start (late registration is a known risk signal) |

Ordinal encodings were preferred over one-hot because the categories are ordered and the
linear models then need one coefficient rather than four. `region` was dropped: 13 levels,
weak signal, and a fairness concern with no pedagogical justification.

### Engagement (17)
All counts are over days before the cut-off; pre-course days (negative dates) are included.

| Feature | Meaning |
|---|---|
| `total_clicks` | all VLE clicks |
| `relative_clicks` | `total_clicks` ÷ median of the same presentation (comparable across modules whose VLE designs differ) |
| `active_days`, `active_weeks` | distinct days / weeks with any click |
| `clicks_per_week` | in-course clicks ÷ weeks elapsed |
| `precourse_clicks` | clicks before day 0 |
| `last14_clicks` | clicks in the 14 days before the cut-off (recency) |
| `days_since_last_active` | cut-off − last active day (never active → cut-off + 30) |
| `first_active_day` | first day with a click (never active → cut-off) |
| `engagement_trend` | share of in-course clicks in the second half of the window (falling off?) |
| `clicks_<type>` × 7 | clicks on content, resource, subpage, homepage, quiz, url, other |

The 20 VLE activity types were grouped into 8 (forum kept separate) because many types are
rare or module-specific (e.g. `dualpane` exists in 20 sites).

### Forum interaction (4)
| Feature | Meaning |
|---|---|
| `forum_clicks` | clicks on `forumng` resources |
| `forum_active_days` | distinct days with forum activity |
| `forum_share` | forum clicks ÷ total clicks |
| `forum_relative` | forum clicks ÷ presentation median |

OULAD records clicks only, not posts vs. reads, so "forum interaction" here means
forum *engagement*; social-network features were not possible.

### Assessment (13)
Only coursework (TMA and CMA) **due before the cut-off** is considered. Exams are always at
the end of the course; 11 assessments with no due date are dropped because they cannot be
placed in time.

| Feature | Meaning |
|---|---|
| `n_assess_due` | coursework items due before the cut-off |
| `n_submitted`, `n_missing`, `missing_rate` | submitted *before the cut-off* / not |
| `n_late` | submitted after the due date (but before the cut-off) |
| `mean_submission_delay` | mean days submitted relative to due date (negative = early) |
| `mean_score`, `weighted_score`, `min_score` | of known scores; weighted uses the assessment weight, falling back to the mean when all weights are 0 |
| `n_failed` | scores below 40 (the OU pass mark) |
| `first_score`, `first_missed` | the earliest-due assessment |
| `has_score` | 1 if any score is known |

**Possible leakage, accepted and noted:** OULAD gives the submission date but not the date
a mark was released, so a score is treated as known as soon as the work is submitted.
In practice marking takes ~2 weeks; this slightly favours the model at the cut-off.

## 6. Missing values

| Situation | Handling | Why |
|---|---|---|
| No VLE activity before cut-off | counts → 0; recency features get an "inactive" value | Absence of clicks *is* the information |
| No submissions → no score | `NaN`, then **median imputation inside each CV training fold**, plus `has_score` flag | Imputing 0 would claim a score of 0; the flag lets the model learn "no score yet" separately |
| `imd_band` unknown | `NaN` → median imputation in-fold, plus `imd_missing` flag | Missingness may itself be informative |
| `date_registration` unknown (7 rows) | median imputation in-fold | Negligible |

Imputation lives in the model pipeline, so test folds never influence the fill value.

## 7. Scaling and class imbalance

- Tree models (Random Forest, XGBoost) get raw features.
- Logistic Regression, SVM and Naive Bayes get a **Yeo-Johnson power transform**
  (with standardisation) fitted in-fold: click counts are extremely right-skewed
  (median 567, max 14,572 at the midpoint), which hurts distance- and Gaussian-based models.
- **SMOTE** is applied after scaling and **only to the training folds** via an `imblearn`
  `Pipeline`. Test folds keep the real 37.5% / 62.5% balance. The `imbalance` stage
  compares this with no resampling and with class weights.

## 8. Cross-validation design

- **Stratified 10-fold, grouped by student** (`StratifiedGroupKFold`): 1,271 students
  appear in more than one presentation of the same module, and a plain split could put
  the same person in train and test.
- **25 trials**, each with a different shuffle; all five models see identical folds in a
  trial, so comparisons are paired, which the Friedman/Nemenyi and Wilcoxon tests need.
- Statistical tests use the 25 per-trial means. Trials share data, so the p-values are
  somewhat optimistic; the differences that matter are judged by effect size too.

## 9. Model settings

Settings were fixed in advance rather than tuned, to keep the comparison fair and avoid
tuning on the test folds:

| Model | Settings |
|---|---|
| Random Forest | 200 trees, `min_samples_leaf=2` |
| XGBoost | 300 trees, depth 5, learning rate 0.05, 80% row/column subsampling |
| Logistic Regression | L2, C = 1 |
| SVM | RBF kernel, C = 1, `gamma="scale"`; ROC-AUC from the decision function |
| Naive Bayes | Gaussian |

Nested hyperparameter tuning is listed as future work.
