# MIDAS: Midpoint Identification of Disengaged At-risk Students

COSC 329: Learning Analytics, Course Project (Option 2: At-Risk Prediction, 1-person)
**Author:** Soumil Chhabra (Student No. 66464330) · [About me](#10-about-the-author)

> **Halfway through an online course, can we tell which students are going to fail or drop out, early enough for someone to help them?**
>
> MIDAS answers this with the Open University's public data on 32,593 students. At the midpoint it
> identifies at-risk students with ROC-AUC **0.905**. It flags 80% of students who later withdraw,
> a median of **64 days** before they leave.

**Try the advisor page:** **[soumilchhabra.github.io/cosc329-soumilchhabra/advisor](https://soumilchhabra.github.io/cosc329-soumilchhabra/advisor/)**. No install needed.

---

**How to read this README.** It goes in order: the problem → how MIDAS works → what it found → how to run it.
Some work goes beyond the original project plan. Each such item is tagged **`EXTENSION`**, and all of
them are collected in [Beyond the plan](#4-beyond-the-plan-extensions).

1. [The problem](#1-the-problem)
2. [How MIDAS works](#2-how-midas-works)
3. [What it found](#3-what-it-found)
4. [Beyond the plan (extensions)](#4-beyond-the-plan-extensions)
5. [Run it yourself](#5-run-it-yourself)
6. [How it is tested](#6-how-it-is-tested)
7. [Limitations](#7-limitations)
8. [Plan vs delivery checklist](#8-plan-vs-delivery-checklist)
9. [Repository map](#9-repository-map)
10. [About the author](#10-about-the-author)

---

## 1. The problem

In online courses many students quietly disengage, and by the time they fail or withdraw it is too
late to help. An instructor or advisor needs a short list, **during** the course, of students who are
likely to struggle.

**Research question:** How accurately can standard classifiers identify at-risk students early in a
course, and which kinds of features (engagement, forum interaction, assessment, demographics) matter most?

**Data:** the [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset).
It covers 32,593 enrolments across 7 modules and 22 course presentations (2013–2014), with:
- student demographics,
- 10.6 million rows of daily clicks in the online learning environment (the VLE),
- assessment submissions and scores.

**What "at risk" means here:** a student whose final result is **Fail or Withdrawn** (label `1`).
**Pass or Distinction** is label `0`.

## 2. How MIDAS works

```mermaid
flowchart LR
  A["OULAD<br/>7 tables"] --> B["Cut-off<br/>(course midpoint)"]
  B --> C["43 features<br/>per student"]
  C --> D["5 classifiers<br/>+ SMOTE"]
  D --> E["25 × 10-fold<br/>cross-validation"]
  E --> F["Scores, reasons,<br/>advisor page"]
```

1. **Pretend we are at the midpoint.** For each course presentation, MIDAS picks a cut-off day:
   50% of the course length. It uses **only data from before that day**. Students who already
   withdrew before the cut-off are left out, because there is nobody left to help. That leaves
   24,612 students, 37.5% of them at risk.
   ![Cut-off timeline](results/figures/method_cutoff_timeline.png)
2. **Describe each student with 43 features** in four groups:
   - Engagement (17): clicks, active days, recent activity, trend.
   - Forum (4).
   - Assessment (13): submitted, missed, late, scores.
   - Demographics (9).

   Every choice is explained in [`docs/feature_engineering.md`](docs/feature_engineering.md).
3. **Train five classifiers:** Random Forest, XGBoost, Logistic Regression, SVM and Naive Bayes.
   The classes are unbalanced, so **SMOTE** creates synthetic at-risk examples. It runs inside the
   training folds only, so the test data stays untouched.
4. **Evaluate fairly:** 10-fold stratified cross-validation, repeated 25 times. The same student never
   appears in both train and test. Precision, recall, F1 and ROC-AUC are reported as mean ± SD.

## 3. What it found

Every number below comes from the files in [`results/`](results/).

| | Value |
|---|---|
| Best model, ROC-AUC (XGBoost, 25 trials × 10-fold CV) | **0.905 ± 0.006** |
| F1 / precision / recall (XGBoost, threshold 0.5) | 0.771 / 0.837 / 0.716 |

![Model comparison](results/figures/results_model_comparison.png)

- **All four strong models perform almost the same.** XGBoost, Random Forest, Logistic Regression and
  SVM are within 0.012 AUC of each other; Naive Bayes trails at 0.845. XGBoost ranks first on AUC in
  all 25 trials. Logistic Regression has the best recall (0.777).
- **Assessment behaviour carries most of the signal.** The top features are:
  - the share of coursework missed,
  - days since the student last logged in,
  - the weighted coursework score.
- **Rebalancing barely matters.** SMOTE, class weights and no rebalancing give the same AUC (0.904–0.905).
- **Excluding students who already left matters a lot.** Keeping them in raises AUC to 0.948, because
  they are trivially easy to "predict". This would overstate how well the model works, so all reported
  results exclude them.

The extensions below explain *why* the model works, *how early* it works, and *for whom* it works less well.

---

## 4. Beyond the plan (extensions)

These were not in the original project plan. Each one is tagged **`EXTENSION`**.

### `EXTENSION` Interactive advisor page

**[Open it live](https://soumilchhabra.github.io/cosc329-soumilchhabra/advisor/)**, or see
[run locally](#advisor-page-locally).

![Advisor page](docs/advisor_screenshot.png)

The page shows the system the way an advisor would use it. Pick one of 200 sample students and drag
the slider through the course. At each point MIDAS sees only the data up to that day and scores the
student with a model that never trained on them. The page shows:
- the risk score over time,
- the top reasons for it,
- **what-if** changes, such as "if they had submitted everything" or "if they logged in this week",
- a **Reveal** button for the student's real outcome.

### `EXTENSION` Lead time: how early is the warning?

Of the students who withdrew while still enrolled at 10% of the course, **80% were flagged before
they left**, a median of **64 days** earlier (middle half: 23–119 days). 91% of students who failed
were flagged, usually by 10% of the course. Source:
[`results/lead_time_summary.json`](results/lead_time_summary.json).

### `EXTENSION` Cut-off sweep: how early can we predict?

ROC-AUC rises from **0.78 at 10%** of the course to **0.83 at 20%** and **0.94 at 75%**. Useful
predictions come long before the midpoint.
![Cut-off sweep](results/figures/results_cutoff_sweep.png)

### `EXTENSION` Feature-group ablation and SHAP explanations

Removing the assessment features costs 0.05 AUC. Removing the forum or demographic features costs
≤ 0.002. SHAP gives the same answer, and also explains individual students.
![Ablation](results/figures/results_ablation.png)

### `EXTENSION` Fairness audit and mitigation

With one threshold for everyone, the false-alarm rate is **13.5%** in the most deprived band of the
Index of Multiple Deprivation (IMD) and **5.3%** in the least deprived. Giving each band its own
threshold brings both to about **8.3%**, and overall recall stays the same (71.6%). The thresholds
are chosen on one half of the students and tested on the other.

The trade-off: 121 more at-risk students in the most deprived band go unflagged.
![Fairness](results/figures/results_fairness.png)

### `EXTENSION` Other extra analyses

| Analysis | Result | Source |
|---|---|---|
| Rule-based baselines | Best rule ("missed an assessment OR low clicks"): F1 0.697, AUC 0.824. The models beat it clearly. | `results/baselines_summary.csv` |
| Statistical tests (Friedman, Nemenyi, Wilcoxon + Holm) | XGBoost ranks first on AUC (Friedman p < 10⁻²⁰) | `results/main_friedman.json` |
| Imbalance handling (SMOTE / none / class weights) | Same AUC; class weights give the best F1 (0.776) | `results/imbalance_summary.csv` |
| Generalisation | Trained on 2013 and tested on 2014: AUC 0.886. Leave one module out: 0.83–0.91. | `results/generalization.csv` |
| Threshold trade-off | Precision and recall at every threshold | `results/threshold_table.csv` |
| Per-student terminal report | `python -m src.demo` | `src/demo.py` |
| Automated tests (38) + CI on every push | See [section 6](#6-how-it-is-tested) | `tests/` |
| `--quick` mode | Reproduces the main table in about 2 minutes | `src/config.py` |

---

## 5. Run it yourself

### Setup

Tested with Python 3.13 on macOS.

```bash
git clone https://github.com/SoumilChhabra/cosc329-soumilchhabra.git
cd cosc329-soumilchhabra
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Get the data

The raw data is not committed. Download OULAD from
[UCI (dataset 349)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
or the identical [Kaggle copy](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad).
Put the seven CSVs in `data/raw/`:

```
data/raw/
├── assessments.csv          ├── studentInfo.csv
├── courses.csv              ├── studentRegistration.csv
├── studentAssessment.csv    ├── studentVle.csv
└── vle.csv
```

The first run condenses `studentVle.csv` (10.6M rows) into `data/processed/`. This takes a few
minutes; later runs reuse it.

### Fastest path (about 3 minutes)

```bash
pytest                                       # 38 tests, ~40 s (works even without the data)
python -m src.run_experiments --quick main   # 5-model comparison, ~2 min → results/quick/
python -m src.demo                           # risk report for one student, ~10 s
```

### Everything

| Command | What it does | Time* |
|---|---|---|
| `python -m src.run_experiments --quick` | Every stage at reduced size → `results/quick/` | ~22 min |
| `python -m src.run_experiments` | Full protocol, all stages → `results/` | several hours |
| `python -m src.run_experiments main fairness` | Selected stages only | varies |
| `python -m src.plots` | Redraw every figure in `results/figures/` | ~10 s |
| `python -m src.export_advisor` | `EXTENSION` lead-time analysis + advisor page data | ~4 min |

\*On an 8-core laptop. Quick mode reproduces the full main table to within 0.001 AUC.

Stages of `run_experiments`:
- `main`: the planned 5-model comparison.
- `EXTENSION` stages: `baselines`, `sweep`, `ablation`, `imbalance`, `generalization`, `explain`,
  `fairness`, `threshold` and `mitigation`. `threshold` and `mitigation` read the output of `main`.

To report on a different student:
`python -m src.demo --student 123456 --module BBB --presentation 2014J --cutoff 0.25 0.5`.

### Advisor page locally

```bash
cd advisor && python -m http.server 8000      # then open http://localhost:8000
```

## 6. How it is tested

38 pytest tests check the claims the method depends on:
- **no leakage**: no data from after the cut-off reaches the features,
- SMOTE touches training folds only,
- no student appears in both train and test,
- the label mapping,
- reproducibility,
- hand-calculated feature values,
- a model-quality test on the real data: XGBoost must reach ROC-AUC ≥ 0.88 and beat the best rule.

33 of the tests use a small synthetic dataset shaped like OULAD. They need no download and run in
GitHub Actions on every push.

To check that the leakage test really works, five different leaks were planted in the feature code
one at a time. The test caught every one.

Full testing criteria, test data and results: **[`tests/README.md`](tests/README.md)**.

## 7. Limitations

- **About half of all withdrawals happen before 10% of the course** (4,878 of 10,156). No
  mid-course model can see them, so the lead-time figures apply only to students still enrolled at 10%.
- **False alarms add up over time.** 32% of students who pass are flagged at some cut-off.
- **Risk scores rank well but are not calibrated probabilities.** SMOTE pushes them upwards, so a
  score of 0.7 does not mean a 70% chance.
- **The statistical tests overstate significance.** The 25 trials reuse the same data, so they are not
  independent. The ranking is consistent, but differences of 0.003 AUC mean nothing in practice.
- **The secondary experiments use 5 trials** instead of 25 to keep compute reasonable.
- **Per-group thresholds use a sensitive attribute** (deprivation band). They show the trade-off;
  they are not a recommendation to deploy.
- **The advisor page samples 50 students per outcome**, so it shows far more at-risk students than a
  real course would.
- Minor: on the cut-off sweep figure, the XGBoost and Random Forest labels overlap at 75%.

## 8. Plan vs delivery checklist

**Status: complete.** Every planned feature is implemented, run and tested. The final report is
submitted separately.

| Planned feature | Code | Evidence |
|---|---|---|
| Midterm cut-off (no data on or after it) | `src/features.py` | leakage test in `tests/test_features.py` |
| Engagement features (17) | `src/features.py` | `docs/feature_engineering.md` |
| Forum features (4) | `src/features.py` | `results/ablation_summary.csv` |
| Assessment features (13) | `src/features.py` | `results/shap_importance.csv` |
| Demographic features (9) | `src/features.py` | `results/fairness.csv` |
| SMOTE on training folds only | `src/models.py` | `tests/test_pipeline.py` |
| 5 classifiers (RF, XGBoost, LR, SVM, NB) | `src/models.py` | `results/main_summary.csv` |
| 10-fold stratified CV × 25 trials, mean ± SD of P, R, F1, ROC-AUC | `src/evaluate.py` | `results/main_folds.csv`, `main_summary.csv` |
| Notebooks and plots | `notebooks/`, `src/plots.py` | `results/figures/` |
| Presentation video | `presentation/` | submitted separately |

Everything else in this repository is an **`EXTENSION`** (see [Beyond the plan](#4-beyond-the-plan-extensions)).

## 9. Repository map

```
.
├── src/
│   ├── config.py            # paths, protocol constants, quick mode
│   ├── data.py              # loading OULAD; daily click aggregation (cached)
│   ├── features.py          # 43 features per student at a cut-off
│   ├── models.py            # 5 classifier pipelines (impute, scale, SMOTE, model)
│   ├── evaluate.py          # repeated grouped CV, metrics, statistical tests
│   ├── run_experiments.py   # main comparison + EXTENSION stages
│   ├── export_advisor.py    # EXTENSION: lead time + advisor page data
│   ├── plots.py             # every figure
│   └── demo.py              # EXTENSION: per-student risk report
├── advisor/                 # EXTENSION: interactive advisor page (index.html + advisor.json)
├── tests/                   # EXTENSION: pytest suite, synthetic OULAD, testing criteria
├── results/                 # per-fold and summary CSVs for every stage
│   └── figures/             # EDA and results figures
├── notebooks/
│   ├── 01_eda.ipynb         # outcomes, engagement over time, withdrawal timing
│   └── 02_results.ipynb     # results walkthrough with figures
├── docs/
│   └── feature_engineering.md   # every design decision and rejected alternative
├── presentation/            # scripts that built the presentation video
├── data/raw/                # OULAD CSVs (not tracked)
├── requirements.txt
└── pytest.ini
```

## 10. About the author

<img src="docs/author.png" alt="Soumil Chhabra" width="110" align="left">

**Soumil Chhabra**<br>
Final-year BSc Honours in Computer Science (Minor in Management, Co-op), UBC Okanagan, graduating 2027<br>
President of the Computer Science Course Union (CSCU) · Teaching Assistant · Residence Advisor<br>
[LinkedIn](https://www.linkedin.com/in/soumilchhabra) · [GitHub](https://github.com/SoumilChhabra)

<br clear="left">
