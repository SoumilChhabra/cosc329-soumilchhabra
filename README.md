# MIDAS: Midpoint Identification of Disengaged At-risk Students

COSC 329: Learning Analytics, Course Project (Option 2: At-Risk Prediction, 1-person)

**Author:** Soumil Chhabra (Student No. 66464330)

MIDAS predicts which students in an online course will **fail or withdraw**, using only the
data available up to a point partway through the course (the main analysis uses the midpoint).
It uses the Open University Learning Analytics Dataset (OULAD): 32,593 enrolments over 22 course
presentations, with demographics, 10.6M rows of VLE clickstream, and assessment records.

## Results at a glance

At the course midpoint, 24,612 students are still enrolled and 37.5% of them go on to fail or
withdraw. Every number below comes from `results/`.

| | Value |
|---|---|
| Best model, ROC-AUC (XGBoost, 25 trials × 10-fold CV) | **0.905 ± 0.006** |
| F1 / precision / recall (XGBoost, threshold 0.5) | 0.771 / 0.837 / 0.716 |
| Best simple rule ("missed an assessment OR fewer than half the median clicks"), F1 / AUC | 0.697 / 0.824 |
| ROC-AUC at 20% of the course (day ~52) | 0.826 |
| Trained on 2013, tested on 2014 | 0.886 |
| Withdrawing students flagged before they left / median warning | **80% / 64 days** |

![Model comparison](results/figures/results_model_comparison.png)

Main findings:

- **Assessment behaviour carries most of the signal.** Removing the assessment features costs
  0.05 AUC; removing forum or demographic features costs almost nothing (≤ 0.002).
  The top SHAP features are the share of coursework missed, days since last login and the
  weighted coursework score.
- **Useful predictions come early.** ROC-AUC rises from 0.78 at 10% of the course to 0.94 at 75%.
  ![Cut-off sweep](results/figures/results_cutoff_sweep.png)
- **XGBoost ranks first on ROC-AUC in all 25 trials** (Friedman p < 10⁻²⁰), but the top four
  models are within 0.012 of each other. Logistic Regression has the best recall (0.777).
- **Rebalancing barely matters.** SMOTE, class weights and no rebalancing give the same AUC
  (0.904–0.905); class weights give the best F1 (0.776).
- **Errors are uneven across deprivation bands.** With one threshold, the false-alarm rate is
  13.5% in the most deprived IMD band and 5.3% in the least. Per-band thresholds bring both to
  about 8.3% with overall recall unchanged (71.6%).
- **Excluding students who already withdrew matters.** Including them raises AUC to 0.948,
  because they are trivially easy to "predict". All reported results exclude them.

## Research question

How accurately can standard classifiers identify at-risk students early in a course, and which
kinds of features (engagement, forum interaction, assessment, demographics) matter most?

**Label:** `1` = at risk (`final_result` is Fail or Withdrawn), `0` = Pass or Distinction.

## Planned features and where they are delivered

Everything in the original plan is complete. Items below the line were added beyond the plan.

| Feature | Status | Code | Result / evidence |
|---|---|---|---|
| Midterm cut-off (no data on or after it) | Done | `src/features.py` | `tests/test_features.py` leakage test |
| Engagement features (17) | Done | `src/features.py` | `docs/feature_engineering.md` |
| Forum features (4) | Done | `src/features.py` | ablation: `results/ablation_summary.csv` |
| Assessment features (13) | Done | `src/features.py` | SHAP: `results/shap_importance.csv` |
| Demographic features (9) | Done | `src/features.py` | fairness: `results/fairness.csv` |
| SMOTE on training folds only | Done | `src/models.py` | `tests/test_pipeline.py` |
| 5 classifiers (RF, XGBoost, LR, SVM, NB) | Done | `src/models.py` | `results/main_summary.csv` |
| 10-fold stratified CV × 25 trials, mean ± SD of P, R, F1, ROC-AUC | Done | `src/evaluate.py` | `results/main_folds.csv`, `main_summary.csv` |
| Notebooks and plots | Done | `notebooks/`, `src/plots.py` | `results/figures/` |
| Presentation video | Done | `presentation/` | submitted separately |
| *Statistical tests (Friedman, Nemenyi, Wilcoxon + Holm)* | Done | `src/evaluate.py` | `results/main_friedman.json`, `main_wilcoxon.csv` |
| *Rule-based baselines* | Done | `src/run_experiments.py` | `results/baselines_summary.csv` |
| *Cut-off sweep (10%–75%)* | Done | `src/run_experiments.py` | `results/sweep_summary.csv` |
| *Feature-group ablation* | Done | `src/run_experiments.py` | `results/ablation_summary.csv` |
| *Imbalance comparison (SMOTE / none / weights)* | Done | `src/run_experiments.py` | `results/imbalance_summary.csv` |
| *Generalisation (2013 → 2014, leave-one-module-out)* | Done | `src/run_experiments.py` | `results/generalization.csv` |
| *SHAP explanations* | Done | `src/run_experiments.py` | `results/shap_*.csv`, figures |
| *Fairness audit and per-group threshold mitigation* | Done | `src/run_experiments.py` | `results/fairness.csv`, `mitigation.csv` |
| *Threshold trade-off* | Done | `src/run_experiments.py` | `results/threshold_table.csv` |
| *Lead time before withdrawal* | Done | `src/export_advisor.py` | `results/lead_time_summary.json` |
| *Per-student risk report (terminal)* | Done | `src/demo.py` | run it, see below |
| *Interactive advisor page* | Done | `advisor/` | open it, see below |
| *Automated tests (38) and CI* | Done | `tests/`, `.github/workflows/` | `tests/README.md` |

## Setup

Tested with Python 3.13 on macOS.

```bash
git clone https://github.com/SoumilChhabra/cosc329-soumilchhabra.git
cd cosc329-soumilchhabra
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

The raw data is not committed. Download OULAD from the
[UCI Machine Learning Repository (dataset 349)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
(the [Kaggle copy](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad)
is identical) and put the seven CSVs in `data/raw/`:

```
data/raw/
├── assessments.csv          ├── studentInfo.csv
├── courses.csv              ├── studentRegistration.csv
├── studentAssessment.csv    ├── studentVle.csv
└── vle.csv
```

The first run aggregates `studentVle.csv` (10.6M rows) into `data/processed/`, which can take a few
minutes; later runs reuse it.

## Running

| Command | What it does | Time* |
|---|---|---|
| `pytest` | All 38 tests (real-data tests skip if `data/raw/` is empty) | ~40 s |
| `python -m src.run_experiments --quick main` | Main 5-model comparison, 1 trial × 5 folds → `results/quick/` | ~2 min |
| `python -m src.run_experiments --quick` | Every stage at reduced size → `results/quick/` | ~22 min |
| `python -m src.run_experiments` | Full protocol, all stages → `results/` | several hours |
| `python -m src.run_experiments main fairness` | Selected stages only | varies |
| `python -m src.plots` | Redraw every figure in `results/figures/` | ~10 s |
| `python -m src.export_advisor` | Lead-time analysis and the advisor page's data | ~4 min |
| `python -m src.demo` | Risk report for one held-out student at 25% and 50% | ~10 s |

\*On an 8-core laptop. The quick mode reproduces the full main table to within 0.001 AUC.

Stages of `run_experiments`: `main`, `baselines`, `sweep`, `ablation`, `imbalance`,
`generalization`, `explain`, `fairness`, `threshold`, `mitigation` (`threshold` and `mitigation`
read the output of `main`).

The demo takes another student with
`python -m src.demo --student 123456 --module BBB --presentation 2014J --cutoff 0.25 0.5`.

### Advisor page

`advisor/` is a static page for 200 sample students (50 per final result). It shows each
student's risk across the course, the reasons behind it, what-if changes, and finally their real
outcome. To run it locally:

```bash
cd advisor && python -m http.server 8000      # then open http://localhost:8000
```

## Testing

38 pytest tests check the claims the method depends on: no leakage from after the cut-off,
SMOTE applied to training folds only, no student in both train and test, the label mapping,
reproducibility, hand-calculated feature values, and a model-quality test on the real data
(XGBoost must reach ROC-AUC ≥ 0.88 and beat the best rule). 33 of them run on a synthetic
OULAD-shaped dataset, so they need no download and run in CI on every push. The leakage test was
itself checked by planting five different leaks in the feature code; each one makes it fail.

Full testing criteria, test data and results: **[`tests/README.md`](tests/README.md)**.

## Repository structure

```
.
├── src/
│   ├── config.py            # paths, protocol constants, quick mode
│   ├── data.py              # loading OULAD; daily click aggregation (cached)
│   ├── features.py          # 43 features per student at a cut-off
│   ├── models.py            # 5 classifier pipelines (impute, scale, SMOTE, model)
│   ├── evaluate.py          # repeated grouped CV, metrics, Friedman / Wilcoxon
│   ├── run_experiments.py   # the 10 experiment stages
│   ├── export_advisor.py    # lead time + advisor page data
│   ├── plots.py             # every figure
│   └── demo.py              # per-student risk report
├── tests/                   # pytest suite, synthetic OULAD, testing criteria
├── results/                 # per-fold and summary CSVs for every stage
│   └── figures/             # EDA and results figures
├── notebooks/
│   ├── 01_eda.ipynb         # outcomes, engagement over time, withdrawal timing
│   └── 02_results.ipynb     # results walkthrough with figures
├── advisor/                 # interactive advisor page (index.html + advisor.json)
├── docs/
│   └── feature_engineering.md   # every design decision and rejected alternative
├── presentation/            # scripts that built the presentation video
├── data/raw/                # OULAD CSVs (not tracked)
├── requirements.txt
└── pytest.ini
```

## Status and known issues

**Status: complete.** All planned features and the extras above are implemented, run and
tested. The final report is submitted separately.

Known issues and limitations:

- **About half of all withdrawals happen before 10% of the course** (4,878 of 10,156, many before
  it starts). No mid-course model can see them, so the lead-time figures apply only to students
  still enrolled at 10%.
- **False alarms add up over time.** 32% of students who pass are flagged at some cut-off. An
  advisor using MIDAS repeatedly should expect this.
- **Risk scores rank well but are not calibrated probabilities** (SMOTE shifts them upwards).
  A score of 0.7 should not be read as a 70% chance.
- **The statistical tests overstate significance.** The 25 CV trials reuse the same data, so they
  are not independent; the Wilcoxon p-values are therefore optimistic. The ranking is consistent
  (XGBoost first on AUC in every trial), but differences of 0.003 AUC have no practical meaning.
- **The secondary experiments use 5 trials** instead of 25 to keep compute reasonable.
- **Per-group thresholds use a sensitive attribute** (deprivation band). They are reported as an
  analysis of the trade-off, not as a recommendation to deploy.
- **The advisor page's sample has 50 students per outcome**, so it shows far more at-risk students
  than a real course would.
- Minor: on the cut-off sweep figure, the labels for XGBoost and Random Forest overlap at 75%.
