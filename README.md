# Early Prediction of At-Risk Students (OULAD)

COSC 329: Learning Analytics, Course Project (Option 2: At-Risk Prediction, 1-person)

**Author:** Soumil Chhabra (Student No. 66464330)

## Overview

This project predicts which students are **at risk of failing or withdrawing** from an online course, using only data available up to a simulated **midterm cut-off**. It uses the [Open University Learning Analytics Dataset (OULAD)](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad), which contains demographic, engagement (VLE clickstream), and assessment data for students across several courses and presentations.

**Target label (binary):**

- `1` = at risk (`final_result` is **Fail** or **Withdrawn**)
- `0` = not at risk (`final_result` is **Pass** or **Distinction**)

## Research Question

How accurately can standard classifiers identify at-risk students early in a course, and which kinds of features (engagement, forum interaction, assessment, demographics) matter most?

## Data

The OULAD files used:

| File | Contents |
|---|---|
| `studentInfo.csv` | Demographics and final result (the label) |
| `studentVle.csv` | Daily clicks per student per VLE resource |
| `vle.csv` | Resource types (used to separate forum activity from other material) |
| `studentAssessment.csv` | Assessment submissions and scores |
| `assessments.csv` | Assessment type, due date, weight |
| `studentRegistration.csv` | Registration and unregistration dates |
| `courses.csv` | Module and presentation lengths |

The raw data is **not** committed to this repository. Download it from Kaggle and place the CSVs in `data/raw/`.

## Method

1. **Midterm cut-off:** For each module presentation, a cut-off day is set at the midpoint of the course. Only records dated **before** the cut-off are used to build features. This prevents label leakage.
2. **Feature engineering** (one row per student per module presentation):
   - *Engagement:* total clicks, active days, clicks per week, and resource-type breakdowns
   - *Forum interaction:* clicks on `forumng` resources
   - *Assessment:* mean score, number submitted, late submissions, and missing submissions before the cut-off
   - *Demographics:* gender, age band, highest education, IMD band, disability, previous attempts, and studied credits
3. **Class imbalance:** **SMOTE** is applied to the **training folds only**. Test folds keep the real class distribution.
4. **Classifiers:** Random Forest, XGBoost, Logistic Regression, Support Vector Machine, and Naive Bayes.
5. **Evaluation:** 10-fold stratified cross-validation, repeated over **25 independent trials** with different random shuffles. The repository reports the mean and standard deviation of:
   - Precision
   - Recall
   - F1
   - ROC-AUC

Feature trade-offs and design decisions are documented in `docs/feature_engineering.md`.

## Repository Structure

```
.
├── data/
│   └── raw/                  # OULAD CSVs (not tracked by git)
├── docs/
│   └── feature_engineering.md
├── notebooks/                # Exploration and analysis
├── results/                  # Metric tables and plots
├── src/                      # Feature building and experiment code
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/cosc329-soumilchhabra.git
cd cosc329-soumilchhabra
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, pandas, numpy, scikit-learn, imbalanced-learn, xgboost, matplotlib, seaborn

## Timeline

| Week | Work |
|---|---|
| 8 | Explore OULAD; define the label and the cut-off; set up the repo |
| 9 | Build feature vectors; handle missing values; document trade-offs |
| 10 | Midterm break |
| 11 | Implement the 5 classifiers with SMOTE in CV pipelines; run a test |
| 12 | Run the full experiments (25 × 10-fold); analyze results and plots |
| 13 | Record and submit the presentation video |
| 14 | Finalize the report and code; submit all deliverables |

## Status

🚧 In progress
