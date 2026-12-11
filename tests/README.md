# Tests

```bash
pytest                 # everything (~40 s; real-data tests skip if data/raw/ is empty)
pytest -m "not realdata"   # synthetic-data tests only, no OULAD download needed
pytest -m realdata     # checks against the real data and the saved results
```

## Test data

- **Synthetic OULAD** (`tests/synthetic.py`). It has the same seven tables, columns and `?`
  missing-value coding as the real files, with 240 enrolments over two presentations. It is
  generated fresh for each test, so no data is committed. It deliberately includes repeat
  students, students who never log in, students who withdraw early, late submissions, missing
  scores, formative (weight 0) assessments and an exam with no due date. To inspect it:
  `python -m tests.synthetic data/synthetic`.
- **Real OULAD** in `data/raw/` (UCI dataset 349, see the main README). Tests that need it are
  marked `realdata` and skip automatically when it is missing.

## Testing criteria

| Area | What is tested | Pass criterion | File |
|---|---|---|---|
| **No label leakage** | Every record dated on or after the cut-off is changed: clicks multiplied, new clicks added, scores changed, missed work "submitted" late, a new assessment added, withdrawal dates moved | Every feature of every student is **identical** before and after, at two cut-offs | `test_features.py` |
| Leakage test control | Clicks *before* the cut-off are changed | Features **do** change, so the test above can fail | `test_features.py` |
| Label | Fail / Withdrawn → 1, Pass / Distinction → 0 | Exact mapping on every row | `test_features.py` |
| Cut-off | Cut-off day at 25%, 50% and 75% | Equals `round(fraction × presentation length)` | `test_features.py` |
| Population | Students who withdrew before the cut-off | All excluded; all kept when the flag is off | `test_features.py` |
| Assessment features | A hand-built student (on time, late, submitted after the cut-off) | All 13 values match hand calculation | `test_features.py` |
| Engagement features | Students who never log in | 0 clicks, inactive since cut-off + 30 days | `test_features.py` |
| Monotonicity | Cut-off 25% vs 50% | Cumulative counts never decrease | `test_features.py` |
| **SMOTE on training folds only** | A recording classifier inside the real pipeline | Fitted on balanced classes; predicts on the untouched test rows | `test_pipeline.py` |
| Imbalance options | `smote` / `none` / `weight` | Correct steps and class weights | `test_pipeline.py` |
| All five models | Fit and predict on data with missing values | Run without error; scaling only for LR, SVM, NB | `test_pipeline.py` |
| **Grouped CV** | Students who appear in two presentations | Never in both train and test, over 3 trials | `test_pipeline.py` |
| CV folds | Partition, stratification, reproducibility | Every row tested once; fold at-risk rate within 0.15; same seed gives same folds | `test_pipeline.py` |
| End to end | Features → CV → metrics on synthetic data | ROC-AUC > 0.75; two runs identical | `test_pipeline.py` |
| Metrics and statistics | Known confusion matrix; Friedman; Holm | Exact values; correct ranks; Holm p ≥ raw p and monotone | `test_pipeline.py` |
| Real population | Midpoint population | 32,593 enrolments in total; 24,612 at the cut-off; 37.5% at risk | `test_real_data.py` |
| **Model quality** | XGBoost, 1 trial × 10-fold CV on real data | ROC-AUC ≥ 0.88, F1 ≥ 0.72, and beats the best rule (AUC 0.824, F1 0.697) | `test_real_data.py` |
| Saved results | `results/main_folds.csv` and `main_summary.csv` | 1,250 rows (25 × 10 × 5); summary matches folds; XGBoost AUC 0.905 | `test_real_data.py` |

## Checking that the leakage test works

A test that always passes proves nothing, so the leakage test was checked by planting leaks in
`src/features.py` one at a time and confirming that the suite fails:

| Planted leak | Caught by |
|---|---|
| Clicks on the cut-off day itself included (`<=` instead of `<`) | leakage test |
| Click date filter removed | leakage test |
| Submissions made after the cut-off counted as submitted | leakage test |
| Assessments due after the cut-off counted | leakage test, hand-built student |
| Early-withdrawal exclusion using the course end instead of the cut-off | population test |

An edit that changes nothing passes, as expected.
