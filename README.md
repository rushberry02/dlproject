# Customer churn prediction

For Docker and Render deployment, see [DEPLOYMENT.md](DEPLOYMENT.md).

ANN-based customer churn prediction with a Streamlit app and a reproducible
comparison of **Logistic Regression, Random Forest, XGBoost, and ANN**.

## Setup

Use Python 3.11 (compatible with this project's TensorFlow 2.15 pin):

```powershell
python -m pip install -r requirements.txt
```

The included local environment can be used as `.\venv\python.exe` on Windows.

## Compare the four models

The original dataset remains `Churn_Modelling.csv`. The larger, explicitly
synthetic training expansion is described below.

Open `model_comparison.ipynb`, or run:

```powershell
.\venv\python.exe compare_models.py
```

Optional arguments: `--epochs 50`, `--seed 42`, `--threshold 0.5`,
`--data Churn_Modelling.csv`, and `--output comparison_results`.

The comparison uses identical stratified 60% training, 20% validation, and 20%
test partitions for every model. Customer IDs, names, and row numbers are excluded.
Scaling and categorical encoding are fitted on training rows only. The ANN uses
validation loss for early stopping; test data is never used during training.
Models use documented fixed settings in `compare_models.py`, without hyperparameter
search or class weighting. This is a baseline comparison, not proof that any model
is optimal. All models are freshly trained for a consistent split; the original
`model.h5` is not used or overwritten.

The winner is selected by **validation ROC-AUC**, before computing test metrics.
The shared classification threshold defaults to 0.5. ROC-AUC and average precision
use probabilities; accuracy, precision, recall, F1, and confusion matrices use the
threshold. Average precision summarizes the precision-recall curve, which is
helpful because churn is the minority class. If tuning models or thresholds later,
use validation data and reserve a fresh holdout for the final assessment.

Outputs in `comparison_results/` (replaced on each run):

- `validation_metrics.csv` and `test_metrics.csv`: side-by-side model metrics.
- `test_curves.png`: ROC and precision-recall comparisons.
- `confusion_matrices.png` and `ann_learning_curve.png`.
- `test_predictions.csv`: actual labels and each model's probabilities.
- `run_metadata.json`: selected model, settings, versions, split row indices, and ANN history.
- `preprocessor.joblib`, `logistic_regression.joblib`, `random_forest.joblib`,
  `xgboost.json`, and `ann.keras`: comparison artifacts.

Apply the saved preprocessor to raw feature columns before using a comparison
model. These artifacts use a different preprocessing schema from the original app;
they are kept separately and are not automatically deployed. Only load trusted
pickle/joblib artifacts. A fixed seed improves repeatability, but results can vary
across library versions and hardware. Runtime package versions are recorded.

## Tune and regularize the ANN

Open `ann_tuning.ipynb`, or run:

```powershell
.\venv\python.exe tune_ann.py --trials 12 --epochs 60 --patience 8
```

Keras Tuner RandomSearch tunes:

| Parameter | Candidates |
| --- | --- |
| Hidden layers | 1, 2, 3 |
| Neurons per hidden layer | 32, 64, 96, 128 (independently per active layer) |
| Adam learning rate | 0.0001, 0.0003, 0.001, 0.003 |
| Dropout after each hidden layer | 0.1, 0.2, 0.3, 0.4 |
| Hidden-layer L2 strength | 0.000001, 0.00001, 0.0001, 0.001 |

All tuning candidates include Dropout and L2. EarlyStopping monitors `val_auc`
with `mode="max"`, restores best weights, and stops after 8 epochs without
improvement by default. Each trial and the baseline get at most 60 epochs,
batch size 32, and the same training-only preprocessing and 60/20/20 split.
The baseline uses 64/32 neurons, learning rate 0.001, no Dropout or L2, and
the same AUC-based early stopping. Its stopping rule differs from the older
four-model comparison, which monitors validation loss.

The tuner ranks trials by Keras validation AUC (a threshold-based approximation).
It loads the best trial's best AUC checkpoint directly. Exact scikit-learn ROC-AUC
is reported afterward and selects between baseline and tuned ANN before test
evaluation. Test rows are not used to choose architecture, learning rate,
regularization, stopping epoch, or classification threshold. The threshold remains
0.5 unless specified before running. More trials do not guarantee better test
performance, and this is a single split rather than cross-validation. This reuses
the previously reported holdout for continuity; use fresh data for an independent
final estimate after further project iteration.

Every run creates a fresh UTC timestamped directory under `ann_tuning_results/`:

- `trials.csv`, `best_hyperparameters.json`, and full tuner checkpoints in `search/`.
- `validation_metrics.csv`, `test_metrics.csv`, and `test_predictions.csv`.
- `learning_curves.png`, `test_curves.png`, and `confusion_matrices.png`.
- `baseline_ann.keras`, `tuned_ann.keras`, and the shared `preprocessor.joblib`.
- `run_metadata.json`: settings, versions, dataset hash, split indices, and histories.

L2 contributes to loss, so the learning plots show both loss and AUC; loss values
across differently regularized models are not directly comparable as pure
prediction loss. Existing baseline comparison files and original app artifacts
are preserved. Optional arguments also include `--data`, `--output`, `--seed`,
and `--threshold`. To use the tuned model, first apply its saved preprocessor to
raw features, then call `predict`; it is not automatically deployed to the app.

## Expanded dataset: 100,000 rows

Generate it reproducibly:

```powershell
.\venv\python.exe expand_dataset.py --total-rows 100000
```

This creates `data/expanded/Churn_Modelling_100k.csv`: all **10,000 unchanged source
records plus 90,000 synthetic records**. The source quality audit found no missing
values, duplicate customer IDs, or duplicate feature rows. No source records were
silently relabeled or "corrected." The original file stays separate.

Source records are split first with seed 42. New rows are generated exclusively
from the 6,000 training records, using nearby donors with matching geography,
gender, product count, credit-card status, active-member status, churn label, and
zero/nonzero balance. Small numeric perturbations and local interpolation produce
new feature combinations. Integers, two-decimal monetary values, source training
ranges, and zero balances are preserved. Churn labels are inherited from donors.
Synthetic IDs and surnames are explicitly artificial placeholders.

This preserves observed patterns for augmentation experiments; synthetic rows
are not additional measured customers and do not provide new real-world evidence.
The generator cannot add unobserved behavior, fix source bias, or guarantee better
model performance. Genuine population expansion requires additional observed data.

The CSV includes provenance columns, which are never model features:

| Column | Meaning |
| --- | --- |
| `IsSynthetic` | 0 for source rows, 1 for generated rows |
| `DatasetSplit` | Fixed `train`, `validation`, or `test` partition |
| `SourceRowIndex` | Zero-based original CSV row used as anchor |
| `NeighborRowIndex` | Zero-based original CSV row used as neighboring donor |

Final partitions are **96,000 training**, **2,000 original validation**, and
**2,000 original test** rows. The existing modeling scripts honor these stored
partitions and exclude provenance, names, and IDs from features. They reject
synthetic holdout rows or donors from outside original training. Changing a
model's `--seed` does not reshuffle a dataset's fixed partitions. Keep these
metadata columns intact; do not randomly split the combined CSV yourself.

To train on the expansion (model training is a separate step):

```powershell
.\venv\python.exe compare_models.py --data data/expanded/Churn_Modelling_100k.csv --output comparison_results_100k
.\venv\python.exe tune_ann.py --data data/expanded/Churn_Modelling_100k.csv --output ann_tuning_results_100k
```

`data/expanded/quality_report.json` records source/output hashes, class and
category proportions, numeric KS distances, mean shifts, correlation drift,
and limitations. `distribution_checks.png` shows training distributions;
`correlation_drift.csv` contains changes in pairwise correlations, including
churn. These are descriptive source-fidelity checks, not proof of real-world
realism. Repeated synthetic samples are correlated with their donors, so 96,000
training rows do not equal 96,000 independent observations. The same previously
reported source holdout is retained for continuity, not a new independent test.

Use `--data`, `--output`, `--total-rows`, and `--seed` to customize generation.
Generated files are excluded from Git and can be regenerated. Run the leakage
checks with `.\venv\python.exe -m unittest discover -s tests`.

## Run Churn Studio

```powershell
.\venv\python.exe -m streamlit run app.py
```

The app provides a two-column customer form with explicit prediction submission,
churn probabilities, a configurable alert threshold, CSV batch scoring for up
to 100,000 rows, full prediction downloads, prediction quality metrics, and a dataset
overview. Invalid uploads show row-level errors and are not partially scored.
Download the template in the Batch CSV tab for the expected schema. Categories
are normalized for capitalization and surrounding whitespace; numeric ranges,
integer fields, missing values, and unsupported categories are checked.

Available comparison models and the latest completed tuned ANN are discovered
automatically. Each uses its matching preprocessor. Additional runs saved under
`comparison_results*` or `ann_tuning_results*` are also discovered. With only the
original artifacts present, the app falls back to `model.h5` and its encoders.
Models load lazily and are cached until their artifact files change. Input paths
are resolved relative to the project, so launch works from other directories.

The app automatically selects the available model with the highest recorded
validation ROC-AUC, including completed tuned ANN runs. It never ranks by test
scores. Equal validation scores use a stable alphabetical tie-break. A single
available model can be used without a leaderboard; multiple candidates without
valid validation results show a setup message. Algorithm names and the model
picker are hidden from the interface, including business summaries and quality
metrics. Research comparison artifacts remain available in the project files.
The default alert threshold is 0.5;
changing it updates saved probability classifications without rerunning inference.
Saved evaluation scores retain their original evaluation threshold. The dataset
tab distinguishes source records from generated rows; it does not imply that
existing models have been retrained on the expansion. Only trusted local model
artifacts are loaded; uploads accept CSV data, not model files.

Run all checks with `.\venv\python.exe -m unittest discover -s tests -v`.
The checks cover saved-model prediction consistency, input validation, Streamlit
customer/batch interactions, automatic selection, threshold updates, and split safety.

### Business analytics and SHAP

**Business analytics** opens first and automatically scores all 10,000 source
records, without an upload or prediction button. Its probabilities are cached
by the source file revision and chosen prediction artifacts, so threshold and
filter changes do not rerun inference. This is portfolio analytics across all
source records (including training records), not a held-out performance estimate.
For a different portfolio, score a CSV in **Batch CSV**; the dashboard then
switches to that upload. The **Dashboard data** control lets you return to the
source dataset. Clearing an upload or uploading an unscored/invalid replacement
returns the dashboard to the source dataset. Counts, the risk donut chart,
geography comparisons, and the customer review list use the active portfolio's
actual model probabilities. High risk is probability at or above the
sidebar threshold; medium risk starts at half that threshold; low risk is below
the medium boundary. Geography and record-origin filters update the dashboard.
The review list can also be filtered by risk and downloaded. Synthetic rows are
identified when the upload contains valid `IsSynthetic` metadata. The geography
chart reports mean predicted probability; the accompanying alert share is a
different metric. Neither is an observed churn rate.

After submitting a customer prediction, select **Explain this prediction**.
Model-agnostic permutation SHAP supports the comparison models and tuned ANN in
probability space. It uses 32 sampled original training records as a reference
and 10 permutations. Numeric codes mask each categorical feature as a whole;
they do not change the trained model's preprocessing. Red contributions raise
predicted churn probability and green contributions lower it, measured in
percentage points. The baseline plus all ten feature contributions reconciles
with the customer probability. Contributions can be downloaded as CSV.

Explanations are approximate and depend on the reference sample. Masking can
combine correlated features in unusual ways; SHAP describes the fitted model,
not causal effects or guaranteed results from changing customer attributes.
The first explanation can take longer while SHAP initializes. Explanation results
are retained only for the submitted profile and model revision in the current
session; changing the alert threshold does not recompute them. Legacy-only model
artifacts without recorded training metadata can predict but cannot supply this
training-based SHAP reference. The app reports explanation failures separately
so the existing prediction remains available.
