# CardioLens model card

## Intended use

CardioLens is an educational portfolio app for tabular classification, probability calibration, model inspection, and interactive data analysis. The models estimate the existing `heart_disease` label in a generated dataset. The interface is designed for exploring synthetic examples and understanding model behavior.

The models have not been validated for patient diagnosis, clinical triage, treatment decisions, or future cardiovascular-event prediction. No forecast horizon can be assigned because the supplied data has no dated outcomes or follow-up. The displayed probabilities refer to the synthetic label distribution, not a person's clinical risk.

## Training data

The supplied CSV has 100,000 records with 25 predictors and a binary target. There are 53,918 negative-label records and 46,082 positive-label records. No missing cells or identical full rows were detected. Detailed field definitions, source attribution, and original-file checksums are in [DATASET.md](DATASET.md).

The source describes generating the inputs and labels mathematically. Consequently, a high test score means the model recovered patterns in this generator; it is not evidence that the same score will transfer to a different dataset or a real clinical population.

## Evaluation design

| Partition | Size | Permitted use |
| --- | ---: | --- |
| Train | 70,000 | Fit encoders/scalers and candidate estimators |
| Validation | 10,000 | Select the candidate model by ROC-AUC |
| Calibration | 10,000 | Fit probability calibration after the base estimator is fixed |
| Test | 10,000 | Produce the reported final evaluation |

The split is stratified on the target, uses a fixed seed of 42, and retains original CSV row indices. Split indices and hashes are saved with the artifacts so their separation can be inspected. The training pipeline learns preprocessing on training records only. There is no oversampling step and the target is excluded from the inputs.

Candidate families are logistic regression, random forest, and histogram gradient boosting. All candidates see the same train/validation partitions. Validation ROC-AUC selects the base estimator before test results are calculated. Calibration uses a separate partition; the selected base estimator is not refitted on test data.

The test set is an internal holdout from one synthetic source. It is not an external validation cohort. Reusing it repeatedly to redesign the model would weaken its status as a holdout; the interactive threshold explorer is a teaching tool, not a procedure for selecting a clinical threshold.

## Probability estimates and decisions

`predict_record` returns a probability for label `1`, the corresponding uncalibrated base-model probability, and a class decision at the requested threshold. The default decision threshold is 0.5. That threshold is a demo convention, not a medically approved operating point.

The calibration plot compares predicted probabilities with observed positive-label fractions. Brier score measures squared probability error; ROC-AUC measures ranking. These measures answer different questions, so no single metric is presented as sufficient evidence of model quality.

Changing a decision threshold trades off different types of errors. The app makes the resulting confusion matrix visible. Its threshold slider does not retrain the model or change its probability estimates.

## Feature-set experiment

Three models use a common family, common training settings, and identical data partitions:

- **Lifestyle + basic demographics:** age, sex, BMI, smoking, alcohol, activity, diet score, sleep, and stress.
- **Clinical + heart-rate summaries:** blood pressure, cholesterol, glucose flag, maximum heart rate, ECG category, exercise angina, ST depression, ST slope, resting heart rate, and HRV score.
- **All 25 inputs:** the complete permitted predictor set, including history, income, and region.

The combined model contains inputs beyond the union of the two smaller sets. Performance differences therefore measure these explicitly defined bundles, not the isolated effect of a medical test or the causal effect of a lifestyle change. Calibration is fitted separately for each relevant model on the same calibration partition.

## Explanations

SHAP is used to explain the selected base estimator. Encoded contributions are grouped back to the named input fields. Each explanation reports its base value, contributions, resulting score, and output space. The sum of contributions plus the base value reconstructs that score within numerical tolerance.

For logistic regression or histogram gradient boosting, the explanation may be in raw log-odds. For a probability-space explanation, the panel explicitly states that space. The separately calibrated probability is also shown, but it is not claimed to equal a sum of raw-score contributions. Explanations depend on the chosen reference/background distribution.

An attribution describes how this fitted model computes a score. It does not prove why disease occurs, identify a treatment, or establish what would happen after an intervention. Correlated features can share or redistribute apparent importance.

## Subgroup inspection

Where subgroup error metrics are reported, read them with the subgroup's record count and positive-label count. They describe model behavior on this synthetic holdout. They do not prove fairness, absence of bias, or performance across unobserved identities or populations. The source contains only two recorded sex categories and a limited set of region/income categories.

## Input contract and serving

The app requires all inputs used by the requested model. It rejects missing fields, unknown fields, unknown categories, non-finite numbers, fractional binary flags, and values outside the observed dataset bounds. It does not silently invent missing clinical measurements. Bounds enforce the scope of this demo and are not healthy/unhealthy cutoffs.

Preprocessing and model artifacts are loaded from bundled local files, with no training during app startup. Form inputs are used for the current prediction and are not written into the training file by the app. Session/UI state can retain inputs during an active browser session. CSV/report download actions are explicit user actions.

Model artifacts use Python serialization and must be treated as trusted project files. Keep dependency versions aligned with the saved artifact versions. A model can be valid for the software schema and still behave unreliably on an unusual combination of inputs.

## Reproducibility and results

Run `python scripts/train.py` from the project root to regenerate the artifacts. The training report records actual metrics, source identity, splits, selection rule, and package versions. Exact candidate parameters are defined in the training script and retained in the fitted pipelines. The app reads saved results rather than substituting advertised source benchmarks.

### Bundled run: candidate models

These are uncalibrated base-estimator metrics. Validation ROC-AUC selected logistic regression; test results did not select the candidate.

| Candidate | Validation ROC-AUC | Test ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.85528 | 0.85721 | 77.75% | 77.46% | 72.94% | 0.75131 |
| Random forest | 0.84491 | 0.84394 | 76.13% | 75.96% | 70.51% | 0.73134 |
| Histogram gradient boosting | 0.85355 | 0.85465 | 77.58% | 76.87% | 73.44% | 0.75117 |

### Bundled run: served calibrated model

The default inference path uses the selected logistic regression pipeline plus a sigmoid mapping fitted on the separate calibration partition. The fixed classification threshold is 0.5.

| Measure | Final test value |
| --- | ---: |
| Test records | 10,000 |
| Positive-label records | 4,608 |
| ROC-AUC | 0.85721 |
| Accuracy | 77.68% |
| Precision | 77.26% |
| Recall | 73.07% |
| Specificity | 81.62% |
| F1 | 0.75106 |
| Brier score | 0.15290 |

| Actual label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 | 4,401 | 991 |
| 1 | 1,241 | 3,367 |

The calibrated model's accuracy differs slightly from the base model because calibration moves some scores across 0.5. Its Brier score improved only slightly, from 0.1529228 to 0.1529044. ROC-AUC stayed the same. Calibration is included as a prespecified modeling step, not because test inspection was used to choose the more favorable result.

### Bundled run: feature sets

All three feature-set models use logistic regression and separate sigmoid calibration under the same procedure.

| Feature set | Inputs | ROC-AUC | Accuracy | Precision | Recall | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lifestyle + basic demographics | 9 | 0.80288 | 72.90% | 71.60% | 68.27% | 0.18035 |
| Clinical + heart-rate summaries | 10 | 0.81551 | 73.74% | 73.26% | 67.73% | 0.17437 |
| All inputs | 25 | 0.85721 | 77.68% | 77.26% | 73.07% | 0.15290 |

These are measurements from one stratified internal holdout. No external validation or confidence-interval study was performed. The machine-readable report remains the authoritative record of unrounded values.

## Method references

- [scikit-learn: common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn: probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [SHAP documentation](https://shap.readthedocs.io/en/latest/)
- [Source dataset documentation](https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026)

