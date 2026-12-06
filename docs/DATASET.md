# Dataset and data dictionary

## Identity and provenance

CardioLens uses the user-supplied `heart_disease_prediction_2026.csv`. Its bytes match the CSV published in [Mohan Krishna Thalla's Heart Disease Prediction Dataset 2026 repository](https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026). The match was verified against the publisher's Git blob metadata, not merely the filename.

| Identity | Value |
| --- | --- |
| Original bytes | 12,401,669 |
| Git blob SHA-1 | `3e85a8d3b525dc4ed0fbc6f9e9c43a1c843e2856` |
| Original-file SHA-256 | `34ba7205d95f3ffed5b707c763068be0d3a91ba0ac50fe97e13500ef718e47c8` |
| Records | 100,000 |
| Columns | 25 inputs and 1 target |
| Missing cells detected | 0 |
| Exact duplicate rows | 0 |
| Target counts | `0`: 53,918; `1`: 46,082 |

The source describes generating demographic, lifestyle, history, clinical, and heart-rate variables and then generating the target with a logistic model. CardioLens therefore treats these records as **synthetic educational data**. The source's claims of clinical realism are not independent evidence of validation in real patients.

The bundled compressed file preserves the supplied values. Compression changes the container's checksum; use the original bytes or the training report's appropriate hash when verifying identity.

## Reading the dictionary

Ranges and category sets below were measured from the supplied CSV. They are the supported data domain for this demo, **not clinical reference intervals**. Descriptions and units are attributed to the linked source where specified. Definitions of collection instruments, category thresholds, and measurement protocols are incomplete.

| Column | Type and observed values | Meaning or interpretation |
| --- | --- | --- |
| `age` | Integer, 29–80 | Age in years |
| `sex` | Female; Male | The two sex categories present in the source |
| `bmi` | Number, 15.0–54.6 | BMI, kg/m² |
| `region` | Midwest; Northeast; Southeast; Southwest; West | Source describes US region categories; no representative sample is established |
| `income_level` | High; Low; Middle | Income tier; cutoffs and currency are unspecified |
| `smoking_status` | Current; Former; Never | Smoking category |
| `alcohol_intake` | Heavy; Moderate; Non-drinker | Intake category; amounts are unspecified |
| `physical_activity` | Active; Light; Sedentary; Very Active | Activity category; duration/intensity thresholds are unspecified |
| `diet_quality` | Integer, 1–10 | Source diet score; higher means better in the generator; no validated questionnaire supplied |
| `sleep_hours` | Number, 4.0–10.0 | Average nightly sleep hours |
| `stress_level` | Integer, 1–10 | Source stress score; scoring instrument is unspecified |
| `diabetes` | Binary, 0 or 1 | Diabetes history flag |
| `hypertension` | Binary, 0 or 1 | Hypertension history flag |
| `family_history` | Binary, 0 or 1 | Family-history flag |
| `previous_heart_event` | Binary, 0 or 1 | Previous cardiac-event flag; timing is unavailable |
| `resting_bp` | Integer, 80–200 | Source defines resting systolic blood pressure, mmHg |
| `cholesterol` | Integer, 100–400 | Source defines total cholesterol, mg/dL |
| `fasting_blood_sugar` | Binary, 0 or 1 | Source defines a glucose >120 mg/dL flag; not a measured glucose value |
| `max_heart_rate` | Integer, 107–202 | Source defines maximum exercise-test heart rate, bpm |
| `resting_ecg` | Left Ventricular Hypertrophy; Normal; ST-T Abnormality | A categorical result, not a raw ECG recording |
| `exercise_angina` | Binary, 0 or 1 | Exercise-angina flag |
| `st_depression` | Number, 0.0–6.2 | ST-depression/oldpeak feature; source does not specify a measurement unit |
| `st_slope` | Downsloping; Flat; Upsloping | ST-slope category |
| `avg_resting_hr` | Number, 40.0–110.0 | Average resting heart rate, bpm |
| `hrv_score` | Number, 5.0–100.0 | Engineered composite score; not verified HRV in milliseconds |
| `heart_disease` | Binary, 0 or 1 | Generated target; source maps 0 to no disease, 1 to disease present |

Binary history/clinical flags use `0` for absence and `1` for presence according to the source description. The target is always excluded from prediction inputs.

## What this file does not establish

There is no patient identifier, observation date, event date, follow-up duration, treatment record, or raw sensor waveform. It cannot establish time-to-event prediction, a forecast horizon, treatment effects, or real-time monitoring. A no-duplicate check is a check of entire rows; it is not an independent study of patient identity.

Even though values fall within the file's observed bounds, arbitrary combinations entered in the form may be uncommon or absent in the training data. The form checks schema validity, not physiological plausibility. Group comparisons describe this generator's data; they do not estimate real-world disease prevalence or prove medical causes.

## Attribution and license

- **Dataset author credited by the source:** Mohan Krishna Thalla.
- **Dataset repository:** [Heart-Disease-Prediction-Dataset-2026](https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026).
- **Source license statement:** The source README identifies the dataset as MIT-licensed. The repository listing at verification contained the README and CSV, with no separate license file. This document preserves the attribution and source of that statement.
- **CardioLens code:** The project's [LICENSE](../LICENSE) applies to original application code. It does not replace the data provider's attribution or terms.

