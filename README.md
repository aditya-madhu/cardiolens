<div align="center">

# 🫀 CardioLens

### Explore the data. Understand the model. Explain the prediction.

**An interactive, explainable machine-learning playground built on 100,000 synthetic health profiles.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://cardiolens-health.streamlit.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-008C82)](LICENSE)
[![Data: synthetic](https://img.shields.io/badge/Data-Synthetic-6C8CA5)](docs/DATASET.md)

[**Live demo**](https://cardiolens-health.streamlit.app/) · [**Explore features**](#-six-connected-workspaces) · [**Model results**](#-measured-results) · [**Run locally**](#-quick-start) · [**Deploy**](docs/DEPLOYMENT.md) · [**Safety & limitations**](#-important-limitations)

</div>

---

> [!IMPORTANT]
> **Educational demonstration, not a medical device.** CardioLens predicts the label of a *synthetic* dataset. It does **not** diagnose heart disease or estimate personal future health risk. Its probabilities are not clinically validated.

## ✨ At a glance

| Dataset | Inputs | Selected model | Held-out test set |
|:--:|:--:|:--:|:--:|
| **100,000** synthetic records | **25** features | **Calibrated logistic regression** | **10,000** records |

| Test ROC-AUC | Test accuracy | Precision | Recall |
|:--:|:--:|:--:|:--:|
| **0.8572** | **77.68%** | **77.26%** | **73.07%** |

All results come from the **bundled model artifacts** and the held-out synthetic test split—not a real-world validation study.

## 🖼️ Visual tour

### Measured evaluation report

![Evaluation figure comparing model performance and calibration](docs/images/evaluation.png)

### System architecture

![Flowchart tracing synthetic CSV through training, selection, calibration and Streamlit](docs/images/architecture.svg)

<details>
<summary><strong>View editable architecture flowchart</strong></summary>

```mermaid
flowchart LR
    A["Synthetic CSV · 100k rows"] --> B["Schema validation and fixed splits"]
    B --> C["Train three candidates"]
    C --> D["Select using validation ROC-AUC"]
    D --> E["Calibrate on separate partition"]
    E --> F["Saved models and reports"]
    F --> G["Six-workspace Streamlit app"]
    B --> H["Untouched test set"]
    F --> H
```

</details>

**App screenshots:** Genuine browser screenshots are not included yet because no visual browser session could be run against a working Streamlit server in the current environment. After deploying or running locally, use [`scripts/capture_screenshots.py`](scripts/capture_screenshots.py) to capture desktop and mobile views. Do not confuse the evaluation figure above with a screenshot of the app.

## 🧭 Six connected workspaces

| Workspace | Explore |
|---|---|
| 🏠 **Overview** | Dataset summary, target distribution, age trends and key metrics |
| 🔎 **Data Explorer** | Filter synthetic records, compare label proportions and download filtered data |
| 🧪 **Prediction Studio** | Edit a synthetic profile, predict its label and inspect SHAP explanations |
| 📈 **Model Lab** | Compare candidates, ROC/calibration plots, confusion matrices and thresholds |
| 🧬 **Feature Study** | Compare lifestyle-only, clinical-only and combined input models |
| 📚 **About** | Data dictionary, provenance, methodology and intended-use limitations |

**Built with:** Python · Streamlit · pandas · NumPy · scikit-learn · Plotly · SHAP · pytest

## 📊 Measured results

Models were selected based on **validation ROC-AUC**, with a separate calibration split and a final untouched test split. All feature preprocessing was fit inside training pipelines.

| Candidate | Validation ROC-AUC | Test ROC-AUC | Test accuracy |
|---|---:|---:|---:|
| Logistic regression | **0.8553** | **0.8572** | 77.75% |
| Random forest | 0.8449 | 0.8439 | 76.13% |
| Histogram gradient boosting | 0.8536 | 0.8547 | 77.58% |
| **Selected: calibrated logistic regression** | — | **0.8572** | **77.68%** |

The selected calibrated model achieves **F1 = 0.7511** and **Brier score = 0.1529** at the default threshold, on the synthetic test split.

### Feature-group experiment

| Input group | Inputs | Test ROC-AUC | Test accuracy |
|---|---:|---:|---:|
| Lifestyle + basic demographics | 9 | 0.8029 | 72.90% |
| Clinical + heart-rate summaries | 10 | 0.8155 | 73.74% |
| **Combined model** | **25** | **0.8572** | **77.68%** |

The complete group contains additional demographic/history features, so this is not a strict two-way additive comparison. [Full methodology and limitations →](docs/MODEL_CARD.md)

## 🚀 Quick start

Use **Python 3.12**. Run the following from the folder containing `app.py`. To get a fresh copy with Git, run

```sh
git clone https://github.com/aditya-madhu/cardiolens.git
cd cardiolens
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS and Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Browse to `http://localhost:8501`. Windows users can double-click `start.bat`; macOS/Linux users can run `bash start.sh`. The first launch requires access to Python package downloads; no API keys are needed.

### Check the project

Stop Streamlit with `Ctrl+C` first. In PowerShell, replace `python` in both commands below with `.\.venv\Scripts\python.exe` to use the same environment.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The project includes **55 automated tests** for schema, inference, model evaluation and Streamlit interaction. The original full suite passed on Python 3.12; a subsequent backend-only rerun passed **44 tests** in the current Python 3.13 environment (Streamlit was unavailable for the 11 UI tests). [Read verification details →](docs/VERIFICATION.md)

### Optional: capture actual screenshots

When the Streamlit app is running, install Playwright and its Chromium browser and run:

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/capture_screenshots.py --url http://localhost:8501
```

The script writes actual overview images to `docs/images/screenshots/`. Review the results before adding them to this README and committing them. Do not upload private user-entered health profiles.

## ☁️ Deploy to Streamlit Community Cloud

1. Create an empty public GitHub repository and push the **complete project**, including `data/` and `artifacts/`.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, and select the repository's `main` branch.
3. Set the main file path to **`app.py`**, configure **Python 3.12**, and deploy.
4. Check each workspace, run a synthetic example prediction, test the chart filters, and inspect the Streamlit logs.
5. After verification, update the deployed URL if needed and add genuine screenshots to this README.

**Live demo:** [Launch CardioLens on Streamlit Community Cloud](https://cardiolens-health.streamlit.app/). The deployment URL has been provided by the project owner; runtime verification is not recorded here. See the [step-by-step publishing guide](docs/DEPLOYMENT.md).

## 🗂️ Repository layout

```text
cardiolens/
├── app.py                    # Six Streamlit workspaces
├── cardiolens/               # Input schema, inference and UI components
├── artifacts/                # Frozen models, predictions and evaluation reports
├── data/                     # Bundled compressed synthetic dataset
├── docs/
│   ├── images/               # Evaluation figure and architecture diagram
│   ├── DATASET.md            # Data provenance and dictionary
│   ├── MODEL_CARD.md         # Intended use, methods and limitations
│   ├── VERIFICATION.md       # Validation and testing record
│   └── DEPLOYMENT.md         # GitHub/Streamlit deployment guide
├── scripts/                  # Training, evaluation figures and screenshot capture
├── tests/                    # Automated regression tests
├── requirements.txt
└── .github/workflows/ci.yml  # Automated tests when published
```

## 🔬 Reproduce the experiment

The saved artifacts load at startup, so visitors never need to retrain. To regenerate locally:

```bash
python scripts/train.py
```

The reproducible split is **70,000 train / 10,000 validation / 10,000 calibration / 10,000 test**, with no overlapping rows. Model performance is evaluated only on the synthetic labels. Serialized model files should only be loaded from trusted sources.

## ⚕️ Important limitations

- **Synthetic dataset:** The target label is generated, not a verified clinical outcome. The scores cannot establish medical accuracy.
- **Not a diagnostic or risk tool:** A displayed probability is an estimate of dataset label `1`, not a clinical diagnosis or 10-year cardiovascular risk.
- **Prediction explanations:** SHAP shows how the *base model* uses inputs; calibration maps that score separately. SHAP contributions do not prove clinical causality.
- **No external validation:** No independent real-patient cohort, prospective follow-up or clinical deployment has been evaluated.
- **Data download:** Filtered downloads contain synthetic records; avoid uploading personal health information to a public app.

## 📖 Documentation, credits and license

- [Dataset provenance and data dictionary](docs/DATASET.md)
- [Model card and evaluation methodology](docs/MODEL_CARD.md)
- [Verification record](docs/VERIFICATION.md)
- [GitHub and Streamlit deployment instructions](docs/DEPLOYMENT.md)
- [Original synthetic dataset repository](https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026)
- [Streamlit documentation](https://docs.streamlit.io/)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [SHAP documentation](https://shap.readthedocs.io/)

CardioLens original code is released under the [MIT License](LICENSE). The dataset is credited separately in [DATASET.md](docs/DATASET.md).

---

<div align="center">
<sub>CardioLens · Better questions about data, clearer explanations of models · Educational use only</sub>
</div>
