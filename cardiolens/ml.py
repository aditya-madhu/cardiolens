"""Load frozen CardioLens artifacts and explain the selected base model.

No model is fitted by this module. Joblib artifacts are trusted files shipped
with this project; user-uploaded serialized models must never be loaded here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json
import math
from numbers import Real

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from cardiolens.schema import ALL_FEATURES, FEATURE_SETS, FEATURE_SPECS, validate_record

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
SCHEMA_VERSION = 1
MODEL_NAMES = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Histogram gradient boosting",
    "lifestyle": "Lifestyle + basic demographics",
    "clinical": "Clinical + heart-rate summaries",
    "combined": "All 25 inputs",
}


def load_dataset() -> pd.DataFrame:
    """Read the bundled synthetic dataset; callers may cache the returned frame."""
    return pd.read_csv(ROOT / "data" / "heart_disease.csv.gz")


@lru_cache(maxsize=1)
def load_report() -> dict:
    with (ARTIFACT_DIR / "report.json").open(encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("Unsupported report version. Use matching application and artifact files.")
    return report


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    bundle = joblib.load(ARTIFACT_DIR / "model_bundle.joblib")
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("Unsupported model bundle. Use matching application and artifact files.")
    return bundle


def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(ARTIFACT_DIR / "test_predictions.csv.gz")


def predict_record(record: dict, model_key: str = "selected", threshold: float = 0.5) -> dict:
    """Predict a dataset label for validated inputs using already-fitted models."""
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("The decision threshold must be a finite number between 0 and 1.")
    bundle = load_bundle()
    selected_key = bundle["selected_key"]
    if model_key == "selected":
        features = ALL_FEATURES
        raw_model = bundle["models"][selected_key]
        model = bundle["calibrated_model"]
        name = MODEL_NAMES[selected_key] + " · sigmoid calibrated"
        probability_type = "calibrated probability of the synthetic label"
    elif model_key in FEATURE_SETS:
        features = FEATURE_SETS[model_key]
        raw_key = selected_key if model_key == "combined" else model_key
        raw_model = bundle["models"][raw_key]
        model = bundle["subset_calibrated"][model_key]
        name = MODEL_NAMES[model_key] + " · sigmoid calibrated"
        probability_type = "calibrated probability of the synthetic label"
    elif model_key in ("logistic", "random_forest", "gradient_boosting"):
        features = ALL_FEATURES
        model = raw_model = bundle["models"][model_key]
        name = MODEL_NAMES[model_key]
        probability_type = "uncalibrated base-model probability of the synthetic label"
    else:
        raise ValueError("Unknown model selection.")
    clean = validate_record(record, features)
    frame = pd.DataFrame([clean], columns=features)
    with threadpool_limits(limits=2):
        probability = float(model.predict_proba(frame)[0, 1])
        raw_probability = float(raw_model.predict_proba(frame)[0, 1])
    if not np.isfinite([probability, raw_probability]).all():
        raise RuntimeError("The frozen model returned a non-finite probability.")
    return {
        "model_key": model_key,
        "model_name": name,
        "probability": probability,
        "raw_probability": raw_probability,
        "predicted_label": int(probability >= threshold),
        "threshold": float(threshold),
        "probability_type": probability_type,
    }


@lru_cache(maxsize=1)
def _explainer():
    import shap
    bundle = load_bundle()
    pipeline = bundle["models"][bundle["selected_key"]]
    classifier = pipeline.named_steps["classifier"]
    background = bundle["background"]
    if bundle["selected_key"] == "logistic":
        return shap.LinearExplainer(classifier, background)
    return shap.TreeExplainer(classifier, data=background, model_output="raw",
                              feature_perturbation="interventional")


def explain_record(record: dict) -> dict:
    """Grouped SHAP attribution in the base model's additive output space.

The independent sigmoid calibration is deliberately not presented as an
additive feature attribution. The two probabilities are returned explicitly.
"""
    clean = validate_record(record)
    bundle = load_bundle()
    selected_key = bundle["selected_key"]
    pipeline = bundle["models"][selected_key]
    frame = pd.DataFrame([clean], columns=ALL_FEATURES)
    transformed = pipeline.named_steps["preprocess"].transform(frame)
    with threadpool_limits(limits=2):
        explanation = _explainer()(transformed)
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:  # sklearn random forest: one probability output per class
        attribution = values[0, :, 1]
        base = float(base_values[0, 1])
    else:
        attribution = values[0]
        base = float(base_values.reshape(-1)[0])
    feature_map = bundle["transformed_feature_map"]
    contributions = []
    for feature in ALL_FEATURES:
        contribution = float(attribution[np.asarray(feature_map[feature], dtype=int)].sum())
        contributions.append({"feature": feature, "label": FEATURE_SPECS[feature]["label"],
                              "value": clean[feature], "contribution": contribution})
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    total = float(sum(item["contribution"] for item in contributions))
    prediction_value = base + total
    scores = predict_record(clean)
    is_probability = selected_key == "random_forest"
    explained_probability = prediction_value if is_probability else float(expit(prediction_value))
    if not np.isclose(explained_probability, scores["raw_probability"], atol=2e-5):
        raise RuntimeError("SHAP additivity verification failed for this model artifact.")
    output_space = "base-model probability" if is_probability else "base-model log-odds"
    return {
        "method": "SHAP",
        "model_key": selected_key,
        "output_space": output_space,
        "base_value": base,
        "base_probability": base if is_probability else float(expit(base)),
        "prediction_value": prediction_value,
        "sum_contributions": total,
        "contributions": contributions,
        "raw_probability": scores["raw_probability"],
        "calibrated_probability": scores["probability"],
        "explained_probability": explained_probability,
        "note": (f"SHAP explains the uncalibrated base model in {output_space}. "
                 "The final displayed probability applies a separately fitted sigmoid calibration. "
                 "These contributions explain model behavior, not medical causes or treatment effects."),
    }
