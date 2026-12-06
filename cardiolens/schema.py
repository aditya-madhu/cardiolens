"""Input schema shared by training, inference, and the Streamlit form.

Bounds are observed dataset bounds, not clinical reference intervals.
"""

from __future__ import annotations

import math
from numbers import Real

TARGET = "heart_disease"


def _number(label, kind, minimum, maximum, default, group, unit="", step=1, help=""):
    return dict(label=label, kind=kind, min=minimum, max=maximum, default=default,
                group=group, unit=unit, step=step,
                help=help or "Allowed range follows this dataset; it is not a clinical reference range.")


def _category(label, options, default, group, help=""):
    return dict(label=label, kind="category", options=options, default=default,
                group=group, unit="", help=help)


def _flag(label, group, help=""):
    return dict(label=label, kind="binary", options=[0, 1], default=0,
                group=group, unit="", min=0, max=1, step=1,
                help=help or "0 = absent; 1 = present in the synthetic record.")


FEATURE_SPECS = {
    "age": _number("Age", "integer", 29, 80, 53, "Demographics", "years"),
    "sex": _category("Recorded sex", ["Male", "Female"], "Female", "Demographics",
                     "The source contains only these two recorded categories."),
    "bmi": _number("Body mass index", "number", 15.0, 54.6, 28.0, "Demographics", "kg/m²", .1),
    "region": _category("Region", ["Northeast", "Southeast", "Midwest", "Southwest", "West"], "Northeast", "Demographics",
                        "US region categories named by the source; not a verified representative geographic sample."),
    "income_level": _category("Income category", ["Low", "Middle", "High"], "Middle", "Demographics",
                              "Relative source categories; currency and cutoffs are not specified."),
    "smoking_status": _category("Smoking status", ["Never", "Former", "Current"], "Never", "Lifestyle"),
    "alcohol_intake": _category("Alcohol category", ["Non-drinker", "Moderate", "Heavy"], "Non-drinker", "Lifestyle",
                                "Source categories; amounts are not defined here."),
    "physical_activity": _category("Physical activity", ["Sedentary", "Light", "Active", "Very Active"], "Active", "Lifestyle",
                                   "Source categories; exercise duration cutoffs are unspecified."),
    "diet_quality": _number("Diet quality score", "integer", 1, 10, 6, "Lifestyle", "1–10", help="Source: 1 = poor and 10 = excellent. The detailed questionnaire and scoring protocol are unspecified."),
    "sleep_hours": _number("Sleep duration", "number", 4.0, 10.0, 7.0, "Lifestyle", "hours", .1),
    "stress_level": _number("Stress score", "integer", 1, 10, 6, "Lifestyle", "1–10", help="Source ordinal score; questionnaire and scoring definition are not verified."),
    "diabetes": _flag("Diabetes flag", "Medical history"),
    "hypertension": _flag("Hypertension flag", "Medical history"),
    "family_history": _flag("Family history flag", "Medical history"),
    "previous_heart_event": _flag("Previous heart event", "Medical history",
                                 "A history input for the existing generated label. Its validity for a new prediction task depends on timing and target definition."),
    "resting_bp": _number("Resting systolic blood pressure", "integer", 80, 200, 141, "Clinical measurements", "mmHg", help="Source defines systolic resting blood pressure. No paired diastolic measurement is supplied."),
    "cholesterol": _number("Total cholesterol", "integer", 100, 400, 218, "Clinical measurements", "mg/dL", help="Source defines total cholesterol in mg/dL."),
    "fasting_blood_sugar": _flag("Fasting glucose flag", "Clinical measurements",
                                "Source: 1 = fasting blood glucose greater than 120 mg/dL; 0 = not greater. This is a flag, not a concentration input."),
    "max_heart_rate": _number("Maximum heart rate", "integer", 107, 202, 174, "Clinical measurements", "bpm", help="Source defines maximum heart rate during a stress test, in beats per minute."),
    "resting_ecg": _category("Resting ECG category", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"], "Normal", "Clinical measurements"),
    "exercise_angina": _flag("Exercise angina flag", "Clinical measurements"),
    "st_depression": _number("ST depression", "number", 0.0, 6.2, 1.1, "Clinical measurements", "source units", .1,
                             "Numeric source field; measurement protocol and unit are not independently verified."),
    "st_slope": _category("ST slope", ["Upsloping", "Flat", "Downsloping"], "Upsloping", "Clinical measurements"),
    "avg_resting_hr": _number("Average resting heart rate", "number", 40.0, 110.0, 70.0, "Heart-rate summaries", "bpm", .1),
    "hrv_score": _number("Heart-rate variability score", "number", 5.0, 100.0, 53.0, "Heart-rate summaries", "score", .1,
                        "Source composite score, higher indicating greater variability; not a standardized HRV measurement in milliseconds or a time series."),
}

FEATURE_GROUPS = {group: [name for name, spec in FEATURE_SPECS.items() if spec["group"] == group]
                  for group in dict.fromkeys(spec["group"] for spec in FEATURE_SPECS.values())}
LIFESTYLE_FEATURES = ["age", "sex", "bmi", "smoking_status", "alcohol_intake", "physical_activity",
                      "diet_quality", "sleep_hours", "stress_level"]
CLINICAL_FEATURES = ["resting_bp", "cholesterol", "fasting_blood_sugar", "max_heart_rate",
                     "resting_ecg", "exercise_angina", "st_depression", "st_slope",
                     "avg_resting_hr", "hrv_score"]
ALL_FEATURES = list(FEATURE_SPECS)
FEATURE_SETS = {"lifestyle": LIFESTYLE_FEATURES, "clinical": CLINICAL_FEATURES, "combined": ALL_FEATURES}
FEATURE_SET_LABELS = {"lifestyle": "Lifestyle + basic demographics", "clinical": "Clinical + heart-rate summaries", "combined": "All 25 inputs"}
DEFAULT_RECORD = {name: spec["default"] for name, spec in FEATURE_SPECS.items()}


def validate_record(record: dict, features=None) -> dict:
    """Validate a single profile and normalize its types; fail rather than invent inputs."""
    if not isinstance(record, dict):
        raise ValueError("A profile must be a dictionary of named inputs.")
    required = ALL_FEATURES if features is None else list(features)
    unknown = set(record) - set(ALL_FEATURES)
    if unknown:
        raise ValueError("Unknown input field(s): " + ", ".join(sorted(unknown)))
    missing = [name for name in required if name not in record]
    if missing:
        raise ValueError("Missing required input(s): " + ", ".join(missing))
    clean = {}
    for name in required:
        spec, value = FEATURE_SPECS[name], record[name]
        if spec["kind"] == "category":
            if not isinstance(value, str) or value not in spec["options"]:
                raise ValueError(f"{spec['label']} must be one of: {', '.join(spec['options'])}.")
            clean[name] = value
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{spec['label']} must be a finite number.")
        if value < spec["min"] or value > spec["max"]:
            raise ValueError(f"{spec['label']} must be within the observed dataset range {spec['min']}–{spec['max']}.")
        if spec["kind"] in ("integer", "binary"):
            if float(value) != int(value):
                raise ValueError(f"{spec['label']} must be a whole number.")
            clean[name] = int(value)
        else:
            clean[name] = float(value)
    return clean
