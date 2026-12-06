#!/usr/bin/env python3
"""Rebuild the frozen educational CardioLens model artifacts reproducibly.

Selection uses validation ROC-AUC. Calibration uses its own partition. Test
labels are used only after every fitted pipeline and calibration is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from cardiolens.ml import MODEL_NAMES, SCHEMA_VERSION
from cardiolens.schema import (ALL_FEATURES, CLINICAL_FEATURES, FEATURE_SETS, FEATURE_SET_LABELS,
                              FEATURE_SPECS, LIFESTYLE_FEATURES, TARGET, validate_record)

SEED = 42


def pipeline_for(key, features):
    categorical = [column for column in features if FEATURE_SPECS[column]["kind"] == "category"]
    numeric = [column for column in features if column not in categorical]
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler() if key == "logistic" else "passthrough", numeric),
        ("categorical", OneHotEncoder(handle_unknown="error", sparse_output=False), categorical),
    ], remainder="drop", verbose_feature_names_out=True)
    classifiers = {
        "logistic": LogisticRegression(max_iter=700, C=1.0, solver="lbfgs", random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=20,
                                                  max_features="sqrt", n_jobs=2, random_state=SEED),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=15,
                        learning_rate=.08, l2_regularization=1.0, min_samples_leaf=40,
                        early_stopping=False, random_state=SEED),
    }
    return Pipeline([("preprocess", preprocess), ("classifier", classifiers[key])])


def metric_dict(y, probability, threshold=.5):
    y = np.asarray(y)
    probability = np.asarray(probability)
    prediction = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "n": int(len(y)), "positive_rate": float(y.mean()), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, probability)),
        "confusion_matrix": matrix.tolist(),
    }


def curve_dict(y, probability):
    y, probability = np.asarray(y), np.asarray(probability)
    fpr, tpr, _ = roc_curve(y, probability)
    # Retain at most 160 points to keep the report and plotted traces compact.
    take = np.unique(np.rint(np.linspace(0, len(fpr) - 1, min(160, len(fpr)))).astype(int))
    bins = np.minimum((probability * 10).astype(int), 9)
    means, fractions, counts = [], [], []
    for bin_id in range(10):
        mask = bins == bin_id
        if not mask.any():
            continue
        means.append(float(probability[mask].mean()))
        fractions.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))
    return {"roc": {"fpr": fpr[take].tolist(), "tpr": tpr[take].tolist()},
            "calibration": {"mean_predicted": means, "observed_fraction": fractions, "count": counts}}


def feature_map(preprocessor):
    mapping = {feature: [] for feature in ALL_FEATURES}
    numeric = preprocessor.transformers_[0][2]
    categorical = preprocessor.transformers_[1][2]
    position = 0
    for feature in numeric:
        mapping[feature] = [position]
        position += 1
    encoder = preprocessor.named_transformers_["categorical"]
    for feature, categories in zip(categorical, encoder.categories_):
        mapping[feature] = list(range(position, position + len(categories)))
        position += len(categories)
    return mapping


def _to_json(value):
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.floating): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "heart_disease.csv.gz")
    args = parser.parse_args()
    artifact_dir, data_dir = ROOT / "artifacts", ROOT / "data"
    artifact_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    df = pd.read_csv(args.data)
    if set(df.columns) != set(ALL_FEATURES + [TARGET]):
        raise ValueError("Dataset schema differs from the documented 25 inputs plus target.")
    df = df[ALL_FEATURES + [TARGET]]
    if df.isna().any().any() or not set(df[TARGET].unique()) == {0, 1}:
        raise ValueError("The dataset must have complete inputs and a binary 0/1 target.")
    # Validate all numeric bounds/types and categories, not just the displayed examples.
    for feature, spec in FEATURE_SPECS.items():
        column = df[feature]
        if spec["kind"] == "category":
            if not column.isin(spec["options"]).all():
                raise ValueError(f"Unknown category in {feature}")
        else:
            if not np.isfinite(column).all() or not column.between(spec["min"], spec["max"]).all():
                raise ValueError(f"Invalid value in {feature}")
            if spec["kind"] in ("integer", "binary") and not (column == column.astype(int)).all():
                raise ValueError(f"Non-integer value in {feature}")
    raw_bytes = args.data.read_bytes()
    if args.data.suffix == ".gz":
        import gzip
        raw_bytes = gzip.decompress(raw_bytes)
    source_hash = hashlib.sha256(raw_bytes).hexdigest()
    df.to_csv(data_dir / "heart_disease.csv.gz", index=False,
              compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    y = df[TARGET]
    indices = np.arange(len(df))
    train, holdout = train_test_split(indices, test_size=.3, stratify=y, random_state=SEED)
    validation, remainder = train_test_split(holdout, test_size=2/3,
                                             stratify=y.iloc[holdout], random_state=SEED + 1)
    calibration, test = train_test_split(remainder, test_size=.5,
                                         stratify=y.iloc[remainder], random_state=SEED + 2)
    partitions = {"train": train, "validation": validation, "calibration": calibration, "test": test}
    np.savez_compressed(artifact_dir / "split_indices.npz", **partitions)
    models, model_rows = {}, []
    for key in ("logistic", "random_forest", "gradient_boosting"):
        print(f"Training {MODEL_NAMES[key]} on {len(train):,} records…", flush=True)
        started = perf_counter()
        pipeline = pipeline_for(key, ALL_FEATURES)
        pipeline.fit(df.iloc[train][ALL_FEATURES], y.iloc[train])
        probability = pipeline.predict_proba(df.iloc[validation][ALL_FEATURES])[:, 1]
        validation_metrics = metric_dict(y.iloc[validation], probability)
        models[key] = pipeline
        model_rows.append({"key": key, "name": MODEL_NAMES[key],
                           "fit_seconds": round(perf_counter() - started, 3),
                           "validation_metrics": validation_metrics})
        print(f"  Validation ROC-AUC {validation_metrics['roc_auc']:.5f}", flush=True)
    selected_key = max(model_rows, key=lambda row: row["validation_metrics"]["roc_auc"])["key"]
    selected_pipeline = models[selected_key]
    print(f"Selected {selected_key} using validation ROC-AUC; test has not been evaluated.", flush=True)
    calibrated_model = CalibratedClassifierCV(FrozenEstimator(selected_pipeline), method="sigmoid")
    calibrated_model.fit(df.iloc[calibration][ALL_FEATURES], y.iloc[calibration])
    subset_calibrated = {"combined": calibrated_model}
    for key, features in (("lifestyle", LIFESTYLE_FEATURES), ("clinical", CLINICAL_FEATURES)):
        print(f"Training feature subset: {key} ({len(features)} inputs)…", flush=True)
        pipeline = pipeline_for(selected_key, features)
        pipeline.fit(df.iloc[train][features], y.iloc[train])
        models[key] = pipeline
        calibrated = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
        calibrated.fit(df.iloc[calibration][features], y.iloc[calibration])
        subset_calibrated[key] = calibrated
    print("All models and calibrations frozen. Evaluating the untouched test partition…", flush=True)
    test_frame = df.iloc[test]
    y_test = test_frame[TARGET].to_numpy()
    test_predictions = pd.DataFrame({"row_index": test, "actual": y_test})
    for row in model_rows:
        probability = models[row["key"]].predict_proba(test_frame[ALL_FEATURES])[:, 1]
        row["test_metrics"] = metric_dict(y_test, probability)
        row["curves"] = curve_dict(y_test, probability)
        test_predictions[row["key"]] = probability
    selected_probability = calibrated_model.predict_proba(test_frame[ALL_FEATURES])[:, 1]
    raw_probability = test_predictions[selected_key].to_numpy()
    test_predictions["selected_probability"] = selected_probability
    test_predictions["raw_probability"] = raw_probability
    test_predictions[["age", "sex", "income_level"]] = test_frame[["age", "sex", "income_level"]].reset_index(drop=True)
    feature_rows = []
    for key, features in FEATURE_SETS.items():
        probability = subset_calibrated[key].predict_proba(test_frame[features])[:, 1]
        feature_rows.append({"key": key, "label": FEATURE_SET_LABELS[key],
                             "model_family": MODEL_NAMES[selected_key], "features": features,
                             "n_features": len(features), "calibration_method": "sigmoid",
                             "test_metrics": metric_dict(y_test, probability),
                             "curves": curve_dict(y_test, probability)})
        test_predictions[f"{key}_probability"] = probability
    test_predictions.to_csv(artifact_dir / "test_predictions.csv.gz", index=False,
                           compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    # Importance is measured on validation records, not optimized on the test set.
    print("Measuring validation permutation importance…", flush=True)
    importance_indices = np.random.default_rng(SEED).choice(validation, size=min(2500, len(validation)), replace=False)
    importance = permutation_importance(selected_pipeline, df.iloc[importance_indices][ALL_FEATURES],
                    y.iloc[importance_indices], scoring="roc_auc", n_repeats=3,
                    random_state=SEED, n_jobs=1)
    importance_rows = sorted([{"feature": feature, "label": FEATURE_SPECS[feature]["label"],
                               "importance": float(importance.importances_mean[index]),
                               "std": float(importance.importances_std[index])}
                              for index, feature in enumerate(ALL_FEATURES)],
                             key=lambda row: row["importance"], reverse=True)
    subgroups = {}
    grouping = {"sex": test_frame.sex.to_numpy(), "income_level": test_frame.income_level.to_numpy(),
                "age_band": pd.cut(test_frame.age, bins=[28, 39, 49, 59, 69, 80],
                                   labels=["29–39", "40–49", "50–59", "60–69", "70–80"]).astype(str).to_numpy()}
    for field, values in grouping.items():
        rows = []
        for group in sorted(set(values)):
            mask = values == group
            metrics = metric_dict(y_test[mask], selected_probability[mask])
            rows.append({"group": group, **metrics})
        subgroups[field] = rows
    example_positions = np.rint(np.linspace(0, len(validation)-1, 6)).astype(int)
    examples = []
    for number, position in enumerate(example_positions, 1):
        row = df.iloc[validation[position]]
        record = validate_record(row[ALL_FEATURES].to_dict())
        examples.append({"id": f"example_{number}", "label": f"Example {number} · age {int(row.age)} · {row.sex.lower()}",
                         "record": record, "actual_label": int(row[TARGET])})
    background_indices = np.random.default_rng(SEED + 3).choice(train, size=100, replace=False)
    background = selected_pipeline.named_steps["preprocess"].transform(df.iloc[background_indices][ALL_FEATURES])
    bundle = {"schema_version": SCHEMA_VERSION, "selected_key": selected_key,
              "models": models, "calibrated_model": calibrated_model,
              "subset_calibrated": subset_calibrated,
              "background": background,
              "transformed_feature_map": feature_map(selected_pipeline.named_steps["preprocess"]),
              "feature_sets": FEATURE_SETS,
              "versions": {name: importlib.metadata.version(name) for name in
                           ["scikit-learn", "numpy", "pandas", "scipy", "joblib", "shap"]}}
    joblib.dump(bundle, artifact_dir / "model_bundle.joblib", compress=3)
    numeric = df.select_dtypes("number").drop(columns=[TARGET])
    selected_row = next(row for row in model_rows if row["key"] == selected_key)
    report = {
        "schema_version": SCHEMA_VERSION, "project": "CardioLens", "seed": SEED,
        "dataset": {
            "rows": len(df), "columns": len(df.columns), "feature_count": len(ALL_FEATURES),
            "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
            "age_min": int(df.age.min()), "age_max": int(df.age.max()),
            "target_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
            "target_rates": {str(k): float(v) for k, v in y.value_counts(normalize=True).sort_index().items()},
            "sha256": source_hash,
            "categories": {column: df[column].value_counts().to_dict() for column in df.select_dtypes("object")},
            "numeric_summary": numeric.describe().round(4).to_dict(),
            "source_url": "https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026",
            "source_git_blob_sha1": "3e85a8d3b525dc4ed0fbc6f9e9c43a1c843e2856",
            "provenance": "The uploaded CSV matches the public source Git blob byte-for-byte. The source describes generated features and a generated binary target. This is an educational synthetic-data project.",
        },
        "splits": {"seed": SEED, "method": "Stratified row split: 70% train, 10% model-selection validation, 10% probability calibration, 10% final test.",
                   "sizes": {key: len(value) for key, value in partitions.items()},
                   "index_artifact": "artifacts/split_indices.npz",
                   "class_counts": {key: {str(k): int(v) for k, v in y.iloc[index].value_counts().sort_index().items()}
                                    for key, index in partitions.items()}},
        "models": model_rows,
        "selected": {"key": selected_key, "name": MODEL_NAMES[selected_key],
                     "selection_rule": "Highest validation ROC-AUC among the three pre-specified candidate configurations. No test-based model or threshold tuning.",
                     "calibration_method": "Sigmoid / Platt calibration fitted only on the separate 10,000-row calibration partition; enabled by design before test evaluation.",
                     "validation_metrics": selected_row["validation_metrics"],
                     "raw_test_metrics": selected_row["test_metrics"],
                     "test_metrics": metric_dict(y_test, selected_probability),
                     "curves": curve_dict(y_test, selected_probability)},
        "feature_sets": feature_rows,
        "feature_set_note": "The same selected classifier family, hyperparameters, train/calibration/test rows, and calibration method are used in each feature-set experiment. The full model includes history and socioeconomic fields in addition to lifestyle and clinical inputs.",
        "feature_importance": importance_rows,
        "importance_method": "Permutation decrease in ROC-AUC on 2,500 validation records, three repeats; correlated features can share or mask importance.",
        "subgroups": subgroups,
        "subgroup_note": "Descriptive performance slices of the synthetic held-out test set, not a clinical fairness certification or a causal comparison.",
        "examples": examples, "versions": bundle["versions"],
        "limitations": [
            "Synthetic labels encode the data generator's assumptions; held-out results do not validate real-world diagnostic performance.",
            "No time horizon, follow-up outcomes, patient identifiers, raw ECG waveforms, or continuous wearable recordings are supplied.",
            "The app classifies an existing generated label; it does not estimate future heart-attack or 10-year risk.",
            "History and diagnostic fields need review before reusing this pipeline for another prediction task.",
            "SHAP describes the base model's behavior; calibration is separate and explanations do not establish causes or treatment effects.",
            "Dataset ranges are input support limits, not medical reference intervals. A record inside the ranges can still be unlike the training data.",
            "Only one random stratified holdout is evaluated; external and prospective validation are absent.",
        ],
    }
    (artifact_dir / "report.json").write_text(json.dumps(report, indent=2, default=_to_json, allow_nan=False), encoding="utf-8")
    manifest = {"schema_version": SCHEMA_VERSION,
                "files": {str(path.relative_to(ROOT)): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
                          for path in [artifact_dir / "model_bundle.joblib", artifact_dir / "report.json", artifact_dir / "split_indices.npz",
                                       artifact_dir / "test_predictions.csv.gz", data_dir / "heart_disease.csv.gz"]}}
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected_key, "test": report["selected"]["test_metrics"],
                      "feature_sets": {row["key"]: row["test_metrics"]["roc_auc"] for row in feature_rows},
                      "bundle_mb": (artifact_dir / "model_bundle.joblib").stat().st_size / 1_000_000}, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
