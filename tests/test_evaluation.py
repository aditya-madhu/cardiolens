"""Audit the artifacts against source rows and independently recomputed metrics."""

import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def test_all_rows_appear_in_exactly_one_partition(dataset, report, splits):
    assert set(splits) == {"train", "validation", "calibration", "test"}
    assert {name: len(rows) for name, rows in splits.items()} == report["splits"]["sizes"]
    for name, rows in splits.items():
        assert len(np.unique(rows)) == len(rows), f"Repeated row within {name}"
    for left, right in combinations(splits, 2):
        assert len(np.intersect1d(splits[left], splits[right])) == 0, f"Overlap: {left}/{right}"
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(dataset)))


def test_reported_class_counts_match_partition_rows(dataset, report, splits):
    for name, rows in splits.items():
        actual = dataset.iloc[rows].heart_disease.value_counts().sort_index()
        assert {str(k): int(v) for k, v in actual.items()} == report["splits"]["class_counts"][name]


def test_selected_candidate_matches_validation_rule(report):
    winner = max(report["models"], key=lambda item: item["validation_metrics"]["roc_auc"])
    assert report["selected"]["key"] == winner["key"]
    assert report["selected"]["validation_metrics"] == winner["validation_metrics"]


def test_saved_prediction_labels_are_the_actual_test_records(dataset, predictions, splits):
    np.testing.assert_array_equal(predictions.row_index.to_numpy(), splits["test"])
    np.testing.assert_array_equal(predictions.actual.to_numpy(), dataset.iloc[splits["test"]].heart_disease.to_numpy())


def test_selected_test_metrics_recompute_from_saved_predictions(report, predictions):
    y = predictions.actual.to_numpy()
    probability = predictions.selected_probability.to_numpy()
    metrics = report["selected"]["test_metrics"]
    decision = (probability >= metrics["threshold"]).astype(int)
    assert metrics["n"] == len(y)
    assert metrics["accuracy"] == pytest.approx(accuracy_score(y, decision))
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y, probability))
    assert metrics["brier"] == pytest.approx(brier_score_loss(y, probability))
    assert metrics["confusion_matrix"] == confusion_matrix(y, decision, labels=[0, 1]).tolist()


def test_candidate_and_feature_study_auc_match_saved_predictions(report, predictions):
    y = predictions.actual.to_numpy()
    for candidate in report["models"]:
        assert candidate["test_metrics"]["roc_auc"] == pytest.approx(roc_auc_score(y, predictions[candidate["key"]]))
    for subset in report["feature_sets"]:
        assert subset["test_metrics"]["roc_auc"] == pytest.approx(roc_auc_score(y, predictions[f"{subset['key']}_probability"]))
        assert subset["test_metrics"]["n"] == len(y)
    assert len({subset["model_family"] for subset in report["feature_sets"]}) == 1


def test_artifact_integrity_matches_manifest():
    manifest = json.loads((ROOT / "artifacts" / "manifest.json").read_text())
    for relative_path, expected in manifest["files"].items():
        path = ROOT / relative_path
        assert path.stat().st_size == expected["bytes"], relative_path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"], relative_path

