"""Exercise the actual serialized model, calibration, and grouped explanations."""

import math

import numpy as np
import pytest
from scipy.special import expit

from cardiolens.ml import explain_record, predict_record
from cardiolens.schema import ALL_FEATURES, DEFAULT_RECORD, FEATURE_SETS


@pytest.mark.parametrize("model_key", ["selected", "logistic", "random_forest", "gradient_boosting", "lifestyle", "clinical", "combined"])
def test_each_shipped_model_returns_valid_probabilities(model_key):
    result = predict_record(dict(DEFAULT_RECORD), model_key=model_key)
    assert np.isfinite(result["probability"])
    assert np.isfinite(result["raw_probability"])
    assert 0 <= result["probability"] <= 1
    assert 0 <= result["raw_probability"] <= 1
    assert result["predicted_label"] == int(result["probability"] >= 0.5)


def test_input_dictionary_order_does_not_change_prediction():
    normal = predict_record(dict(DEFAULT_RECORD))
    reordered = predict_record(dict(reversed(list(DEFAULT_RECORD.items()))))
    assert normal["probability"] == pytest.approx(reordered["probability"], abs=1e-12)


def test_threshold_changes_decision_without_changing_probability():
    at_zero = predict_record(dict(DEFAULT_RECORD), threshold=0)
    at_one = predict_record(dict(DEFAULT_RECORD), threshold=1)
    assert at_zero["probability"] == at_one["probability"]
    assert at_zero["predicted_label"] == 1
    assert at_one["predicted_label"] == int(at_one["probability"] == 1)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, math.nan, math.inf, "0.5", True])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        predict_record(dict(DEFAULT_RECORD), threshold=threshold)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        predict_record(dict(DEFAULT_RECORD), model_key="not-a-model")


def test_subset_model_accepts_its_required_inputs_without_inventing_the_rest():
    fields = FEATURE_SETS["lifestyle"]
    partial = {field: DEFAULT_RECORD[field] for field in fields}
    assert predict_record(partial, model_key="lifestyle")["probability"] == pytest.approx(
        predict_record(dict(DEFAULT_RECORD), model_key="lifestyle")["probability"]
    )
    with pytest.raises(ValueError, match="Missing"):
        predict_record(partial, model_key="selected")


@pytest.mark.parametrize("example_index", [0, 1])
def test_shap_reconstructs_the_base_model_in_its_reported_space(report, example_index):
    record = report["examples"][example_index]["record"]
    explanation = explain_record(record)
    prediction = predict_record(record)
    contributions = explanation["contributions"]
    assert {item["feature"] for item in contributions} == set(ALL_FEATURES)
    total = sum(item["contribution"] for item in contributions)
    assert explanation["sum_contributions"] == pytest.approx(total)
    reconstructed = explanation["base_value"] + total
    assert reconstructed == pytest.approx(explanation["prediction_value"])
    if explanation["output_space"] == "base-model log-odds":
        reconstructed_probability = expit(reconstructed)
    else:
        assert explanation["output_space"] == "base-model probability"
        reconstructed_probability = reconstructed
    assert reconstructed_probability == pytest.approx(prediction["raw_probability"], abs=2e-5)
    assert explanation["calibrated_probability"] == pytest.approx(prediction["probability"])

