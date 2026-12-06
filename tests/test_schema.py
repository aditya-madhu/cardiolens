"""Reject ambiguous or unsupported prediction inputs rather than inventing values."""

import math

import numpy as np
import pytest

from cardiolens.schema import ALL_FEATURES, DEFAULT_RECORD, validate_record


def test_valid_record_normalizes_numpy_scalars_and_column_order():
    record = dict(reversed(list(DEFAULT_RECORD.items())))
    record["age"] = np.int64(53)
    record["bmi"] = np.float64(28.0)
    clean = validate_record(record)
    assert list(clean) == ALL_FEATURES
    assert clean == DEFAULT_RECORD


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", 28),
        ("age", 81),
        ("age", 53.5),
        ("age", "53"),
        ("age", True),
        ("bmi", math.nan),
        ("bmi", math.inf),
        ("bmi", -math.inf),
        ("sleep_hours", None),
        ("fasting_blood_sugar", 120),
        ("diabetes", 0.5),
        ("sex", "Unknown"),
        ("resting_ecg", "normal"),
        ("smoking_status", ""),
    ],
)
def test_invalid_inputs_are_rejected(field, value):
    record = dict(DEFAULT_RECORD)
    record[field] = value
    with pytest.raises(ValueError):
        validate_record(record)


def test_missing_input_is_rejected():
    record = dict(DEFAULT_RECORD)
    del record["cholesterol"]
    with pytest.raises(ValueError, match="Missing"):
        validate_record(record)


def test_target_cannot_be_supplied_as_a_predictor():
    record = dict(DEFAULT_RECORD, heart_disease=1)
    with pytest.raises(ValueError, match="Unknown"):
        validate_record(record)


def test_non_record_payload_is_rejected():
    with pytest.raises(ValueError):
        validate_record(list(DEFAULT_RECORD.values()))

