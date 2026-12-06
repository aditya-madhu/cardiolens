"""Exercise the Streamlit app without a browser or retraining the models."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix
from streamlit.testing.v1 import AppTest

from cardiolens.ml import predict_record

APP = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["Overview", "Data Explorer", "Prediction Studio", "Model Lab", "Feature Study", "About"]


def open_page(page):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception, [item.value for item in app.exception]
    if page != "Overview":
        app.radio(key="workspace").set_value(page).run()
    assert not app.exception, [item.value for item in app.exception]
    return app


@pytest.mark.parametrize("page", PAGES)
def test_each_workspace_renders_with_bundled_artifacts(page):
    app = open_page(page)
    assert app.radio(key="workspace").value == page


def test_explorer_empty_selection_and_reset(dataset):
    app = open_page("Data Explorer")
    app.multiselect(key="filter_sex").set_value([]).run()
    assert not app.exception
    assert any("No records match" in item.value for item in app.info)
    assert len(app.dataframe) == 0
    app.button(key="reset_empty_filters").click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 500
    assert any("100,000 of 100,000" in item.value for item in app.caption)


def test_explorer_preview_obeys_current_filters():
    app = open_page("Data Explorer")
    app.slider(key="filter_age").set_value((40, 45))
    app.multiselect(key="filter_sex").set_value(["Female"])
    app.multiselect(key="filter_smoking").set_value(["Never"])
    app.run()
    assert not app.exception
    rows = app.dataframe[0].value
    assert len(rows) > 0
    assert rows.age.between(40, 45).all()
    assert rows.sex.eq("Female").all()
    assert rows.smoking_status.eq("Never").all()
    assert any(item.proto.label == "Download filtered CSV" for item in app.get("download_button"))


def test_prediction_form_serves_model_and_clears_stale_result(report):
    app = open_page("Prediction Studio")
    submit = next(item for item in app.button if item.label == "Explain prediction")
    submit.click().run()
    assert not app.exception, [item.value for item in app.exception]
    actual = app.session_state["prediction_result"]
    expected = predict_record(report["examples"][0]["record"])
    assert actual["probability"] == pytest.approx(expected["probability"])
    assert any(item.proto.label == "Download this explanation" for item in app.get("download_button"))
    app.selectbox(key="example_profile").set_value(1).run()
    assert not app.exception
    assert "prediction_result" not in app.session_state


def test_submitted_inputs_and_result_survive_workspace_navigation(report):
    app = open_page("Prediction Studio")
    record = dict(report["examples"][0]["record"])
    record["age"] = 65 if record["age"] != 65 else 64
    app.number_input(key="input_age").set_value(record["age"])
    next(item for item in app.button if item.label == "Explain prediction").click().run()
    assert not app.exception
    expected = predict_record(record)
    assert app.session_state["prediction_result"]["probability"] == pytest.approx(expected["probability"])
    app.radio(key="workspace").set_value("Overview").run()
    app.radio(key="workspace").set_value("Prediction Studio").run()
    assert not app.exception
    assert app.number_input(key="input_age").value == record["age"]
    assert app.session_state["prediction_result"]["probability"] == pytest.approx(expected["probability"])


def _decode_plotly_array(value):
    if isinstance(value, list):
        return np.asarray(value)
    array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
    if value.get("shape"):
        shape = tuple(int(part.strip()) for part in value["shape"].split(","))
        array = array.reshape(shape)
    return array


def test_threshold_explorer_recalculates_confusion_matrix(predictions):
    app = open_page("Model Lab")
    app.slider(key="decision_threshold").set_value(0.3).run()
    assert not app.exception
    chart = next(item for item in app.get("plotly_chart") if item.key == "threshold_confusion")
    rendered = _decode_plotly_array(json.loads(chart.proto.spec)["data"][0]["z"])
    expected = confusion_matrix(predictions.actual, (predictions.selected_probability >= 0.3).astype(int), labels=[0, 1])
    np.testing.assert_array_equal(rendered, expected)

