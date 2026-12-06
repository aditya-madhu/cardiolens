# Verification record

## Completed checks

Verified on 6 December 2026 with Python 3.12 and the project's pinned runtime packages.

```bash
python -m pytest -q
```

**Result: 55 tests passed in 11.03 seconds.** The tests use the shipped artifacts and do not retrain models.

| Area | Evidence checked |
| --- | --- |
| Input validation | Missing/unknown fields, unsupported categories, non-finite values, out-of-range numbers, non-integer flags, and invalid thresholds are rejected |
| Saved-model inference | All candidate and subset routes return finite probabilities; reordering named inputs does not change predictions |
| Split separation | All 100,000 rows appear exactly once across train, validation, calibration, and test |
| Selection | The saved selected candidate matches the maximum validation ROC-AUC |
| Evaluation | Saved test labels match original row indices; accuracy, ROC-AUC, Brier score, and confusion matrix independently recompute |
| Feature study | All subset comparisons use the same test rows and classifier family; reported ROC-AUC values recompute |
| Explanation | Grouped SHAP values reconstruct the base model's output in its declared score space for two saved examples |
| Artifact integrity | The manifest's byte counts and SHA-256 hashes match the bundled files |
| Server startup | The pinned Streamlit runtime starts successfully and its local health endpoint returns HTTP 200 with `ok` |
| App navigation | All six Streamlit workspaces render through `AppTest` without exceptions |
| Data exploration | Filtered previews match selected values; empty selections show a clear state; reset restores the full selection |
| Prediction interaction | Submitting an example uses the frozen model; explanation download appears; switching examples clears the old result; edited inputs and their result survive workspace navigation |
| Threshold interaction | The displayed confusion-matrix data matches an independently computed matrix after changing the threshold |

The host emitted one pytest-plugin deprecation warning and one CPU-core-detection fallback warning. Neither failed a test.

## Scope of verification

Streamlit `AppTest` exercises application logic and widgets; it does not replace visual browser testing. No browser screenshot, mobile viewport review, or public deployment validation was completed in this environment. The README's evaluation figure is a plot of measured artifact results, not an app screenshot.

The included GitHub Actions workflow runs the same suite when placed in a repository. A workflow file being included does not mean it has already run on GitHub.

This verification concerns software behavior and the internal synthetic-data experiment. It does not establish clinical validity or real-world diagnostic performance.


## Subsequent packaging review (6 December 2026)

A second environment with Python 3.13.5 independently reran the **44 backend tests**, all of which passed (`tests/test_schema.py`, `tests/test_inference.py`, `tests/test_evaluation.py`). The 11 Streamlit UI tests could not be rerun there because Streamlit was unavailable and package downloads were blocked by DNS/network restrictions. This does not supersede the recorded full-suite Python 3.12 pass above.

The architecture diagram in `docs/images/architecture.svg` is an explanatory graphic derived from the app's actual pipeline. No live Streamlit browser screenshot was captured in this second environment. The included `scripts/capture_screenshots.py` is provided for genuine future capture from a running app.

GitHub repository creation and Streamlit Community Cloud deployment remain unverified. Neither a live URL nor live site functionality should be assumed from the presence of deploy instructions.
