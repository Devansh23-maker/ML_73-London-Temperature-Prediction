from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from thermocast.data import load_snapshot
from thermocast.pipeline import run_pipeline
from thermocast.predict import load_run, forecast


DATA = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "london_temperature.csv"
)


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("pipeline")

    lock, summary = run_pipeline(
        DATA,
        output,
        templates={"Linear Regression": LinearRegression()},
        benchmark=False
    )

    return output, lock, summary


def test_complete_pipeline(pipeline_run):
    output, lock, summary = pipeline_run

    required = [
        "model.joblib",
        "selection.json",
        "fold_metrics.csv",
        "validation_summary.csv",
        "validation_predictions.csv",
        "folds.csv",
        "fold_improvement.csv"
    ]

    for name in required:
        assert (output / name).is_file()

    assert lock["folds"] == 5
    assert lock["benchmark_used_for_selection"] is False
    assert not summary.empty
    assert not (output / "historical_benchmark.csv").exists()


def test_pipeline_inference_integration(pipeline_run):
    output, lock, _ = pipeline_run

    history, fingerprint = load_snapshot(DATA)
    bundle, verified = load_run(output)

    assert fingerprint == verified["dataset_sha256"]
    assert bundle["name"] == lock["model"]

    target = history.date.iloc[-1] + pd.Timedelta(days=1)

    result = forecast(
        bundle,
        history,
        str(target.date())
    )

    assert np.isfinite(result["temperature_c"])
    assert result["forecast_horizon_days"] == 1
    assert result["persistence_c"] == history.mean_temp.iloc[-1]


def test_pipeline_rejects_invalid_dataset(tmp_path):
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("date,mean_temp\n2020-01-01,12\n")

    output = tmp_path / "run"

    with pytest.raises(ValueError, match="fingerprint"):
        run_pipeline(invalid, output)

    assert not output.exists()


def test_pipeline_prevents_overwrite(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()

    marker = output / "protected.txt"
    marker.write_text("preserve existing run")

    with pytest.raises(ValueError, match="empty"):
        run_pipeline(DATA, output)

    assert marker.read_text() == "preserve existing run"
    assert list(output.iterdir()) == [marker]
