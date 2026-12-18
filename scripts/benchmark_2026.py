# ============================================================
# THERMOCAST V2 - 2026 RETROSPECTIVE EVALUATION
# ============================================================

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from thermocast.data import (
    load_snapshot,
    validate_history,
    feature_frame,
    FEATURES,
    BENCHMARK_END
)

from thermocast.predict import load_run

from thermocast.evaluation import evaluate_period


# ============================================================
# 1. DEFINE INPUT AND OUTPUT PATHS
# ============================================================

run_dir = Path("artifacts/advanced_gb_v2")

output_dir = Path(
    "artifacts/retrospective_2026"
)

fresh_path = Path(
    "data/london_temperature_2026.csv"
)

metadata_path = Path(
    "data/london_temperature_2026_source.json"
)

if output_dir.exists() and any(output_dir.iterdir()):

    raise FileExistsError(
        "2026 evaluation results already exist."
    )


# ============================================================
# 2. VERIFY LOCKED MODEL
# ============================================================

bundle, lock = load_run(run_dir)

assert bundle["name"] == "Ridge alpha=100.0"

assert bundle["model"].get_params()["alpha"] == 100.0

assert pd.Timestamp(
    lock["development_end"]
) == pd.Timestamp("2022-12-31")

print("PASS: Locked Ridge model verified.")


# ============================================================
# 3. VERIFY HISTORICAL DATASET
# ============================================================

historical, fingerprint = load_snapshot(
    "data/london_temperature.csv"
)

assert fingerprint == lock["dataset_sha256"]

assert historical["date"].max() == BENCHMARK_END

print("PASS: Historical dataset verified.")


# ============================================================
# 4. VERIFY 2026 DATASET AND PROVENANCE
# ============================================================

with metadata_path.open(
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)

fresh_fingerprint = hashlib.sha256(

    fresh_path.read_bytes()

).hexdigest()

assert (
    fresh_fingerprint
    == metadata["dataset_sha256"]
)

assert (
    fingerprint
    == metadata["historical_dataset_sha256"]
)

fresh = validate_history(
    pd.read_csv(fresh_path)
)

assert len(fresh) == 334

assert fresh["date"].min() == pd.Timestamp(
    "2026-01-01"
)

assert fresh["date"].max() == pd.Timestamp(
    "2026-11-30"
)

print("PASS: 2026 dataset fingerprint verified.")

print("PASS: 2026 dataset boundaries verified.")


# ============================================================
# 5. BUILD CAUSAL FEATURES
# ============================================================

combined = pd.concat(

    [historical, fresh],

    ignore_index=True
)

combined = validate_history(combined)

assert len(combined) == 6178

model_data = feature_frame(combined)

evaluation_data = model_data.loc[

    model_data["date"] > BENCHMARK_END

].copy().reset_index(drop=True)

assert len(evaluation_data) == 334

assert len(FEATURES) == 16

assert pd.DatetimeIndex(
    evaluation_data["date"]
).equals(
    pd.DatetimeIndex(fresh["date"])
)

assert np.isfinite(

    evaluation_data[FEATURES].to_numpy()

).all()

print("PASS: All 16 causal features prepared.")

print("Evaluation observations:", len(evaluation_data))

print("Start date:", evaluation_data["date"].min())

print("End date:", evaluation_data["date"].max())


# ============================================================
# 6. EVALUATE LOCKED MODEL
# ============================================================

summary, predictions = evaluate_period(

    evaluation_data,

    bundle["model"],

    bundle["name"]
)

print("PASS: Model evaluation completed.")


# ============================================================
# 7. VERIFY EVALUATION INTEGRITY
# ============================================================

expected_models = {

    "Ridge alpha=100.0",

    "Persistence",

    "Seasonal Naive"
}

assert set(summary["Model"]) == expected_models

assert len(summary) == 3

assert len(predictions) == 334 * 3

assert not predictions.duplicated(
    ["Model", "Date"]
).any()

assert predictions.groupby(
    "Model"
).size().eq(334).all()

assert np.isfinite(

    summary[
        ["MAE", "RMSE", "R2", "Improvement_Percent"]
    ].to_numpy()

).all()

assert np.isfinite(

    predictions[
        ["Actual", "Predicted"]
    ].to_numpy()

).all()

print("PASS: Evaluation integrity verified.")


# ============================================================
# 8. SAVE EVALUATION RESULTS
# ============================================================

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

summary.to_csv(

    output_dir / "fresh_metrics.csv",

    index=False
)

predictions.to_csv(

    output_dir / "fresh_predictions.csv",

    index=False
)

record = {

    "model": bundle["name"],

    "model_sha256": lock["model_sha256"],

    "historical_dataset_sha256": fingerprint,

    "fresh_dataset_sha256": fresh_fingerprint,

    "development_end": "2022-12-31",

    "evaluation_start": "2026-01-01",

    "evaluation_end": "2026-11-30",

    "evaluation_rows": len(evaluation_data),

    "forecast_horizon_days": 1,

    "model_retrained": False,

    "prior_2026_exposure": "unverified",

    "evaluation_type": "additional_retrospective",

    "overlap_mismatches": metadata["overlap_mismatches"],

    "overlap_max_difference": metadata[
        "overlap_max_absolute_difference"
    ],

    "limitations": [

        "Prior exposure to 2026 data is unverified.",

        "Historical archive differences were detected.",

        "Lag history uses the original 2010-2025 snapshot.",

        "Evaluation assumes previous-day observations "
        "were available at forecast issuance.",

        "Real-time data availability is unverified.",

        "Do not tune the model using these results."
    ]
}

with (
    output_dir / "fresh_record.json"
).open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        record,
        file,
        indent=4
    )


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)

print("THERMOCAST V2 - 2026 RETROSPECTIVE EVALUATION")

print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\nTotal evaluation observations:", len(evaluation_data))

print("Total predictions:", len(predictions))

print("\nPASS: Evaluation results saved.")

print("PASS: Locked model configuration preserved.")

print("PASS: No model retraining performed.")

print("NOTE: Prior 2026 exposure remains unverified.")