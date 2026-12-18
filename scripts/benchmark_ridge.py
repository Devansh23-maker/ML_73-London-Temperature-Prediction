# ============================================================
# THERMOCAST V2 - RIDGE HISTORICAL BENCHMARK
# ============================================================

from pathlib import Path
import numpy as np

from thermocast.data import (
    load_snapshot,
    feature_frame,
    TRAIN_END,
    BENCHMARK_END
)

from thermocast.predict import load_run
from thermocast.evaluation import evaluate_period


# 1. Load previously trained Ridge model

run_dir = Path("artifacts/advanced_gb_v2")

bundle, lock = load_run(run_dir)

assert lock["model"] == "Ridge alpha=100.0"
assert lock["parameters"]["alpha"] == 100.0
assert lock["benchmark_used_for_selection"] is False
assert lock["development_end"] == "2022-12-31"

print("PASS: Locked Ridge model verified.")


# 2. Load and verify original dataset

history, fingerprint = load_snapshot(
    "data/london_temperature.csv"
)

assert fingerprint == lock["dataset_sha256"]

print("PASS: Dataset fingerprint verified.")


# 3. Generate historical features

frame = feature_frame(history)


# 4. Select historical benchmark period

benchmark = frame.loc[
    (frame["date"] > TRAIN_END)
    & (frame["date"] <= BENCHMARK_END)
].copy()

assert len(benchmark) == 1096

print("Benchmark observations:", len(benchmark))
print("Start date:", benchmark["date"].min())
print("End date:", benchmark["date"].max())


# 5. Evaluate Ridge and both baselines

report, predictions = evaluate_period(
    benchmark,
    bundle["model"],
    bundle["name"]
)


# 6. Verify evaluation results

assert len(report) == 3
assert len(predictions) == 3288

assert np.isfinite(
    report[["MAE", "RMSE", "R2", "Improvement_Percent"]]
).all().all()

assert not predictions.duplicated(
    subset=["Model", "Date"]
).any()

print("PASS: Evaluation integrity verified.")


# 7. Protect previously saved results

report_path = run_dir / "historical_benchmark.csv"

prediction_path = run_dir / "benchmark_predictions.csv"

if report_path.exists() or prediction_path.exists():
    raise FileExistsError(
        "Benchmark results already exist."
    )


# 8. Save evaluation results

report.to_csv(report_path, index=False)

predictions.to_csv(
    prediction_path,
    index=False
)


# 9. Display final results

print("\n" + "=" * 60)
print("THERMOCAST V2 - HISTORICAL BENCHMARK")
print("=" * 60)

print(report.round(4).to_string(index=False))

print("\nPASS: Historical benchmark completed.")
print("PASS: Results saved successfully.")
print("PASS: No model retraining performed.")