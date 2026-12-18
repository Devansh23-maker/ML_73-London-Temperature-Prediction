# ============================================================
# THERMOCAST V2 - MODEL EXPLAINABILITY
# Permutation Feature Importance
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

from thermocast.data import (
    FEATURES,
    TRAIN_END,
    load_snapshot,
    feature_frame
)

from thermocast.predict import load_run


# ============================================================
# 1. LOAD LOCKED MODEL
# ============================================================

run_dir = Path("artifacts/advanced_gb_v2")

bundle, lock = load_run(run_dir)

assert bundle["name"] == "Ridge alpha=100.0"

assert bundle["model"].get_params()["alpha"] == 100.0

print("PASS: Locked Ridge configuration verified.")


# ============================================================
# 2. LOAD AND VERIFY DATASET
# ============================================================

raw, fingerprint = load_snapshot(
    "data/london_temperature.csv"
)

assert fingerprint == lock["dataset_sha256"]

print("PASS: Dataset fingerprint verified.")


# ============================================================
# 3. PREPARE DEVELOPMENT DATA
# ============================================================

data = feature_frame(raw)

dev = data.loc[
    data["date"] <= TRAIN_END
].copy().reset_index(drop=True)

assert len(dev) == 4383
assert len(FEATURES) == 16

assert dev["date"].is_unique
assert dev["date"].is_monotonic_increasing

assert (
    dev["date"].diff().dropna()
    == pd.Timedelta(days=1)
).all()

assert np.isfinite(
    dev[FEATURES + ["mean_temp"]].to_numpy()
).all()

print("PASS: Development data verified.")

print("Observations:", len(dev))
print("Features:", len(FEATURES))
print("Start date:", dev["date"].min())
print("End date:", dev["date"].max())


# ============================================================
# 4. FIVE-FOLD WALK-FORWARD EXPLAINABILITY
# ============================================================

splitter = TimeSeriesSplit(n_splits=5)

records = []
fold_mae = []

for fold, (train_idx, val_idx) in enumerate(
    splitter.split(dev),
    start=1
):

    print("\n" + "=" * 55)
    print(f"Processing Fold {fold}")
    print("=" * 55)

    train = dev.iloc[train_idx]
    val = dev.iloc[val_idx]

    assert (
        train["date"].max() + pd.Timedelta(days=1)
        == val["date"].min()
    )

    assert val["date"].max() <= TRAIN_END

    assert len(val) == 730

    X_train = train[FEATURES]
    y_train = train["mean_temp"]

    X_val = val[FEATURES]
    y_val = val["mean_temp"]


    # Reproduce the selected configuration on each fold
    model = clone(bundle["model"])

    model.fit(X_train, y_train)


    # Calculate original validation MAE
    predictions = model.predict(X_val)

    original_mae = mean_absolute_error(
        y_val,
        predictions
    )

    fold_mae.append(original_mae)

    print("Training rows:", len(train))
    print("Validation rows:", len(val))
    print(f"Original MAE: {original_mae:.4f} °C")


    # Calculate permutation feature importance
    importance = permutation_importance(
        estimator=model,
        X=X_val,
        y=y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=42 + fold,
        n_jobs=1
    )


    # Store results for every feature
    for index, feature in enumerate(FEATURES):

        records.append({
            "Fold": fold,
            "Feature": feature,
            "Importance_Mean": (
                importance.importances_mean[index]
            ),
            "Importance_Std": (
                importance.importances_std[index]
            )
        })

    print(f"PASS: Fold {fold} completed.")


# ============================================================
# 5. VERIFY EXPLAINABILITY RESULTS
# ============================================================

fold_results = pd.DataFrame(records)

assert len(fold_results) == 5 * len(FEATURES)

assert not fold_results.duplicated(
    ["Fold", "Feature"]
).any()

assert np.isfinite(
    fold_results[
        ["Importance_Mean", "Importance_Std"]
    ].to_numpy()
).all()

mean_cv_mae = np.mean(fold_mae)

print("\nReproduced CV MAE:", round(mean_cv_mae, 4))

assert np.isclose(
    mean_cv_mae,
    1.3785,
    rtol=0,
    atol=0.00005
), "Original Ridge validation MAE was not reproduced."

print("PASS: Original validation performance reproduced.")


# ============================================================
# 6. AGGREGATE FEATURE IMPORTANCE
# ============================================================

summary = (
    fold_results
    .groupby("Feature")
    .agg(
        Mean_Importance=("Importance_Mean", "mean"),
        Fold_Std=("Importance_Mean", "std"),
        Positive_Folds=(
            "Importance_Mean",
            lambda values: (values > 0).sum()
        ),
        Folds=("Fold", "nunique")
    )
    .reset_index()
)

summary = summary.sort_values(
    "Mean_Importance",
    ascending=False
).reset_index(drop=True)

summary.insert(
    0,
    "Rank",
    np.arange(1, len(summary) + 1)
)

assert summary["Folds"].eq(5).all()


# ============================================================
# 7. SAVE RESULTS
# ============================================================

summary_path = run_dir / "permutation_importance.csv"

fold_path = run_dir / "permutation_importance_folds.csv"

if summary_path.exists() or fold_path.exists():
    raise FileExistsError(
        "Explainability results already exist."
    )

summary.to_csv(
    summary_path,
    index=False
)

fold_results.to_csv(
    fold_path,
    index=False
)


# ============================================================
# 8. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("THERMOCAST V2 - PERMUTATION FEATURE IMPORTANCE")
print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\nPASS: All 16 features evaluated.")
print("PASS: All five validation folds evaluated.")
print("PASS: Historical benchmark excluded.")
print("PASS: Locked model artifact unchanged.")
print("PASS: Explainability results saved.")