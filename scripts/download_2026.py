# ============================================================
# THERMOCAST V2 - 2026 DATA COLLECTION
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import requests
import numpy as np
import pandas as pd

from thermocast.data import (
    load_snapshot,
    validate_history
)


# ============================================================
# 1. DEFINE OUTPUT FILES
# ============================================================

output = Path("data/london_temperature_2026.csv")

metadata_path = Path(
    "data/london_temperature_2026_source.json"
)

if output.exists() or metadata_path.exists():

    raise FileExistsError(
        "2026 dataset or metadata already exists."
    )


# ============================================================
# 2. LOAD VERIFIED HISTORICAL SNAPSHOT
# ============================================================

historical, fingerprint = load_snapshot(
    "data/london_temperature.csv"
)

print("PASS: Original historical snapshot verified.")


# ============================================================
# 3. CONFIGURE OPEN-METEO API
# ============================================================

url = "https://archive-api.open-meteo.com/v1/archive"

params = {

    "latitude": 51.5072,

    "longitude": -0.1276,

    "start_date": "2025-12-01",

    "end_date": "2026-11-30",

    "daily": (
        "temperature_2m_mean,"
        "temperature_2m_min,"
        "temperature_2m_max"
    ),

    "timezone": "Europe/London",

    "temperature_unit": "celsius"
}


# ============================================================
# 4. DOWNLOAD DATA
# ============================================================

print("\nDownloading Open-Meteo historical data...")

response = requests.get(
    url,
    params=params,
    timeout=60
)

response.raise_for_status()

weather = response.json()

assert (
    weather["daily_units"]["temperature_2m_mean"]
    == "°C"
)

assert weather["timezone"] == "Europe/London"

print("PASS: API request successful.")


# ============================================================
# 5. PREPARE AND VALIDATE DATA
# ============================================================

downloaded = pd.DataFrame(
    weather["daily"]
)

downloaded.rename(

    columns={

        "time": "date",

        "temperature_2m_mean": "mean_temp",

        "temperature_2m_min": "min_temp",

        "temperature_2m_max": "max_temp"
    },

    inplace=True
)

downloaded = validate_history(downloaded)

expected_dates = pd.date_range(

    "2025-12-01",

    "2026-11-30",

    freq="D"
)

assert pd.DatetimeIndex(
    downloaded["date"]
).equals(expected_dates)

print("PASS: Downloaded data integrity verified.")


# ============================================================
# 6. COMPARE OVERLAPPING DECEMBER 2025 DATA
# ============================================================

original_overlap = historical.loc[

    historical["date"] >= "2025-12-01",

    ["date", "mean_temp"]
]

new_overlap = downloaded.loc[

    downloaded["date"] < "2026-01-01",

    ["date", "mean_temp"]
]

comparison = original_overlap.merge(

    new_overlap,

    on="date",

    suffixes=("_original", "_new"),

    validate="one_to_one"
)

assert len(comparison) == 31

difference = (

    comparison["mean_temp_original"]

    - comparison["mean_temp_new"]

).abs()

mismatches = int(

    (~np.isclose(
        difference,
        0,
        rtol=0,
        atol=1e-8
    )).sum()

)

print("\n" + "=" * 55)
print("HISTORICAL OVERLAP COMPARISON")
print("=" * 55)

print("Overlapping observations:", len(comparison))

print("Temperature mismatches:", mismatches)

print(
    "Mean absolute difference:",
    round(difference.mean(), 4)
)

print(
    "Maximum absolute difference:",
    round(difference.max(), 4)
)

if mismatches == 0:

    print("PASS: Overlapping values match.")

else:

    print(
        "NOTE: Historical archive values have changed."
    )

    print(
        "The original locked snapshot will remain unchanged."
    )


# ============================================================
# 7. EXTRACT 2026 EVALUATION DATA
# ============================================================

fresh = downloaded.loc[

    downloaded["date"] >= "2026-01-01"

].copy().reset_index(drop=True)

fresh = validate_history(fresh)

assert len(fresh) == 334

assert fresh["date"].min() == pd.Timestamp(
    "2026-01-01"
)

assert fresh["date"].max() == pd.Timestamp(
    "2026-11-30"
)

print("\nPASS: 2026 dataset verified.")


# ============================================================
# 8. SAVE DATASET AND PROVENANCE
# ============================================================

fresh.to_csv(
    output,
    index=False,
    mode="x"
)

fresh_sha256 = hashlib.sha256(

    output.read_bytes()

).hexdigest()

metadata = {

    "source": "Open-Meteo Historical Weather API",

    "request_url": response.url,

    "request_parameters": params,

    "downloaded_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "evaluation_start": "2026-01-01",

    "evaluation_end": "2026-11-30",

    "evaluation_rows": len(fresh),

    "dataset_sha256": fresh_sha256,

    "historical_dataset_sha256": fingerprint,

    "overlap_rows": len(comparison),

    "overlap_mismatches": mismatches,

    "overlap_mean_absolute_difference": float(
        difference.mean()
    ),

    "overlap_max_absolute_difference": float(
        difference.max()
    ),

    "prior_2026_exposure": "unverified",

    "evaluation_type": "retrospective",

    "raw_api_response": weather
}

with metadata_path.open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 9. DISPLAY FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("THERMOCAST V2 - 2026 DATASET")
print("=" * 55)

print("Start date:", fresh["date"].min())

print("End date:", fresh["date"].max())

print("Total observations:", len(fresh))

print("Dataset shape:", fresh.shape)

print("\nFirst five rows:")

print(
    fresh.head().to_string(index=False)
)

print("\nDataset SHA-256:")
print(fresh_sha256)

print("\nPASS: Dataset saved:", output)

print("PASS: Source metadata saved:", metadata_path)

print("PASS: Original historical snapshot unchanged.")

print("PASS: No model retraining performed.")