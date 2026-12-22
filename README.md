# ThermoCast V4.2 — London temperature forecasting

An end-to-end time-series ML application combining a reproducible historical benchmark, a Streamlit dashboard, a FastAPI prediction service and a separate prospective research pipeline.

**[Live Streamlit demo](https://thermocast-v2.streamlit.app/)** · [CI results](https://github.com/Devansh23-maker/ML_73-London-Temperature-Prediction/actions) · [Architecture](docs/architecture.md) · [V4 evaluation protocol](docs/v4-protocol.md) · [Operational guide](docs/v4.2-setup.md)

[Quick start](#quick-start) · [Verified results](#v2-model-performance) · [Research report](docs/v3.2-report.md) · [Prospective monitoring](#prospective-validation) · [Repository map](#project-structure) · [Limitations](#limitations)

## Verified results at a glance

| Measure | Result |
|---|---:|
| Locked V2 model | Ridge, α = 100 |
| Historical walk-forward MAE | 1.3785 °C |
| Historical MAE improvement over persistence | 4.08% |
| Historical mean fold R² | 0.8950 |
| V3.2 historical horizon-date forecast targets | 10,950 (3,650 per lead) |
| Automated tests | 110 passed, 1 dependency warning ([20 Dec 2026 CI](https://github.com/Devansh23-maker/ML_73-London-Temperature-Prediction/actions/runs/50619728539)) |

These are **historical evaluation results**, not live forecasting accuracy. The 2023–2025 and 2026 retrospective benchmarks are not independent, untouched tests. V3 is exploratory research and does not replace the locked V2 serving model.

## Quick start

Use Python 3.13 and a fresh virtual environment ([Windows/Linux setup](#local-installation)). From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Or run the API and dashboard together with `docker compose up --build`. See [API documentation](#api-reference), [training reproduction](#training-reproduction) and [automated testing](#automated-testing). The public Streamlit application uses direct inference; FastAPI is verified locally, not independently hosted. See [application screenshots](#application-preview).

## Prospective validation

**Operational snapshot — 20 December 2026:** PR [#15](https://github.com/Devansh23-maker/ML_73-London-Temperature-Prediction/pull/15) installed the schedule-only V4.2 collector on main. Collection remains gated by `V42_APPROVED`, source and storage checks, and the frozen issuance window. Both public seed reports match and contain zero cycles, issued forecasts and scored forecasts at this check. Successful scheduled acquisition and prospective accuracy remain unverified.

- **Schedule:** 12:15, 12:31 and 12:47 UTC (5:45, 6:01 and 6:17 PM IST), on standard GitHub-hosted runners. Three opportunities allow at most one committed daily cycle. The frozen window is 12:00–12:59 UTC; late or missed jobs are not backfilled. GitHub dispatch times are not guaranteed.
- **Storage:** [primary reports](https://github.com/Devansh23-maker/thermocast-results/tree/thermocast-v4-data) and [recovery copy](https://github.com/Devansh23-maker/thermocast-recovery/tree/thermocast-v4-data) hold signed aggregate reports and encrypted recovery records. The dashboard reads and verifies both copies; it never needs private keys or writer credentials.
- **Interpretation:** V4's 1-, 3- and 7-day horizons are observation-relative; actual issuance lead time is recorded separately. A completed yesterday cannot support a future one-day target today. The primary endpoint is seven-day paired MAE gain over persistence.
- **Costs:** no OpenAI service, paid server or always-on laptop is required by the design. Free-tier eligibility and provider conditions must continue to be checked; zero cost is not guaranteed.

The [operational guide](docs/v4.2-setup.md) explains maintenance, recovery and monitoring. The [installed workflow](.github/workflows/public-v4.yml) is separate from the [inert template](docs/workflows/public-v4.yml). Earlier V4.1 private storage and systemd designs are not concurrent writers.

Weather data by [Open-Meteo](https://open-meteo.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with ECMWF and Copernicus Climate Change Service inputs where applicable. ThermoCast derives features, forecasts and evaluation metrics. Data licensing and free-API eligibility are separate; see the [source review](docs/v4.1-source-review.md) for evidence and unresolved publication latency/revision questions.

## ThermoCast V3.2 · London temperature research

[Research report](docs/v3.2-report.md) · [Results](reports/v3.2/summary.csv) · [Architecture](docs/architecture.md) · [Limitations](#limitations)

**Ridge penalties below 0.001 gave no practical advantage over unregularized Linear Regression.** On 3,650 historical dates per lead, the two approaches differed by less than 0.00000003 °C in mean absolute error. The API and Forecast page still use locked V2 Ridge (α = 100).

| Lead | Persistence MAE (°C) | Linear Regression | Tiny Ridge | Full-grid Ridge |
|---:|---:|---:|---:|---:|
| 1 day | 1.4372 | 1.3652 | 1.3652 | 1.3655 |
| 3 days | 2.3581 | 2.0170 | 2.0170 | 2.0241 |
| 7 days | 2.8188 | 2.1871 | 2.1871 | 2.1961 |

Open **V3 research** for comparative charts, paired errors and coefficient ranges. To replay the nested study offline after [setup](#run-the-research-branch), run `python -m thermocast.regularization --dm --output artifacts/replay-v32`. The optional Diebold–Mariano tests do not affect model selection.

### Earlier research

**[V3.1 results and reproduction](docs/v3.1-report.md)** — On 3,650 historical targets, scaled Ridge reached 1.330°C MAE with lagged London minima and maxima and 1.258°C with additional Open-Meteo archive predictors. V2 scored 1.378°C. The historical improvement is sensitive to observation availability. Actual release timestamps remain unverified. The earlier V3.1 prospective template remains disabled; V4.2 is a separate cohort.

### Observation availability sensitivity

Evaluated 11 availability scenarios across the same 3,650 historical
targets using nested chronological validation.

| Weather lag | Temperature lag | Weather Ridge MAE (C) |
|---:|---:|---:|
| 1 day | 1 day | 1.2582 |
| 2 days | 1 day | 1.3590 |
| 3 days | 1 day | 1.3718 |
| 6 days | 1 day | 1.3693 |

Compact Ridge achieved 1.3652 C when previous-day temperature
observations were assumed available. The extra weather predictors
did not consistently improve performance at longer delays.

The availability scenarios are simulations, not verified historical
publication timestamps. V2 remains the serving model.

**V3.2 verification:** 55 automated tests passed locally,
including concurrent ledger writes, delayed feature alignment,
training-label boundaries and dashboard integration.

See the [availability research report](docs/availability-report.md)
and [experiment summaries](reports/v3.1/availability/).

Run `python -m thermocast.study` after installing the development requirements to reproduce the repository-only comparison. The dashboard reads [saved summaries](reports/v3.1/).

| V3 one-day development evaluation | MAE (°C) |
|---|---:|
| Training-only monthly climatology | 2.2928 |
| Yesterday's temperature | 1.4372 |
| V2 Ridge replay | 1.3785 |
| Nested Ridge selection | 1.3676 |

Each of five outer folds contains 730 daily targets. Nested selection beat persistence in five folds and V2 in two. The small pooled gain over V2 depends heavily on the earliest fold. No V3 model has been promoted. See the dated [prospective status](#prospective-validation) for V4.2.

### Run the research branch

From the repository root in a Python 3.13 virtual environment, install dependencies and open **V3 research** in the sidebar.

~~~bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
~~~

Regenerate the original V3 CSVs offline in order. These commands write only under `reports/v3`.

~~~bash
python -m thermocast.research
python -m thermocast.inference
python -m thermocast.horizons
~~~

The sections below document the preserved V2 application and its historical evidence. See the [V3 review](docs/v3-report.md) for the separate experiments and reproduction checks.

## V2 serving application

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B)](https://thermocast-v2.streamlit.app/)

**Live Application:** [ThermoCast V2](https://thermocast-v2.streamlit.app/)


### One-day-ahead temperature forecasting for London

An end-to-end machine learning application that forecasts London's
daily mean temperature using historical temperature observations,
calendar features and regularized regression.

ThermoCast V2 extends the original London Temperature Prediction
project with chronological model validation, baseline comparisons,
explainability, a prediction API and an interactive dashboard.

---

## Application Preview

### Temperature Forecast

One-day-ahead temperature prediction with historical observations and baseline comparisons.

![Temperature Forecast](docs/screenshots/dashboard.jpg)

### Model Evaluation

Comparison of eleven forecasting methods using five-fold walk-forward validation.

![Model Evaluation](docs/screenshots/evaluation.jpg)

### Feature Importance

Permutation feature importance calculated using development-period validation data.

![Feature Importance](docs/screenshots/explainability.jpg)

### 2026 Retrospective Evaluation

Evaluation of the locked Ridge model on 334 daily observations from January to November 2026, without retraining.

![2026 Retrospective Evaluation](docs/screenshots/retrospective_2026.jpg)

---

## V2 project highlights

| Metric | Result |
|---|---:|
| Historical daily observations | 5,844 |
| Additional 2026 observations | 334 |
| Total dataset observations | 6,178 |
| Engineered features | 16 |
| Forecast horizon | 1 day |
| Forecasting methods compared | 11 |
| Walk-forward validation folds | 5 |
| Selected model | Ridge Regression (alpha = 100) |
| Original V2 test suite | 21/21 passed locally (historical) |

---

## Problem Statement

Temperature forecasting is a time-series regression problem in which
observations are chronologically dependent.

Ordinary random train-test splitting can produce misleading results
when temporal dependencies are ignored.

This project evaluates forecasting models using expanding-window
validation and compares their performance against naive forecasting
baselines.

The prediction target is the next day's mean air temperature in
degrees Celsius, conditional on previous-day observations being
available.

---

## V2 model performance

| Evaluation period | MAE (°C) | RMSE (°C) | R² | Improvement over persistence |
|---|---:|---:|---:|---:|
| Five-fold walk-forward validation | 1.3785 | 1.7931 | 0.8950 | 4.08% |
| Historical benchmark (2023-2025) | 1.4238 | 1.8493 | 0.8892 | 7.37% |
| Additional retrospective evaluation (Jan-Nov 2026) | 1.5092 | 1.9219 | 0.9152 | 5.23% |

Development validation metrics are averages across five folds. R² depends on target variance. Compare models within the same dates and avoid ranking performance across years by R².

Historical and 2026 metrics are calculated across their respective
evaluation periods.

All reported results were reproduced locally using the fixed datasets
and the selected Ridge Regression configuration.

The selected model achieved lower MAE than persistence across all
three evaluation stages.

These results do not establish statistical significance or prospective
real-time forecasting performance.

---

## Dataset

Weather data is sourced from the
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).

| Parameter | Value |
|---|---|
| Location | London, United Kingdom |
| Latitude | 51.5072 |
| Longitude | -0.1276 |
| Timezone | Europe/London |
| Temperature unit | Celsius |
| Historical dataset | 2010-2025 |
| Additional evaluation data | January-November 2026 |

The dataset contains historical weather archive values and may not
represent direct measurements from an individual weather station.

### Evaluation Timeline

| Period | Purpose | Observations |
|---|---|---:|
| 2010 | Historical feature preparation | 365 |
| 2011-2022 | Model development and validation | 4,383 |
| 2023-2025 | Previously examined historical benchmark | 1,096 |
| Jan-Nov 2026 | Additional retrospective evaluation | 334 |

The original historical dataset is preserved through fingerprint
verification.

The additional 2026 dataset is stored separately with source metadata,
retrieval information and its own SHA-256 fingerprint.

### Historical Archive Consistency

A December 2025 overlap comparison was performed when downloading
the additional 2026 dataset.

| Check | Result |
|---|---:|
| Overlapping dates | 31 |
| Temperature mismatches | 21 |
| Mean absolute difference | 0.0677°C |
| Maximum absolute difference | 0.1°C |

The original historical dataset was preserved. Differences between
archive downloads are documented as an evaluation limitation.

---

## Feature Engineering

A total of 16 features are generated.

### Calendar Features

- Year
- Month
- Day
- Day of week
- Day of year

### Cyclical Seasonal Features

- Year sine
- Year cosine

### Lag Features

- lag_1
- lag_2
- lag_3
- lag_7
- lag_14
- lag_30
- lag_365

### Rolling Statistics

- Seven-day rolling mean
- Thirty-day rolling mean

All lag and rolling features use strictly earlier target values.

Rolling averages are shifted by one day before calculation to prevent
target leakage.

---

## Model Development

The following machine learning configurations were evaluated:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Ridge Regression, alpha = 1
- Ridge Regression, alpha = 10
- Ridge Regression, alpha = 100
- Gradient Boosting, maximum depth = 2
- Gradient Boosting, maximum depth = 3
- Gradient Boosting, maximum depth = 5

Two baseline forecasting methods were also evaluated:

- Persistence — previous day's temperature.
- Seasonal Naive — temperature from exactly 365 days earlier.

The seasonal-naive reference uses a fixed 365-day lag, which does not
always correspond to the same calendar date during leap years.

### Walk-Forward Validation

Five expanding-window folds were used exclusively within the
development period.

| Fold | Training observations | Validation observations |
|---|---:|---:|
| 1 | 733 | 730 |
| 2 | 1,463 | 730 |
| 3 | 2,193 | 730 |
| 4 | 2,923 | 730 |
| 5 | 3,653 | 730 |

Each model is fitted using earlier observations and evaluated on the
subsequent validation window.

Earlier observations within a validation window are available for
rolling one-day-ahead forecasts. This is not recursive multi-day
forecasting.

### Advanced Model Comparison

| Rank | Model | Mean MAE | Mean RMSE | Mean R² | MAE improvement |
|---:|---|---:|---:|---:|---:|
| 1 | Ridge alpha=100 | 1.3785 | 1.7931 | 0.8950 | 4.08% |
| 2 | Ridge alpha=10 | 1.3870 | 1.8012 | 0.8941 | 3.49% |
| 3 | Ridge alpha=1 | 1.3942 | 1.8092 | 0.8932 | 2.99% |
| 4 | Linear Regression | 1.4041 | 1.8208 | 0.8917 | 2.30% |
| 5 | Gradient Boosting depth=3 | 1.4367 | 1.8485 | 0.8882 | 0.03% |
| 6 | Persistence | 1.4372 | 1.9012 | 0.8818 | 0.00% |
| 7 | Random Forest | 1.4409 | 1.8573 | 0.8871 | -0.26% |
| 8 | Gradient Boosting depth=2 | 1.4637 | 1.8708 | 0.8851 | -1.85% |
| 9 | Gradient Boosting depth=5 | 1.4642 | 1.8891 | 0.8832 | -1.88% |
| 10 | Decision Tree | 1.8193 | 2.3007 | 0.8268 | -26.59% |
| 11 | Seasonal Naive | 3.1621 | 3.9897 | 0.4815 | -120.03% |

MAE and RMSE are measured in degrees Celsius.

Improvement is calculated relative to the persistence baseline.

### Model Selection

The final candidate is selected using minimum mean validation MAE,
subject to outperforming persistence overall and in at least three
of five validation folds.

If no ML candidate satisfies the acceptance rule, persistence is
retained as the forecasting method.

Ridge Regression with alpha = 100 was selected because it achieved:

- The lowest mean validation MAE.
- A fold-wise MAE standard deviation of 0.0598°C.
- Improvement over persistence in all five validation folds.
- Consistent configuration across subsequent evaluation stages.

Model parameters, feature order, dataset fingerprints and the fitted
model artifact are saved in the selected run directory,
`artifacts/ridge_v2/`.

The selection record provides application-level reproducibility and
integrity checks. It is not an independently timestamped audit trail.

---

## Historical Benchmark

The 2023-2025 period was previously examined in the original project.

It is therefore treated as a historical benchmark rather than an
untouched test set.

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge Regression | 1.4238 | 1.8493 | 0.8892 |
| Persistence | 1.5370 | 2.0009 | 0.8703 |
| Seasonal Naive | 3.1528 | 3.9729 | 0.4886 |

The selected model achieved a 7.37% reduction in MAE relative to
persistence across 1,096 daily observations.

---

## Additional 2026 Retrospective Evaluation

The locked model was evaluated over 334 daily observations from
1 January to 30 November 2026.

No model retraining or hyperparameter tuning was performed.

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge Regression | 1.5092 | 1.9219 | 0.9152 |
| Persistence | 1.5925 | 2.0089 | 0.9074 |
| Seasonal Naive | 3.2578 | 4.1367 | 0.6072 |

Ridge Regression achieved a 5.23% reduction in MAE relative to
persistence during this additional evaluation period.

Prior exposure to 2026 data is not fully established. Therefore, these
results are reported as additional retrospective evaluation.

The evaluation uses the original historical snapshot for lag history
and the separate 2026 archive dataset for subsequent observations.

---

## Model Explainability

Permutation Feature Importance is used to quantify model reliance
on individual input features.

Importance was calculated on each of the five development validation
folds using 20 permutations per feature per fold.

| Rank | Feature | Mean MAE Increase (°C) |
|---:|---|---:|
| 1 | lag_1 | 3.9893 |
| 2 | lag_2 | 0.2369 |
| 3 | rolling_mean_7 | 0.2322 |
| 4 | year_cos | 0.1344 |
| 5 | rolling_mean_30 | 0.1162 |

Previous-day temperature was the most influential feature.

Feature importance measures model reliance and does not establish
causation. Correlated features and shuffled temporal relationships
can influence individual importance estimates.

---

## V2 System Architecture

```mermaid
flowchart TD
    A[Historical weather data] --> B[Data integrity checks]
    B --> C[Causal feature engineering]
    C --> D[Walk-forward validation]
    D --> E[Model selection]
    E --> F[Locked Ridge model]
    F --> G[Retrospective evaluation reports]
    F --> H[FastAPI prediction service]
    G --> I[Streamlit dashboard]
    H --> I
```

---

## Application Features

### Forecast Dashboard

- One-day-ahead temperature prediction.
- Historical dataset or uploaded observation CSV.
- Persistence and seasonal-naive comparisons.
- Actual temperature and absolute error for historical dates.
- Interactive temperature history charts.

### Model Evaluation

- Ranked model comparison charts.
- Fold-wise validation performance.
- Historical benchmark results.
- Additional 2026 results.
- Actual versus predicted charts.
- Comparison across all three evaluation stages.

### Feature Importance

- Interactive feature ranking.
- Fold-wise importance visualization.
- Option to exclude the dominant feature.
- Interpretation and scientific limitations.

### Prediction API

- Model readiness endpoint.
- Model metadata endpoint.
- Temperature prediction endpoint.
- Historical input validation.
- Model artifact integrity verification.

---

## Technology Stack

| Layer | Tools |
|---|---|
| Programming | Python 3.13 |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Model serialization | Joblib |
| Explainability | Permutation Feature Importance |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Visualization | Altair |
| Testing | Pytest, HTTPX, Streamlit AppTest |
| Container configuration | Docker |
| CI and scheduled collection | GitHub Actions |
| Prospective persistence | SQLite, signed reports, encrypted Git checkpoints |

XGBoost, SHAP and MLflow are not required by the verified application.
Optional dependency configurations are maintained separately.

---

## Project Structure

Selected paths (documentation map, not a physical restructuring):

```text
ML_73-London-Temperature-Prediction/
├── frontend/          # dashboard, forecast client, research and prospective pages
├── backend/           # FastAPI endpoints and schemas
├── thermocast/        # data, training, prediction, research and validation
│   ├── pipeline.py
│   ├── regularization.py
│   ├── prospective.py
│   ├── ledger.py
│   ├── checkpoint.py
│   ├── public_store.py
│   └── public_monitor.py
├── scripts/           # benchmark, source and collection CLIs
│   ├── hosted_v4.py
│   └── public_v4.py
├── data/              # historical snapshots
├── artifacts/         # locked Ridge run and retrospective results
├── reports/           # historical V3, V3.1 and V3.2 research CSVs
├── tests/             # correctness, integration and automation tests
├── docs/              # research, operations, architecture, screenshots
│   └── workflows/     # inert templates and frozen manifest
├── legacy/            # original project archive
├── .github/workflows/ # CI, readiness and schedule-only collection
├── .streamlit/
├── app.py
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── requirements-hosted.txt
└── README.md
```

See [architecture documentation](docs/architecture.md) for the separate V2 serving, historical research and V4.2 prospective paths. The code repository contains no live ledger or private credentials.

---

## Local Installation

Python 3.13 is recommended for the verified dependency configuration.

Create a virtual environment from the project root.

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.13 -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt
```

The application uses the existing fitted model and evaluation
artifacts. Retraining is not required when they are present.

Only load trusted model artifacts.

---

## Running the Application

### Start FastAPI

In PowerShell:

```powershell
$env:THERMOCAST_RUN = "artifacts/ridge_v2"

.\.venv\Scripts\python.exe -m uvicorn backend.api:app --port 8000
```

Open:

- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### Start Streamlit

Open another PowerShell terminal in the project root.

```powershell
$env:THERMOCAST_RUN = "artifacts/ridge_v2"

$env:THERMOCAST_API_URL = "http://127.0.0.1:8000"

.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501 or the address displayed in the terminal.

The dashboard can also operate in local inference mode when
THERMOCAST_API_URL is unset.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Model readiness and service status |
| GET | /model | Selected model metadata |
| POST | /predict | One-day-ahead temperature prediction |

### Example Prediction Request

Start FastAPI before running the example.

```python
import pandas as pd
import requests

history = pd.read_csv(
    "data/london_temperature.csv"
).tail(365)

payload = {
    "forecast_date": "2026-01-01",
    "history": history[
        ["date", "mean_temp"]
    ].to_dict("records")
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload,
    timeout=30
)

response.raise_for_status()

print(response.json())
```

The API requires at least 365 consecutive daily observations ending
on the day before the requested forecast date.

---

## ML Training Pipeline

The dedicated pipeline orchestrates:

1. Dataset integrity verification.
2. Temporal feature engineering.
3. Five-fold walk-forward validation.
4. Baseline comparison and model selection.
5. Selected model fitting and artifact generation.
6. Optional historical benchmark evaluation.
7. Model artifact and dataset fingerprint verification.

The original training entry point remains backward compatible.

Local reproduction matched the original validation and historical
benchmark metrics within numerical tolerance, retaining Ridge
Regression with alpha=100.

See [Architecture](docs/architecture.md) for workflow diagrams.

---

## Training Reproduction

To reproduce advanced model selection in a new run directory:

```powershell
.\.venv\Scripts\python.exe -m thermocast.pipeline --advanced --no-benchmark --output artifacts/reproduction
```

Use an empty output directory for every new training run.

Preserve the published selected model and its original evaluation
artifacts.

The benchmark and explainability scripts associated with the original
selected run use its documented artifact paths and refuse to overwrite
existing results.

---

## Automated Testing

The latest verified V4.2 baseline CI run on 20 December 2026 passed 110 tests (one dependency deprecation warning), offline hosted model fingerprint checks, and Docker build/artifact verification. The V2 test count below is retained as historical evidence.

Install development dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Verified Test Coverage

- Feature engineering correctness.
- Temporal leakage prevention.
- Training and inference feature parity.
- Missing observation rejection.
- Duplicate and future observation rejection.
- Dataset fingerprint verification.
- Chronological fold boundaries.
- Historical benchmark exclusion.
- Model selection fallback.
- Training artifact and forecast generation.
- API functionality.
- Tampered model detection.
- Complete training pipeline execution.
- Pipeline-to-inference integration.
- Pipeline rejection of invalid datasets.
- Pipeline output overwrite prevention.
- Dashboard forecast in local inference mode.
- Frontend-to-backend prediction integration.
- Model Evaluation, Feature Importance and Methodology rendering.

Original V2 local test result

```text
21 passed, 1 warning
```

The warning concerns a dependency deprecation in the test client.

The complete dashboard, including its 2026 evaluation section,
was also checked through local browser interaction.

---

## Docker Configuration

Build the application image:

```bash
docker build -t thermocast:v2 .
```

Start the API container:

```bash
docker run --rm -p 127.0.0.1:8000:8000 thermocast:v2
```

Alternatively, start the Streamlit dashboard in local inference mode:

```bash
docker run --rm -p 127.0.0.1:8501:8501 thermocast:v2 python -m streamlit run app.py --server.address=0.0.0.0
```

### Docker Compose

`compose.yaml` starts the API and the dashboard together. The dashboard
waits until the API health check passes, then calls it at
`http://api:8000`.

```bash
docker compose up --build
```

- API: http://127.0.0.1:8000/docs
- Dashboard: http://127.0.0.1:8501

To reproduce training into `artifacts/reproduction`, run the optional
training profile:

```bash
docker compose --profile training run --rm train
```

The container configuration includes pinned application dependencies,
the selected Ridge model, historical dataset and evaluation reports.

Docker image build and artifact verification passed for the original V2 release. See GitHub Actions for the latest revision status.

---

## Continuous Integration

A GitHub Actions workflow is configured to perform:

- Python 3.13 setup.
- Dependency installation.
- Dependency compatibility verification.
- Python syntax verification.
- Automated regression testing.
- Docker image build.
- Container model and dataset integrity verification.

See GitHub Actions for current automated test, Docker build and container artifact verification results.

---

## Limitations

- V3.2 revisits development dates used in earlier feature searches. Its results are exploratory. Small differences between near-zero penalties and OLS are sensitive to numerical precision.
- Multi-day errors overlap. The paired tests allow serial correlation but p-values are unadjusted across models and leads.

- The model requires complete previous-day temperature observations.
- Open-Meteo archive publication latency has not been verified.
- Historical archive values may change across downloads.
- The 2023-2025 benchmark was previously examined.
- Prior exposure to 2026 data is uncertain.
- Permutation importance does not establish causation.
- V3 block tests describe development errors. Repeated exploration, seasonal dependence and shared training histories limit inference.
- Intervals are empirically calibrated. Dependence and drift can change coverage.
- The additional archive is used for historical research only. Public licensing documentation was reviewed, but historical release timestamps remain unverified.
- V3 direct forecasts assume complete observations through the stated origin. A one-day data lead may already be underway at issuance.
- Forecasts do not include future atmospheric predictions.
- Independent prospective performance assessment remains pending; no superiority claim is made.
- The Streamlit dashboard is publicly deployed using direct model inference.
- FastAPI is locally tested but is not independently deployed.
- V4.2 prospective monitoring is implemented; first successful scheduled acquisition, scored outcomes and ongoing operational reliability are not yet verified.

This application is a research and educational demonstration.

It should not be used as a substitute for operational weather
forecasts or public weather warnings.

---

## Data Attribution

Weather data is provided by [Open-Meteo](https://open-meteo.com/).

The V2 record identifies the historical data licence as
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Source values were converted to tabular CSV format, validated,
and transformed into lagged temperature and calendar features.

For additional information, see:

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Open-Meteo Licence Information](https://open-meteo.com/en/license)
- [Open-Meteo Terms of Use](https://open-meteo.com/en/terms)

The data licence is separate from the licence of this project's
source code.

---

## Author

**Devansh Sharma**

Machine Learning and Data Science Project

[GitHub Profile](https://github.com/Devansh23-maker)

[Original London Temperature Prediction Project](https://github.com/Devansh23-maker/ML_73-London-Temperature-Prediction)

