# ThermoCast Architecture

## Training Workflow

The `thermocast/pipeline.py` module orchestrates the following workflow.

```mermaid
flowchart TD
    A[Historical Dataset] --> B[Data Validation]
    B --> C[Temporal Feature Engineering]
    C --> D[Walk-Forward Validation]
    D --> E[Model Selection]
    E --> F[Fit Selected Model]
    F --> G[Locked Model Artifact]
    G --> H[Optional Historical Evaluation]
    G --> I[Skip Historical Evaluation]
    H --> J[Artifact Verification]
    I --> J
    J --> K[Verified Training Run]
```

## Inference Workflow

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[Frontend Prediction Client]
    B --> C{API Configured?}
    C -->|Yes| D[FastAPI Backend]
    D --> E[Schema Validation]
    E --> F[Shared Inference Engine]
    C -->|No| F
    G[Verified Model Artifact] --> F
    F --> H[Feature Generation]
    H --> I[Temperature Prediction]
    I --> J[Dashboard Results]
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| app.py | Application entry point |
| frontend/ | Dashboard, charts, components and API client |
| backend/ | API endpoints and request validation |
| thermocast/pipeline.py | Central training orchestration and verification |
| thermocast/train.py | Backward-compatible training entry point |
| thermocast/data.py | Data validation and temporal feature engineering |
| thermocast/evaluation.py | Chronological evaluation and model selection |
| thermocast/predict.py | Artifact loading and prediction |
| scripts/ | Benchmarking and maintenance utilities |
| data/ | Historical weather observations |
| artifacts/ | Locked model and evaluation reports |
| tests/ | Automated correctness and integration tests |
| legacy/ | Original project archive |

## Verification

- 21 automated tests passed locally.
- Advanced training pipeline reproduced the original validation and historical benchmark metrics within numerical tolerance.
- Both direct and API inference modes tested.
- All four dashboard pages tested.
- Separate local API and dashboard interaction checked.

## Limitations

The public Streamlit deployment uses direct inference.
FastAPI is locally verified but not independently hosted.
Evaluation is retrospective rather than prospective.

## V3 research path

~~~mermaid
flowchart LR
    S[Verified snapshot] --> D[Through December 2022]
    D --> R[Fold-local Ridge search]
    R --> N[Outer daily predictions]
    N --> B[Seasonal errors and paired blocks]
    D --> H[Direct models and residual calibration]
    H --> T[Daily intervals]
    T --> U[Streamlit V3 research]
    B --> U
    L[Locked V2 bundle] --> A[Forecast page and API]
    W[Weather archive] --> Q[Isolated alignment audit]
~~~

The research modules run offline. Streamlit reads the checked-in CSVs without fitting models. The verified source includes later dates, so development is sliced before feature construction. Inner splits see only outer training data. Observations advance daily during validation while coefficients stay fixed per fold.

For a target date t and lead h, observed inputs shift by h−1 additional days. Lag 1 therefore refers to t−h. Calendar features describe t. Calibration and validation each have h−1 purged label dates immediately before them. Each direct model keeps the same coefficients through calibration and scoring.

The weather script has no path into training. The manual issuance template remains in docs/workflows outside GitHub Actions discovery. See the [review](v3-report.md) for input requirements and limitations.
