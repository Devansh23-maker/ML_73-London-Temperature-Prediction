# ThermoCast Architecture

## Training Workflow

```mermaid
flowchart TD
    A[Historical Dataset] --> B[Data Validation]
    B --> C[Temporal Feature Engineering]
    C --> D[Walk-Forward Validation]
    D --> E[Model Selection]
    E --> F[Fit Selected Model]
    F --> G[Locked Model Artifact]
    G --> H[Retrospective Evaluation]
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
| thermocast/ | Training, evaluation and inference |
| scripts/ | Benchmarking and maintenance utilities |
| data/ | Historical weather observations |
| artifacts/ | Locked model and evaluation reports |
| tests/ | Automated correctness and integration tests |
| legacy/ | Original project archive |

## Verification

- 17 automated tests passed locally.
- Both direct and API inference modes tested.
- All four dashboard pages tested.
- Separate local API and dashboard interaction checked.

## Limitations

The public Streamlit deployment uses direct inference.
FastAPI is locally verified but not independently hosted.
Evaluation is retrospective rather than prospective.
