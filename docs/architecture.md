# ThermoCast Architecture

Three paths are deliberately separate: locked V2 serving, V3 historical research, and V4.2 prospective evaluation. None of the prospective results replace the serving model.

## V2 Training Workflow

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

## V2 Inference Workflow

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

- Current V4.2 baseline: [110 tests passed in CI, 20 December 2026](https://github.com/Devansh23-maker/ML_73-London-Temperature-Prediction/actions/runs/50619728539), including offline model fingerprints and Docker checks.
- Original V2 verification: 21 automated tests passed locally.
- Advanced training pipeline reproduced the original validation and historical benchmark metrics within numerical tolerance.
- Both direct and API inference modes tested.
- All four dashboard pages tested.
- Separate local API and dashboard interaction checked.

## Limitations

The public Streamlit deployment uses direct inference.
FastAPI is locally verified but not independently hosted.
The V2/V3 evaluation remains retrospective. V4.2 collection is separately scheduled but first successful acquisition and prospective accuracy are unverified.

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

## V3.1 offline evaluation

The [study](../thermocast/study.py) joins the verified development frame by target date to either shifted original extrema or validated archive fields. The archive path checks units, London grid proximity, daily completeness and temperature alignment against the original. A change above 0.11°C triggers review because the observed maximum was 0.1°C. This check never selects parameters. V3 predictions join only after fitting and checking target alignment.

Inner chronological splits choose regularization or tree depth. Outer errors feed seasonal summaries, paired inference and fold scores. Only aggregate reports and model coefficients enter reports/v3.1. The research page reads these files. The API keeps the locked V2 bundle and has no dependency on archive availability.

## Legacy V3.1 prospective ledger (disabled)

A trusted timestamped observation file feeds a separate cross-platform CLI. The CLI checks release times and complete London days, then fits direct Ridge models with fixed settings and a calibration holdout. A file lock serializes duplicate checks and append operations. Reconciliation appends observations and errors while preserving the original forecasts. The [disabled template](workflows/prospective.yml) lives outside GitHub workflow discovery and also sets the job condition to false. See the [protocol](v3.1-report.md#prospective-protocol) for storage assumptions.

## Availability sensitivity research

The thermocast/availability.py module evaluates simulated
weather and temperature observation delays using the same five
historical outer folds.

Temperature availability determines the latest usable observation
and the training-label exclusion gap.

Aggregate reports feed the read-only Streamlit research page.
No serving model replacement or live ingestion is involved.

See [availability research](availability-report.md).

## V4.2 scheduled prospective validation

The [frozen protocol](v4-protocol.md) governs the separate prospective cohort. The [installed workflow](../.github/workflows/public-v4.yml) is schedule-only on main and gated by operator approval, first-attempt timing, fingerprints and storage checks. The [operational guide](v4.2-setup.md) is authoritative for this installation.

~~~mermaid
flowchart TD
    A["GitHub Actions: daily 12:15, 12:31, 12:47 UTC"] --> B["Approval, timing, dependencies and manifest checks"]
    B --> C["Verify matching primary and recovery tips"]
    C --> D["Restore verified temporary SQLite ledger"]
    E["Open-Meteo historical API"] --> F["Timestamped observation vintage"]
    D --> F
    F --> G["Frozen direct Ridge models and persistence"]
    G --> H["Transactional cycle / first available scores"]
    H --> I["Sign report and encrypt recovery record"]
    I --> J["Recovery repository: publish first"]
    J --> K["Primary repository: same child commit"]
    J --> L["Read-only signature and equality verification"]
    K --> L
    L --> M["Streamlit prospective monitoring"]
~~~

If either storage copy diverges, the system stops rather than implicitly reseeding, merging or issuing a catch-up forecast. Private keys and writer credentials stay in the collection environment; only public report verification configuration is needed by the monitoring dashboard.

| Module | Responsibility |
| --- | --- |
| `scripts/public_v4.py` | Scheduled public collector, seed, check and restore commands |
| `scripts/hosted_v4.py` | Frozen runtime preflight and shared checkpoint collection |
| `thermocast/prospective.py` | Fixed direct models, issuance window and scoring rules |
| `thermocast/ledger.py` | Transactional SQLite event history and integrity checks |
| `thermocast/checkpoint.py` | Verified checkpoint restoration and persistence |
| `thermocast/public_store.py` | Signed aggregate reports and encrypted recovery history |
| `thermocast/public_monitor.py` | Read-only report verification and stale-data handling |
| `frontend/prospective.py` | User-facing prospective monitoring page |

**Status at 20 December 2026:** both public repositories contain the matching empty seed. The workflow is installed; successful live collection and valid prospective error estimates remain to be demonstrated. The old manual V3.1, systemd V4 and private V4.1 designs are not concurrent collection paths.
