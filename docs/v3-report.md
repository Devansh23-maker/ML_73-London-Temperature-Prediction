# ThermoCast V3 review

**Recommendation — keep V2 serving.** Nested Ridge selection reduced one-day MAE by 0.0109°C versus the V2 replay. It won only two of five folds, with most of the aggregate advantage coming from fold one. This branch adds research tools and a dashboard page. Deployment, model promotion and prospective collection remain pending approval.

## Audit and scope

Base commit `13219f6` on main matched the fetched revision. The original 21 tests passed under the configured Python 3.13.5 environment. The tracked V2 datasets, model, prediction tables, selection record and legacy files have no changes. The original snapshot has 5,844 consecutive dates from 2010 through 2025. The additional 2026 evaluation has 334 target dates. V3 slices the verified source at December 2022 before constructing any training features. The first 365 days provide lookback.

The uploaded plan was unavailable as a local file. Work used the written phases and the additional requirements supplied in chat. No suggested performance target was used as evidence.

## One-day evidence

Each outer fold tests 730 consecutive days. Together they span 3 January 2013 through 31 December 2022. Actuals advance one day at a time. Each forecast assumes yesterday's mean is available. The reference Ridge is refitted on each training window using the original 16 inputs and alpha 100. All 3,650 predictions match the saved V2 validation results within numerical tolerance.

| Method | MAE °C | Pooled RMSE °C | Signed bias °C |
|---|---:|---:|---:|
| Monthly climatology | 2.2928 | 2.9118 | −0.2865 |
| Persistence | 1.4372 | 1.9029 | −0.0016 |
| V2 Ridge replay | 1.3785 | 1.7939 | −0.0766 |
| Nested selection | 1.3676 | 1.7825 | −0.0539 |

Climatology takes the training mean for the target month, including leap days. Bias is prediction minus observation. Pooled RMSE differs from the V2 average of fold RMSEs (1.7931°C). Compare R² only on common targets because target variance changes between periods.

### Which changes helped?

The [grid](../reports/v3/grid.csv) crosses six feature sets, raw or fold-local StandardScaler preprocessing, and alpha values 0.001, 0.01, 0.1, 1, 10, 100, 300 and 1,000. An earlier run also tried 10,000, which over-regularized compact scaled Ridge (2.9806°C). The final grid replaces that endpoint with 0.001. The five-fold minima below are exploratory and optimistic after searching.

| Feature set | Best raw MAE °C | Best scaled MAE °C |
|---|---:|---:|
| All V2 features | 1.3785 | 1.3946 |
| Drop weekday | 1.3786 | 1.3940 |
| Drop annual lag | 1.3738 | 1.3984 |
| Drop rolling means | 1.3814 | 1.3961 |
| Drop raw calendar, retain annual sine/cosine | 1.3666 | 1.3676 |
| Annual sine/cosine, lags 1 and 2, seven-day mean | 1.3647 | 1.3652 |

The compact raw winner used alpha 10. The scaled winner used 0.001. For the reported nested estimate, three expanding inner folds select by lowest mean MAE within each outer training window. A fresh estimator fits that choice on the full outer training window. [Daily choices and forecasts](../reports/v3/nested.csv) show that the selected configuration varied.

| Fold | Persistence | V2 | Nested |
|---|---:|---:|---:|
| 1 | 1.3589 | 1.3453 | 1.3027 |
| 2 | 1.4022 | 1.3316 | 1.3318 |
| 3 | 1.5329 | 1.4725 | 1.4737 |
| 4 | 1.4896 | 1.4037 | 1.3902 |
| 5 | 1.4022 | 1.3393 | 1.3395 |

### Dependence and seasonality

The primary comparison pairs daily absolute errors on the same dates. A positive difference favors nested selection. A circular moving-block bootstrap samples contiguous 14-day blocks independently inside each fold, truncating the last block to the fold length. With 10,000 replicates and seed 73, the mean gain over persistence was **0.06959°C (4.84%)**, percentile 95% interval **0.05152–0.08686°C**, two-sided centered p ≈ 0.00010 at the simulation floor. Seven- and 30-day blocks also gave positive intervals. The exploratory gain versus V2 was 0.01093°C (0.00418–0.01798°C, p ≈ 0.0021).

These [tests](../reports/v3/bootstrap.csv) condition on fitted predictions. They assume local dependence is adequately captured by blocks and do not reproduce model retraining uncertainty, shared training histories, multiple searches or future drift. Nested selection reduces within-grid optimism. Repeated inspection of development data still limits inference.

| Season | Days | Persistence MAE | V2 MAE | Nested MAE |
|---|---:|---:|---:|---:|
| Winter | 900 | 1.8199 | 1.7568 | 1.7493 |
| Spring | 920 | 1.2715 | 1.2261 | 1.2129 |
| Summer | 920 | 1.2135 | 1.1711 | 1.1549 |
| Autumn | 910 | 1.4522 | 1.3681 | 1.3614 |

Winter has the largest absolute errors. Summer shows underprediction of 0.2301°C on average. See [seasonal metrics](../reports/v3/seasonal.csv).

### Previously examined evidence

Recomputing MAE, RMSE and R² from both sets of saved V2 predictions reproduced the stored tables for all three methods. V2 MAE was 1.4238°C versus persistence 1.5370°C on 1,096 dates in 2023–25 and 1.5092°C versus 1.5925°C on 334 dates in January–November 2026. Both are retrospective. Neither period was used for V3 tuning or as a new holdout.

## Weather audit

[Open-Meteo metadata](../reports/v3/weather_source.json) records the request, returned grid coordinates, retrieval time, units and hashes. All 4,748 Europe/London dates from 2010–22 aligned without gaps or missing values. Temperature means differed from V2 on 1,151 dates (mean absolute difference 0.02424°C across all days, maximum 0.1°C). No values were substituted.

The wind-inclusive local snapshot in `data/weather_v3_wind/` contains raw JSON, daily CSV, metadata and candidate transformations. Pressure (hPa), daily pressure change, wind speed (km/h), dominant direction (degrees converted to sine/cosine), precipitation (mm), cloud cover (%), shortwave radiation (MJ/m²) and mean/minimum/maximum temperature (°C) were shifted one day for inspection. Pressure changes span −38.7 to +27.8 hPa. The first two changes are unavailable after differencing and lagging.

The data endpoint worked. Terms, licence and documentation requests returned HTTP 403. V2 cites CC BY 4.0. Current usage terms, provider attribution requirements and vintage-specific availability remain unverified. A shifted reanalysis can include revisions published after the forecast. No archive predictors entered a model. Only metadata is committed. After checking terms, a fresh checkout can run `python -m scripts.weather_v3` once to create a new snapshot. The script refuses to overwrite an existing directory. Verify release timestamps and historical vintages before considering a join.

## Multi-day simulation

| Days from observation | MAE °C | Persistence °C | 90% interval coverage | Mean width °C |
|---|---:|---:|---:|---:|
| 1 | 1.3944 | 1.4372 | 90.66% | 6.18 |
| 3 | 2.0789 | 2.3581 | 90.63% | 9.05 |
| 7 | 2.2820 | 2.8188 | 89.84% | 9.74 |

Each lead uses a separate direct Ridge with V2 settings. Observations stop at the origin, persistence repeats its mean, and calendar variables refer to the target. Each fold sets aside 365 earlier dates for calibration and purges overlapping labels at both boundaries. The reduced training set explains why day one is a separate comparison. Symmetric intervals use the 330th smallest absolute residual (ceil of 366 × 0.9). Coverage is empirical across 3,650 dates per lead. Dependence precludes assuming exact exchangeable conformal guarantees. Inspect [daily intervals](../reports/v3/direct.csv) and [summary](../reports/v3/horizons.csv).

## Prospective work remains disabled

[Manual template](workflows/prospective.yml) is outside the workflows directory. It has no schedule. After approval, supply a vetted, timestamped input snapshot as `data/prospective.csv` in the runner checkout (ignored by default), with at least 365 consecutive completed London dates and mean_temp in °C. Preserve source and release records separately. The runner must receive this file before the Python step. The script logs the input hash, code revision, issue time, model, predictions, bounds and persistence. It refuses dates already underway. With yesterday as the last observation only leads 3 and 7 are still future. A true day-one trial requires a separately defined issuance contract.

Before starting a trial, freeze the model, lead conventions, collection window and scoring rules. Archive issuance records durably before targets begin. Later join verified outcomes by date, report missed issuances and score paired errors and coverage. No real forecasts have been collected or scored.

## Review and verification

- Checkout `feature/thermocast-v3`. Run the README commands, then inspect **V3 research** and change the lead selector.
- Compare `git diff --stat 13219f6...HEAD`. Confirm `git diff --exit-code 13219f6 HEAD -- data artifacts legacy` is empty.
- `backend/api.py`, `frontend/charts.py` and `frontend/dashboard.py` align defaults and replace 13 deprecated width calls. `frontend/research.py` reads saved results. `requirements-advanced.txt` removes unused XGBoost while retaining optional SHAP, Matplotlib and MLflow integrations.
- `thermocast/research.py`, `inference.py` and `horizons.py` generate the six CSVs. `scripts/weather_v3.py` and `scripts/prospective.py` keep external data and issuance separate. See [architecture](architecture.md), [README](../README.md) and tests in `tests/test_v3.py` and `tests/test_frontend.py`.
- Local checks passed for syntax, dependency compatibility via uv, 33 tests and byte-identical regeneration of all six CSVs. One Starlette/AnyIO deprecation warning remains. The configured environment lacks pip as a module.
- The Dockerfile stages application files together to avoid repeated large layers on the Cloud VFS driver. The first builds encountered a TLS trust error and disk exhaustion. The successful build used `docker build --secret id=ca,src=/etc/ssl/certs/ca-certificates.crt -t thermocast:ci .` with a temporary public CA mount. Container CLI help, model identity, health, dataset fingerprint and report presence passed. Standard builds can omit the optional CA mount.

## Portfolio material

**Resume bullets**

- Evaluated 96 Ridge configurations with nested expanding-window validation on 3,650 London forecast dates, reducing development MAE by 4.84% against persistence.
- Built direct 1-, 3- and 7-day backtests with chronological residual calibration, measuring 89.8–90.7% empirical coverage for nominal 90% intervals.
- Added reproducible evaluation reports, a Streamlit research page and 12 automated tests while preserving the deployed V2 prediction contract.

**Interview prompts**

1. Why does the best grid result differ from the nested estimate?
2. How can pooled MAE improve when only two folds beat V2?
3. Which daily errors must remain paired during resampling, and why vary block length?
4. Why does a seven-day target require six purged dates at each boundary?
5. How could revised yesterday-only weather features leak future information?
6. Why can higher annual R² coexist with higher MAE?
7. What would you record before calling a forecast prospective?
