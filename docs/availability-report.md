# Observation Availability Sensitivity

## Objective

Assess whether historical model improvements remain achievable
under simulated observation availability delays.

The exact normalized weather snapshot matched the original
V3.1 research fingerprint.

## Methodology

- 3,650 identical historical forecast dates.
- Five expanding outer validation folds.
- Three chronological inner folds.
- Ridge regularization tuned within training data.
- Delayed training labels excluded at fold boundaries.
- Eleven simulated availability scenarios.
- No post-2022 targets used for fitting or model selection.

## Results

All errors below are MAE in degrees Celsius.

| Weather lag | Temperature lag | Persistence | Compact Ridge | Weather Ridge |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1.4372 | 1.3652 | 1.2582 |
| 2 | 1 | 1.4372 | 1.3652 | 1.3590 |
| 2 | 2 | 2.0559 | 1.8600 | 1.7886 |
| 3 | 1 | 1.4372 | 1.3652 | 1.3718 |
| 3 | 3 | 2.3581 | 2.0239 | 2.0025 |
| 5 | 1 | 1.4372 | 1.3652 | 1.3739 |
| 5 | 5 | 2.6930 | 2.1560 | 2.1582 |
| 6 | 1 | 1.4372 | 1.3652 | 1.3693 |
| 6 | 6 | 2.7676 | 2.1789 | 2.1878 |
| 7 | 1 | 1.4372 | 1.3652 | 1.3730 |
| 7 | 7 | 2.8188 | 2.1901 | 2.2112 |

See the machine-readable summaries and fold results in
../reports/v3.1/availability/.

## Interpretation

The 12.45 percent historical improvement assumes one-day-lagged
weather and temperature observations are available.

With six-day-lagged weather and one-day-lagged temperature,
Weather Ridge reaches 1.3693 C versus Compact Ridge at 1.3652 C.

Delaying all observations weakens persistence, so larger relative
improvements do not necessarily imply lower absolute error.

These findings support retaining V2 as the serving model until
genuine prospective evidence is available.

## Data attribution and provenance

Weather data provided by Open-Meteo, sourced from its Historical
Weather API. Open-Meteo identifies upstream meteorological data
providers including ECMWF and the Copernicus Climate Change Service.

The API data licence is CC BY 4.0. The free API service has
non-commercial usage conditions. Official documentation was
reviewed on 19 December 2026.

Source values were validated, converted to tabular form, shifted,
and transformed into derived predictors and evaluation summaries.
The precise historical release vintage of each archive value is
not established.

The original raw weather archive remains outside GitHub.

References:

- https://open-meteo.com/
- https://open-meteo.com/en/license
- https://open-meteo.com/en/terms
- https://open-meteo.com/en/docs/historical-weather-api
- https://creativecommons.org/licenses/by/4.0/

## Reproduction

Install the development dependencies and acquire the matching
authorized archive snapshot.

    python -m thermocast.availability --archive data/weather_v3_wind/response.json --output reports/reproduction_availability

The output directory must not already exist.

## Verification

- Pilot and permanent module results agree to displayed precision.
- Fifty automated tests passed locally.
- Both dashboard availability scenarios were manually checked.
- Original model artifacts and historical results are preserved.

## Limitations

Date-based lags simulate possible availability constraints.
They do not prove that archived observations were actually
accessible at a particular historical issuance time.

No prospective forecasting performance is claimed.
