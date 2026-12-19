"""Read-only V3 results, separate from the serving model."""
import pandas as pd
import streamlit as st

from thermocast.research import REPORT


def render():
    st.subheader("V3 research")
    st.caption("London · 2013–2022 development folds · historical simulation only")
    regularization_panel()
    st.markdown("#### V3 · One-day results")
    seasonal = pd.read_csv(REPORT / "seasonal.csv")
    overall = seasonal[seasonal.season == "all"].set_index("model")
    columns = st.columns(3)
    for col, key, label in zip(columns, ["persistence", "reference", "selected"],
                               ["Persistence", "V2 Ridge replay", "Nested selection"]):
        col.metric(label, f"{overall.loc[key, 'mae']:.3f} °C")
    st.caption("Mean absolute error across 3,650 days. Lower is better.")
    tests = pd.read_csv(REPORT / "bootstrap.csv")
    gain = tests.query("block == 14 and baseline == 'persistence' and model == 'selected'").iloc[0]
    st.write(f"Nested selection reduced MAE by {gain.gain:.3f} °C versus persistence "
             f"(95% block bootstrap interval {gain.low:.3f} to {gain.high:.3f} °C). "
             "It beat V2 in two of five folds. V2 still serves the Forecast page.")
    st.markdown("#### Seasonal MAE (°C)")
    chart = seasonal[seasonal.season != "all"].pivot(index="season", columns="model", values="mae")
    st.bar_chart(chart.reindex(["DJF", "MAM", "JJA", "SON"]), stack=False, sort=False)
    st.caption("DJF is winter, MAM spring, JJA summer and SON autumn. Reference is V2.")
    st.markdown("#### Direct forecasts and 90% intervals")
    st.write("Separate fixed Ridge models reserve a year for calibration. "
             "Leads count days from the last observed daily mean.")
    results = pd.read_csv(REPORT / "horizons.csv")
    results.coverage *= 100
    results.columns = ["Days", "MAE (°C)", "Persistence MAE (°C)", "Coverage (%)", "Width (°C)"]
    st.dataframe(results.round(2), hide_index=True, width="stretch")
    lead = st.select_slider("Days ahead", options=[1, 3, 7])
    daily = pd.read_csv(REPORT / "direct.csv", parse_dates=["target"])
    sample = daily[daily.horizon == lead].tail(60).set_index("target")
    st.line_chart(sample[["actual", "prediction", "lower", "upper"]], y_label="°C")
    st.caption("Final 60 validation days. Coverage can change across seasons and future periods.")

    st.markdown("#### V3.1 · One-day comparisons")
    st.warning("Historical simulations only. Archive release times at forecast issuance remain unverified. "
               "V2 continues to serve forecasts.")
    source = st.radio("Additional predictors", ["Original min/max", "Open-Meteo archive"], horizontal=True)
    folder = REPORT.parent / "v3.1" / ("core" if source == "Original min/max" else "weather")
    metrics = pd.read_csv(folder / "metrics.csv")
    comparison = pd.read_csv(folder / "comparisons.csv")
    gain = comparison.query("baseline == 'v2' and model == 'multivariate'").iloc[0]
    st.write(f"Scaled multivariate Ridge reduced MAE by {gain.gain:.3f} °C versus V2 "
             f"(95% block interval {gain.low:.3f} to {gain.high:.3f} °C).")
    season = st.selectbox("Evaluation period", metrics.season.unique())
    table = metrics.loc[metrics.season == season].drop(columns="season").sort_values("mae")
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("MAE and RMSE in °C. Skill is the percentage reduction in MAE versus persistence. "
               "Daily and monthly use training climatology. Drop rows omit one archive group. "
               "The interval above covers all seasons.")


    st.markdown("#### Observation availability sensitivity")

    st.caption(
        "Experimental results across 3,650 historical dates. "
        "Observation delays are simulated, not verified release timestamps."
    )

    availability = pd.read_csv(
        REPORT.parent / "v3.1" / "availability" / "summary.csv"
    )

    scenario = st.radio(
        "Availability scenario",
        [
            "Only weather predictors delayed",
            "All observations delayed"
        ],
        horizontal=True
    )

    if scenario == "Only weather predictors delayed":
        selected = availability[
            availability.temperature_lag == 1
        ].copy()
    else:
        selected = availability[
            availability.temperature_lag == availability.weather_lag
        ].copy()

    chart = selected.set_index("weather_lag")[
        ["persistence", "compact", "weather_ridge"]
    ].rename(columns={
        "persistence": "Persistence",
        "compact": "Compact Ridge",
        "weather_ridge": "Weather Ridge"
    })

    st.line_chart(
        chart,
        x_label="Assumed observation lag (days)",
        y_label="MAE (°C)"
    )

    table = selected.rename(columns={
        "weather_lag": "Weather lag (days)",
        "temperature_lag": "Temperature lag (days)",
        "persistence": "Persistence MAE",
        "compact": "Compact Ridge MAE",
        "weather_ridge": "Weather Ridge MAE",
        "weather_gain_pct": "Gain vs persistence (%)",
        "gain_over_compact": "MAE gain vs compact"
    })

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Additional weather predictors provide their largest "
        "historical benefit at a one-day lag. "
        "At longer delays, Compact Ridge can outperform "
        "Weather Ridge. V2 remains the serving model."
    )

def regularization_panel():
    folder = REPORT.parent / "v3.2"
    st.markdown("#### V3.2 · Does regularization help?")
    st.caption("Direct forecasts on the same 3,650 targets per lead. "
               "OLS is unregularized Linear Regression. Ridge uses the full alpha grid.")
    summary = pd.read_csv(folder / "summary.csv")
    mae = summary.pivot(index="horizon", columns="model", values="mae")
    mae.index = [f"{h} day" if h == 1 else f"{h} days" for h in mae.index]
    st.bar_chart(mae[["persistence", "ols", "ridge"]], stack=False, sort=False,
                 y_label="MAE (°C)")
    daily = pd.read_csv(folder / "forecasts.csv", parse_dates=["target"])
    model = st.selectbox("Compare leads for", ["ols", "ridge", "tiny", "persistence"])
    chart = daily.pivot(index="target", columns="horizon", values=model).tail(60)
    chart.columns = [f"{h}-day" for h in chart.columns]
    chart["Actual"] = daily[daily.horizon == 1].set_index("target").actual
    st.line_chart(chart, y_label="Mean temperature (°C)")
    st.caption("Final 60 target dates. Each line uses a different observation cutoff. "
               "Tiny Ridge searches only penalties below 0.001 and nearly matches OLS.")
    with st.expander("Paired errors and coefficient stability"):
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption("Positive gain means lower MAE than OLS. DM p-values are exploratory "
                   "and unadjusted. Blank cells indicate unavailable comparisons.")
        weights = pd.read_csv(folder / "coefficients.csv")
        ranges = weights.groupby(["horizon", "model", "feature"]).per_unit.agg(["min", "max"])
        st.dataframe(ranges.reset_index().round(4), hide_index=True, width="stretch")
        st.caption("Range over five folds in °C per input unit, holding other features fixed. "
                   "lag_1 is the latest observation at the origin. Correlated lags share information.")
