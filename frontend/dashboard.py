
"""ThermoCast V4.1 - London temperature forecasting dashboard."""

from datetime import date
from pathlib import Path
import os
import json

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from thermocast.data import load_snapshot
from thermocast.predict import load_run
from frontend.charts import horizontal_chart, temperature_chart
from frontend.components import metric_card, display_evaluation_metrics
from frontend.client import generate_prediction


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

def main():
    st.set_page_config(
        page_title="ThermoCast V4.1",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    RUN_DIR = Path(
        os.getenv(
            "THERMOCAST_RUN",
            "artifacts/ridge_v2"
        )
    )

    DATA_PATH = os.getenv(
        "THERMOCAST_DATA",
        "data/london_temperature.csv"
    )

    API_URL = os.getenv(
        "THERMOCAST_API_URL",
        ""
    ).rstrip("/")

    FRESH_DIR = RUN_DIR.parent / "retrospective_2026"

    PRIMARY = "#60A5FA"
    SECONDARY = "#94A3B8"
    NEGATIVE = "#F87171"


    # ============================================================
    # 2. LOAD MODEL AND METADATA
    # ============================================================

    try:

        bundle, lock = load_run(RUN_DIR)

    except (OSError, ValueError, KeyError) as error:

        st.error(f"Unable to load model: {error}")
        st.stop()

    model_name = lock["model"]

    display_name = (
        "Ridge Regression"
        if model_name.startswith("Ridge")
        else model_name
    )

    validation = lock["validation_metrics"]


    # ============================================================
    # 3. HELPER FUNCTIONS
    # ============================================================

    def read_report(filename, directory=None, **kwargs):
        """Read a saved evaluation report."""

        directory = RUN_DIR if directory is None else directory

        path = directory / filename

        if not path.exists():
            return None

        return pd.read_csv(path, **kwargs)












    def display_prediction_chart(
        predictions,
        widget_key,
        height=320
    ):
        """Display actual versus predicted temperatures."""

        selected = (

            predictions.loc[
                predictions["Model"].eq(model_name)
            ]

            .sort_values("Date")
        )

        if selected.empty:
            return

        st.subheader("Actual versus predicted")

        total_days = len(selected)

        if total_days > 30:

            days = st.slider(

                "Number of evaluation days",

                min_value=30,

                max_value=total_days,

                value=min(90, total_days),

                key=widget_key
            )

        else:

            days = total_days

        chart_data = (

            selected.tail(days)

            .melt(

                id_vars=["Date"],

                value_vars=["Actual", "Predicted"],

                var_name="Series",

                value_name="Temperature"
            )
        )

        temperature_chart(

            chart_data,

            date_column="Date",

            value_column="Temperature",

            series_column="Series",

            height=height
        )


    # ============================================================
    # 4. SIDEBAR
    # ============================================================

    with st.sidebar:

        st.header("ThermoCast V4.1")

        st.caption("London, United Kingdom")

        st.divider()

        page = st.radio(

            "Navigation",

            [
                "Forecast",
                "Model Evaluation",
                "Feature Importance",
                "Methodology",
                "V3 research",
                "Prospective validation"
            ],

            label_visibility="collapsed"
        )

        st.divider()

        st.subheader("Serving model · V2")

        st.write(display_name)

        if model_name.startswith("Ridge"):

            alpha = bundle["model"].get_params().get("alpha")

            st.caption(f"Regularization alpha: {alpha:g}")

        st.caption("Forecast horizon: 1 day")
        st.caption("Input features: 16")
        st.caption("Validation folds: 5")

        st.divider()

        st.subheader("System status")

        if API_URL:

            try:

                response = requests.get(
                    API_URL + "/health",
                    timeout=3
                )

                response.raise_for_status()

                health = response.json()

                if (

                    health.get("status") == "ready"

                    and health.get("model") == model_name
                ):

                    st.success("API connected")

                else:

                    st.warning(
                        "API not ready or model mismatch"
                    )

            except (
                requests.RequestException,
                ValueError
            ):

                st.error("API unavailable")

        else:

            st.info("Local inference mode")

        st.divider()

        st.caption("Historical research demonstration")

        st.caption("Developed by Devansh Sharma")


    # ============================================================
    # 5. HEADER
    # ============================================================

    st.title("ThermoCast V4.1")

    st.caption(
        "Daily temperature forecasting for London"
    )

    st.caption(
        "V2 one-day serving model · V3 historical research · V4 prospective validation"
    )

    st.divider()


    # ============================================================
    # 6. FORECAST PAGE
    # ============================================================

    if page == "Prospective validation":
        from frontend.prospective import render
        render()
    elif page == "V3 research":
        from frontend.research import render
        render()

    elif page == "Forecast":

        st.subheader("Model performance")

        a, b, c, d = st.columns(4)

        metric_card(
            a,
            "Validation MAE",
            f"{validation['Mean_MAE']:.4f} °C"
        )

        metric_card(
            b,
            "MAE improvement",
            f"{validation['Improvement_Percent']:.2f}%"
        )

        metric_card(
            c,
            "Mean validation R²",
            f"{validation['Mean_R2']:.4f}"
        )

        metric_card(
            d,
            "Validation folds",
            "5"
        )

        st.caption(
            "Development-period expanding-window validation. "
            "Improvement is measured against persistence."
        )

        st.divider()

        st.subheader("Temperature forecast")

        st.info(
            "Historical research demonstration. "
            "Predictions assume previous-day observations "
            "were available at forecast issuance. "
            "This is not a live weather service."
        )

        source = st.radio(

            "Observation source",

            [
                "Historical snapshot",
                "Upload observation CSV"
            ],

            horizontal=True
        )

        try:

            if source == "Historical snapshot":

                history, fingerprint = load_snapshot(DATA_PATH)

                if fingerprint != lock["dataset_sha256"]:

                    raise ValueError(
                        "Dataset does not match the trained model."
                    )

            else:

                upload = st.file_uploader(

                    "CSV with date and mean_temp columns",

                    type=["csv"]
                )

                history = (

                    pd.read_csv(
                        upload,
                        parse_dates=["date"]
                    )

                    if upload is not None

                    else None
                )

                st.caption(
                    "Provide at least 365 consecutive daily observations."
                )

            if history is not None:

                required = {"date", "mean_temp"}

                if not required.issubset(history.columns):

                    raise ValueError(
                        "CSV must contain date and mean_temp columns."
                    )

                history = history.copy()

                history["date"] = pd.to_datetime(
                    history["date"],
                    errors="raise"
                )

                history["mean_temp"] = pd.to_numeric(
                    history["mean_temp"],
                    errors="raise"
                )

                history = (

                    history

                    .sort_values("date")

                    .reset_index(drop=True)
                )

                if history.empty:

                    raise ValueError(
                        "Observation dataset is empty."
                    )

                if history["date"].isna().any():

                    raise ValueError(
                        "Missing observation dates detected."
                    )

                if history["date"].dt.tz is not None:

                    raise ValueError(
                        "Use timezone-free London calendar dates."
                    )

                if not history["date"].eq(
                    history["date"].dt.normalize()
                ).all():

                    raise ValueError(
                        "Observation dates must not contain times."
                    )

                if not history["date"].is_unique:

                    raise ValueError(
                        "Duplicate observation dates detected."
                    )

                if not np.isfinite(
                    history["mean_temp"].to_numpy()
                ).all():

                    raise ValueError(
                        "Invalid temperature values detected."
                    )

                dates = history["date"]

                earliest = (

                    dates.min() + pd.Timedelta(days=365)

                ).date()

                latest = (

                    dates.max() + pd.Timedelta(days=1)

                ).date()

                if latest < earliest:

                    st.warning(
                        "At least 365 daily observations are required."
                    )

                else:

                    default_date = (

                        min(
                            max(date(2025, 12, 31), earliest),
                            latest
                        )

                        if source == "Historical snapshot"

                        else latest
                    )

                    left, right = st.columns([1, 2])

                    with left:

                        target = st.date_input(

                            "Forecast date",

                            value=default_date,

                            min_value=earliest,

                            max_value=latest,

                            key=f"forecast_date_{source}"
                        )

                        run_prediction = st.button(

                            "Run forecast",

                            type="primary",

                            width="stretch"
                        )

                    with right:

                        st.caption("Selected configuration")

                        st.write(display_name)

                        st.caption("Forecast horizon: one day")

                    observed = history.loc[

                        dates < pd.Timestamp(target),

                        ["date", "mean_temp"]

                    ].copy()

                    if run_prediction:

                        # Verify that the required observations
                        # cover exactly the preceding 365 days.

                        recent_history = observed.tail(365)

                        expected_dates = pd.date_range(

                            end=pd.Timestamp(target)
                            - pd.Timedelta(days=1),

                            periods=365,

                            freq="D"
                        )

                        if not pd.DatetimeIndex(

                            recent_history["date"]

                        ).equals(expected_dates):

                            raise ValueError(
                                "Forecast requires 365 consecutive "
                                "daily temperatures ending one day "
                                "before the target."
                            )

                        with st.spinner(
                            "Generating prediction..."
                        ):

                            result = generate_prediction(
                                observed,
                                target,
                                bundle=bundle,
                                model_name=model_name,
                                api_url=API_URL
                            )

                        st.subheader("Forecast results")

                        x, y, z = st.columns(3)

                        metric_card(
                            x,
                            "Predicted daily mean",
                            f"{result['temperature_c']:.2f} °C"
                        )

                        metric_card(
                            y,
                            "Persistence",
                            f"{result['persistence_c']:.2f} °C"
                        )

                        metric_card(
                            z,
                            "Seasonal naive",
                            f"{result['seasonal_naive_c']:.2f} °C"
                        )

                        # Actual temperature is used only after
                        # the prediction has been generated.

                        actual_rows = history.loc[

                            dates == pd.Timestamp(target),

                            "mean_temp"
                        ]

                        if not actual_rows.empty:

                            actual = float(actual_rows.iloc[0])

                            predicted = float(
                                result["temperature_c"]
                            )

                            error = abs(actual - predicted)

                            st.subheader("Historical observation")

                            p, q = st.columns(2)

                            metric_card(
                                p,
                                "Actual temperature",
                                f"{actual:.2f} °C"
                            )

                            metric_card(
                                q,
                                "Absolute forecast error",
                                f"{error:.2f} °C"
                            )

                            comparison = pd.DataFrame({

                                "Method": [
                                    display_name,
                                    "Persistence",
                                    "Seasonal Naive"
                                ],

                                "Prediction": [
                                    predicted,
                                    result["persistence_c"],
                                    result["seasonal_naive_c"]
                                ]
                            })

                            comparison["Actual"] = actual

                            comparison["Absolute error"] = (

                                comparison["Prediction"]

                                - comparison["Actual"]

                            ).abs()

                            st.dataframe(

                                comparison.round(2),

                                hide_index=True,

                                width="stretch"
                            )

                            st.caption(
                                "Single-date performance does not "
                                "represent overall model quality."
                            )

                        else:

                            st.caption(
                                "Actual temperature is unavailable "
                                "for the selected date."
                            )

                        if (

                            pd.Timestamp(target)

                            <= pd.Timestamp(
                                lock["development_end"]
                            )
                        ):

                            st.warning(
                                "This date belongs to the fitted "
                                "model's development period. "
                                "This is an illustrative in-sample prediction."
                            )

                        st.caption(
                            result.get("note", "")
                        )

                    st.divider()

                    st.subheader("Temperature history")

                    days = st.select_slider(

                        "Observation window",

                        options=[30, 60, 90, 180, 365],

                        value=60
                    )

                    recent = observed.tail(days)

                    temperature_chart(

                        recent,

                        date_column="date",

                        value_column="mean_temp"
                    )

                    st.caption(
                        "Only observations before the selected "
                        "forecast date are displayed."
                    )

        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            requests.RequestException
        ) as error:

            st.error(
                f"Cannot generate forecast: {error}"
            )


    # ============================================================
    # 7. MODEL EVALUATION PAGE
    # ============================================================

    elif page == "Model Evaluation":

        st.subheader("Walk-forward validation")

        st.caption(
            "Five chronological validation folds using "
            "development-period observations only."
        )

        summary = read_report("validation_summary.csv")

        if summary is not None:

            a, b, c = st.columns(3)

            metric_card(
                a,
                "Selected model",
                display_name
            )

            metric_card(
                b,
                "Methods compared",
                str(len(summary))
            )

            metric_card(
                c,
                "Mean validation MAE",
                f"{validation['Mean_MAE']:.4f} °C"
            )

            st.subheader("Model comparison")

            horizontal_chart(

                summary,

                category="Model",

                value="Mean_MAE",

                axis_title="Mean validation MAE (°C)",

                ascending=True,

                highlight=model_name
            )

            st.caption("Lower MAE is better.")

            with st.expander("Complete validation results"):

                st.dataframe(

                    summary.round(4),

                    hide_index=True,

                    width="stretch"
                )

            st.subheader("Improvement over persistence")

            horizontal_chart(

                summary,

                category="Model",

                value="Improvement_Percent",

                axis_title="MAE improvement (%)"
            )

            st.caption(
                "Positive values indicate lower MAE than persistence."
            )

        else:

            st.warning(
                "Validation summary is unavailable."
            )


        # --------------------------------------------------------
        # FOLD-WISE VALIDATION
        # --------------------------------------------------------

        fold = read_report("fold_metrics.csv")

        if fold is not None:

            st.divider()

            st.subheader("Performance across folds")

            options = fold["Model"].unique().tolist()

            defaults = [

                name for name in [
                    model_name,
                    "Persistence"
                ]

                if name in options
            ]

            selected_models = st.multiselect(

                "Models to compare",

                options=options,

                default=defaults
            )

            if selected_models:

                selected = fold.loc[

                    fold["Model"].isin(selected_models)
                ]

                fold_chart = (

                    alt.Chart(selected)

                    .mark_line(
                        point=True,
                        strokeWidth=2
                    )

                    .encode(

                        x=alt.X(
                            "Fold:O",
                            title="Validation fold"
                        ),

                        y=alt.Y(
                            "MAE:Q",
                            title="MAE (°C)",
                            scale=alt.Scale(zero=False)
                        ),

                        color=alt.Color(
                            "Model:N",
                            title=None
                        ),

                        tooltip=[
                            "Model:N",
                            "Fold:O",
                            alt.Tooltip(
                                "MAE:Q",
                                format=".4f"
                            )
                        ]
                    )

                    .properties(height=280)
                )

                st.altair_chart(

                    fold_chart,

                    width="stretch"
                )

            st.caption(
                "Fold variability is descriptive, "
                "not a statistical confidence interval."
            )


        # --------------------------------------------------------
        # HISTORICAL BENCHMARK: 2023-2025
        # --------------------------------------------------------

        benchmark = read_report("historical_benchmark.csv")

        if benchmark is not None:

            st.divider()

            st.subheader("Historical benchmark")

            st.caption("January 2023 - December 2025")

            champion_rows = benchmark.loc[

                benchmark["Model"].eq(model_name)
            ]

            if not champion_rows.empty:

                display_evaluation_metrics(

                    champion_rows.iloc[0],

                    prefix="Benchmark"
                )

            horizontal_chart(

                benchmark,

                category="Model",

                value="MAE",

                axis_title="Historical benchmark MAE (°C)",

                ascending=True,

                highlight=model_name
            )

            with st.expander("Complete benchmark results"):

                st.dataframe(

                    benchmark.round(4),

                    hide_index=True,

                    width="stretch"
                )

            predictions = read_report(

                "benchmark_predictions.csv",

                parse_dates=["Date"]
            )

            if predictions is not None:

                display_prediction_chart(

                    predictions,

                    widget_key="historical_benchmark_days"
                )

            st.info(
                "The 2023-2025 period was previously examined "
                "and is treated as a historical benchmark."
            )


        # --------------------------------------------------------
        # ADDITIONAL 2026 RETROSPECTIVE EVALUATION
        # --------------------------------------------------------

        st.divider()

        st.subheader("2026 retrospective evaluation")

        fresh_summary = read_report(

            "fresh_metrics.csv",

            directory=FRESH_DIR
        )

        fresh_record_path = FRESH_DIR / "fresh_record.json"

        fresh_valid = False

        if (
            fresh_summary is not None
            and fresh_record_path.exists()
        ):

            with fresh_record_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                fresh_record = json.load(file)

            champion_rows = fresh_summary.loc[

                fresh_summary["Model"].eq(model_name)
            ]

            if (

                fresh_record.get("model_sha256")

                != lock["model_sha256"]
            ):

                st.error(
                    "2026 evaluation belongs to a different model."
                )

            elif champion_rows.empty:

                st.error(
                    "The selected model is missing from 2026 results."
                )

            else:

                fresh_valid = True

                fresh_champion = champion_rows.iloc[0]

                st.caption(

                    f"{fresh_record['evaluation_start']} to "

                    f"{fresh_record['evaluation_end']} | "

                    f"{fresh_record['evaluation_rows']} daily records"
                )

                display_evaluation_metrics(

                    fresh_champion,

                    prefix="2026"
                )

                horizontal_chart(

                    fresh_summary,

                    category="Model",

                    value="MAE",

                    axis_title="2026 evaluation MAE (°C)",

                    ascending=True,

                    highlight=model_name
                )

                with st.expander("Complete 2026 results"):

                    st.dataframe(

                        fresh_summary.round(4),

                        hide_index=True,

                        width="stretch"
                    )

                fresh_predictions = read_report(

                    "fresh_predictions.csv",

                    directory=FRESH_DIR,

                    parse_dates=["Date"]
                )

                if fresh_predictions is not None:

                    display_prediction_chart(

                        fresh_predictions,

                        widget_key="retrospective_2026_days"
                    )

                st.caption(

                    "Evaluated using the locked model "

                    "without retraining or hyperparameter tuning."
                )

                st.info(

                    "Additional retrospective evaluation. "

                    "Prior exposure to 2026 data is unverified. "

                    "Historical archive differences were detected. "

                    "Real-time forecast availability is unverified."
                )

                with st.expander("2026 dataset provenance"):

                    st.write(
                        "Evaluation observations:",
                        fresh_record["evaluation_rows"]
                    )

                    st.write(
                        "Historical overlap mismatches:",
                        fresh_record.get("overlap_mismatches")
                    )

                    st.write(

                        "Maximum overlap difference (°C):",

                        round(
                            fresh_record.get(
                                "overlap_max_difference", 0
                            ),
                            4
                        )
                    )

                    st.caption("2026 dataset SHA-256")

                    st.code(
                        fresh_record["fresh_dataset_sha256"],
                        language=None
                    )

        else:

            st.warning(
                "2026 evaluation artifacts are unavailable."
            )


        # --------------------------------------------------------
        # COMPARISON ACROSS ALL EVALUATION STAGES
        # --------------------------------------------------------

        if (
            summary is not None
            and benchmark is not None
            and fresh_valid
        ):

            st.divider()

            st.subheader("Performance across evaluation stages")

            stages = []

            for method in [model_name, "Persistence"]:

                cv_rows = summary.loc[
                    summary["Model"].eq(method)
                ]

                historical_rows = benchmark.loc[
                    benchmark["Model"].eq(method)
                ]

                fresh_rows = fresh_summary.loc[
                    fresh_summary["Model"].eq(method)
                ]

                if (
                    cv_rows.empty
                    or historical_rows.empty
                    or fresh_rows.empty
                ):

                    continue

                label = (
                    display_name
                    if method == model_name
                    else method
                )

                stages.extend([

                    {

                        "Period": "Walk-forward CV",

                        "Model": label,

                        "MAE": float(
                            cv_rows["Mean_MAE"].iloc[0]
                        )
                    },

                    {

                        "Period": "2023-2025",

                        "Model": label,

                        "MAE": float(
                            historical_rows["MAE"].iloc[0]
                        )
                    },

                    {

                        "Period": "2026",

                        "Model": label,

                        "MAE": float(
                            fresh_rows["MAE"].iloc[0]
                        )
                    }
                ])

            stage_data = pd.DataFrame(stages)

            if not stage_data.empty:

                stage_chart = (

                    alt.Chart(stage_data)

                    .mark_bar()

                    .encode(

                        x=alt.X(

                            "Period:N",

                            sort=[
                                "Walk-forward CV",
                                "2023-2025",
                                "2026"
                            ],

                            title=None
                        ),

                        xOffset="Model:N",

                        y=alt.Y(
                            "MAE:Q",
                            title="Mean absolute error (°C)"
                        ),

                        color=alt.Color(

                            "Model:N",

                            scale=alt.Scale(
                                domain=[
                                    display_name,
                                    "Persistence"
                                ],
                                range=[
                                    PRIMARY,
                                    SECONDARY
                                ]
                            ),

                            title=None
                        ),

                        tooltip=[

                            "Period:N",

                            "Model:N",

                            alt.Tooltip(
                                "MAE:Q",
                                format=".4f"
                            )
                        ]
                    )

                    .properties(height=300)
                )

                st.altair_chart(

                    stage_chart,

                    width="stretch"
                )

                st.dataframe(

                    stage_data.pivot(
                        index="Period",
                        columns="Model",
                        values="MAE"
                    ).reindex([
                        "Walk-forward CV",
                        "2023-2025",
                        "2026"
                    ]).round(4),

                    width="stretch"
                )

            st.caption(

                "These evaluation periods have different sample sizes "

                "and temperature distributions. Comparisons are "

                "descriptive and do not establish statistical significance."
            )


    # ============================================================
    # 8. FEATURE IMPORTANCE PAGE
    # ============================================================

    elif page == "Feature Importance":

        st.subheader("Permutation feature importance")

        st.caption(
            "Global model reliance measured using "
            "development-period validation data."
        )

        importance = read_report(
            "permutation_importance.csv"
        )

        if importance is not None:

            importance = importance.sort_values(

                "Mean_Importance",

                ascending=False
            )

            top = importance.iloc[0]

            a, b, c = st.columns(3)

            metric_card(
                a,
                "Most influential feature",
                top["Feature"]
            )

            metric_card(
                b,
                "MAE increase",
                f"{top['Mean_Importance']:.4f} °C"
            )

            metric_card(
                c,
                "Features evaluated",
                str(len(importance))
            )

            st.markdown(
                "Importance measures how much validation error "
                "changes when a feature is randomly shuffled."
            )

            top_n = st.slider(

                "Number of features",

                min_value=1,

                max_value=len(importance),

                value=min(10, len(importance))
            )

            include_dominant = st.checkbox(

                "Include dominant feature",

                value=True
            )

            chart_data = importance.copy()

            if not include_dominant:

                chart_data = chart_data.loc[

                    chart_data["Feature"] != top["Feature"]
                ]

            horizontal_chart(

                chart_data.head(top_n),

                category="Feature",

                value="Mean_Importance",

                axis_title="Increase in MAE (°C)"
            )

            st.caption(
                "Exclude the dominant feature to examine "
                "smaller feature contributions more clearly."
            )

            with st.expander("Complete feature ranking"):

                st.dataframe(

                    importance.round(4),

                    hide_index=True,

                    width="stretch"
                )

            fold_importance = read_report(

                "permutation_importance_folds.csv"
            )

            if fold_importance is not None:

                st.divider()

                st.subheader("Importance across validation folds")

                selected_feature = st.selectbox(

                    "Select feature",

                    options=importance["Feature"].tolist()
                )

                feature_data = fold_importance.loc[

                    fold_importance["Feature"].eq(
                        selected_feature
                    )
                ]

                chart = (

                    alt.Chart(feature_data)

                    .mark_line(
                        point=True,
                        color=PRIMARY,
                        strokeWidth=2
                    )

                    .encode(

                        x=alt.X(
                            "Fold:O",
                            title="Validation fold"
                        ),

                        y=alt.Y(
                            "Importance_Mean:Q",
                            title="MAE increase (°C)",
                            scale=alt.Scale(zero=False)
                        ),

                        tooltip=[

                            "Fold:O",

                            alt.Tooltip(
                                "Importance_Mean:Q",
                                format=".4f"
                            )
                        ]
                    )

                    .properties(height=260)
                )

                st.altair_chart(

                    chart,

                    width="stretch"
                )

            st.info(

                "Permutation importance measures model reliance. "

                "Correlated features and disrupted temporal "

                "relationships can influence the results. "

                "Importance does not establish causation."
            )

            st.caption(

                "Five chronological validation folds. "

                "20 permutations per feature per fold. "

                "Historical benchmark and 2026 data were excluded."
            )

        else:

            st.warning(
                "Feature importance results are unavailable."
            )


    # ============================================================
    # 9. METHODOLOGY PAGE
    # ============================================================

    elif page == "Methodology":

        st.subheader("Project methodology")

        st.markdown("""

### Objective

Forecast the next day's mean temperature in London using
historical temperature observations and calendar features.

### Dataset

- Source: Open-Meteo Historical Weather API.
- Original historical coverage: 2010-2025.
- Original historical observations: 5,844.
- Additional 2026 observations: 334.
- Engineered features: 16.
- Forecast horizon: one day.

The dataset contains historical weather archive values,
which are not necessarily direct weather station measurements.

### Feature engineering

The model uses lagged temperatures, rolling temperature
averages, calendar variables and cyclical representations
of annual seasonality.

All temperature-derived model inputs refer to dates
before the target date.

    """)

        st.subheader("Evaluation design")

        timeline = pd.DataFrame({

            "Period": [

                "2010",

                "2011-2022",

                "2023-2025",

                "Jan-Nov 2026"
            ],

            "Purpose": [

                "Historical feature preparation",

                "Model development and validation",

                "Historical benchmark",

                "Additional retrospective evaluation"
            ],

            "Observations": [

                365,

                4383,

                1096,

                334
            ]
        })

        st.dataframe(

            timeline,

            hide_index=True,

            width="stretch"
        )

        st.markdown("""

### Model selection

- Five-fold expanding-window validation.
- Nine machine learning configurations and two baselines.
- Selection based on validation MAE.
- Persistence used as the primary reference.
- Historical benchmark and additional 2026 data excluded
  from model selection.
- No retraining during historical or 2026 evaluation.

### Explainability

Permutation feature importance was calculated using
validation data from five chronological folds, with
20 permutations per feature per fold.

### Limitations

- Previous-day archive temperature is required.
- Real-time observation availability remains unverified.
- The 2023-2025 historical benchmark was previously examined.
- Prior exposure to 2026 temperature data is uncertain.
- December 2025 archive values differed across downloads.
- Original historical values were preserved for evaluation.
- Forecasts do not incorporate future atmospheric predictions.
- Feature importance does not establish causation.
- Independent prospective evaluation remains pending.

    """)

        st.divider()

        st.subheader("Reproducibility")

        st.write("**Selected model:**", model_name)

        st.write(
            "**Development end:**",
            lock["development_end"]
        )

        st.write(
            "**Artifact directory:**",
            str(RUN_DIR)
        )

        st.caption("Historical dataset SHA-256 fingerprint")

        st.code(

            lock["dataset_sha256"],

            language=None
        )

        with st.expander("Model configuration"):

            st.json(

                bundle["model"].get_params()
            )

        st.subheader("Technology stack")

        st.markdown(

            "Python, Pandas, NumPy, scikit-learn, "

            "FastAPI, Streamlit, Altair and Pytest."
        )

        st.markdown(

            "[Weather data provided by Open-Meteo]"
            "(https://open-meteo.com/)"
        )


    # ============================================================
    # 10. FOOTER
    # ============================================================

    st.divider()

    st.caption(

        "ThermoCast V4.1 · Devansh Sharma · Serving model · V2"
    )
    st.caption(
        "Weather data by [Open-Meteo](https://open-meteo.com/) · "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
        "Includes ECMWF and Copernicus Climate Change Service data where applicable. "
        "ThermoCast derives features, forecasts and evaluation metrics."
    )
