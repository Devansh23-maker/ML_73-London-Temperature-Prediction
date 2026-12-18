"""Reusable Streamlit interface components."""
import streamlit as st


def metric_card(column, label, value):
    """Display a bordered metric card."""

    with column:

        with st.container(border=True):

            st.metric(label, value)

def display_evaluation_metrics(champion, prefix):
    """Display MAE, RMSE, R2 and baseline improvement."""

    a, b, c, d = st.columns(4)

    metric_card(
        a,
        f"{prefix} MAE",
        f"{champion['MAE']:.4f} °C"
    )

    metric_card(
        b,
        f"{prefix} RMSE",
        f"{champion['RMSE']:.4f} °C"
    )

    metric_card(
        c,
        f"{prefix} R²",
        f"{champion['R2']:.4f}"
    )

    metric_card(
        d,
        "MAE improvement",
        f"{champion['Improvement_Percent']:.2f}%"
    )

