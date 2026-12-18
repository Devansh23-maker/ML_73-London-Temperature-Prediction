"""Reusable ThermoCast visualizations."""
import altair as alt
import streamlit as st

PRIMARY = "#60A5FA"
SECONDARY = "#94A3B8"
NEGATIVE = "#F87171"


def horizontal_chart(
    data,
    category,
    value,
    axis_title,
    ascending=False,
    highlight=None
):
    """Create a ranked horizontal bar chart."""

    chart_data = data.copy()

    chart_data = chart_data.sort_values(
        value,
        ascending=ascending
    )

    order = chart_data[category].tolist()

    if highlight is not None:

        chart_data["Selected"] = (
            chart_data[category] == highlight
        )

        color = alt.condition(
            alt.datum.Selected,
            alt.value(PRIMARY),
            alt.value(SECONDARY)
        )

    else:

        color = alt.condition(
            alt.datum[value] >= 0,
            alt.value(PRIMARY),
            alt.value(NEGATIVE)
        )

    chart = (

        alt.Chart(chart_data)

        .mark_bar(
            cornerRadiusEnd=3,
            size=19
        )

        .encode(

            x=alt.X(
                f"{value}:Q",
                title=axis_title
            ),

            y=alt.Y(
                f"{category}:N",
                sort=order,
                title=None
            ),

            color=color,

            tooltip=[
                alt.Tooltip(f"{category}:N"),
                alt.Tooltip(f"{value}:Q", format=".4f")
            ]
        )

        .properties(
            height=max(180, len(chart_data) * 32)
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )

def temperature_chart(
    data,
    date_column,
    value_column,
    series_column=None,
    height=300
):
    """Create an interactive temperature line chart."""

    encoding = {

        "x": alt.X(
            f"{date_column}:T",
            title="Date"
        ),

        "y": alt.Y(
            f"{value_column}:Q",
            title="Temperature (°C)",
            scale=alt.Scale(zero=False)
        ),

        "tooltip": [

            alt.Tooltip(
                f"{date_column}:T",
                format="%d %b %Y"
            ),

            alt.Tooltip(
                f"{value_column}:Q",
                format=".2f"
            )
        ]
    }

    if series_column:

        encoding["color"] = alt.Color(

            f"{series_column}:N",

            title=None,

            scale=alt.Scale(
                domain=["Actual", "Predicted"],
                range=[SECONDARY, PRIMARY]
            )
        )

        encoding["tooltip"].append(
            alt.Tooltip(f"{series_column}:N")
        )

    else:

        encoding["color"] = alt.value(PRIMARY)

    chart = (

        alt.Chart(data)

        .mark_line(strokeWidth=1.8)

        .encode(**encoding)

        .properties(height=height)

        .interactive()
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )

