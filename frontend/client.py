"""Prediction client supporting API and direct inference."""
import pandas as pd
import requests
from thermocast.predict import forecast


def generate_prediction(history, target, *, bundle, model_name, api_url):
    """Use FastAPI when configured, otherwise local inference."""

    if not api_url:

        return forecast(
            bundle,
            history,
            target
        )

    observations = (

        history

        .sort_values("date")

        .tail(365)
    )

    payload = {

        "forecast_date": target.isoformat(),

        "history": [

            {
                "date": (
                    pd.Timestamp(row.date)
                    .date()
                    .isoformat()
                ),

                "mean_temp": float(row.mean_temp)
            }

            for row in observations.itertuples()
        ]
    }

    response = requests.post(

        api_url + "/predict",

        json=payload,

        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    if result.get("model") != model_name:

        raise ValueError(
            "API and dashboard model mismatch."
        )

    return result

