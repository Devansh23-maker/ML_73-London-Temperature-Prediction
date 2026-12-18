"""Prediction request validation schemas."""
from datetime import date
from pydantic import BaseModel, Field, FiniteFloat


class Observation(BaseModel):
    date: date
    mean_temp: FiniteFloat


class ForecastRequest(BaseModel):
    forecast_date: date
    history: list[Observation] = Field(min_length=365, max_length=3660)
