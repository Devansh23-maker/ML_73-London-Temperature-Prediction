FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    THERMOCAST_RUN=artifacts/advanced_gb_v2 \
    THERMOCAST_DATA=data/london_temperature.csv

COPY requirements-core.txt requirements.txt ./
RUN python -m pip install -r requirements.txt

COPY thermocast ./thermocast
COPY backend ./backend
COPY frontend ./frontend
COPY app.py ./
COPY .streamlit/config.toml ./.streamlit/config.toml

COPY data/london_temperature.csv ./data/london_temperature.csv

COPY artifacts/advanced_gb_v2 ./artifacts/advanced_gb_v2
COPY artifacts/retrospective_2026 ./artifacts/retrospective_2026

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
