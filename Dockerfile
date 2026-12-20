FROM scratch AS application
WORKDIR /app
COPY thermocast ./thermocast
COPY scripts ./scripts
COPY docs/v4-protocol.md ./docs/v4-protocol.md
COPY docs/workflows/v4-manifest.json ./docs/workflows/v4-manifest.json
COPY requirements-hosted.txt ./
COPY backend ./backend
COPY frontend ./frontend
COPY reports/v3 ./reports/v3
COPY reports/v3.1 ./reports/v3.1
COPY reports/v3.2 ./reports/v3.2
COPY app.py ./
COPY .streamlit/config.toml ./.streamlit/config.toml

COPY data/london_temperature.csv ./data/london_temperature.csv

COPY artifacts/ridge_v2 ./artifacts/ridge_v2
COPY artifacts/retrospective_2026 ./artifacts/retrospective_2026

FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    THERMOCAST_RUN=artifacts/ridge_v2 \
    THERMOCAST_DATA=data/london_temperature.csv

COPY requirements-core.txt requirements.txt ./
RUN --mount=type=secret,id=ca \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && \
    python -m pip install -r requirements.txt

COPY --from=application /app/ ./

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
