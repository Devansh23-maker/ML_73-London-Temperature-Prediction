"""Read-only V4 monitor. No live fetch or manual data upload."""
import os
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from thermocast.prospective import report


def render():
    st.subheader("Prospective validation")
    st.caption("V4 · Direct Ridge vs persistence · Open-Meteo London gridded daily mean "
               "temperature (°C). Historical V3 experiments and synthetic tests are excluded.")
    path = os.getenv("THERMOCAST_V4_DB")
    if not path:
        st.info("No prospective ledger connected. No results to display.")
        return
    try:
        status = report(Path(path))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        st.error("Ledger unavailable or verification failed. Results withheld.")
        return
    if not status["live_source"]:
        st.warning("Synthetic or unrecognized source. Prospective results withheld.")
        return
    latest = status["latest"]
    if not latest:
        st.info("No prospective cycles recorded.")
        return
    st.write(f"Last retrieval (UTC) {latest['snapshot']['retrieved_utc']} · "
             f"{status['cycles']} cycles · {status['missed_cycles']} missed since first cycle")
    st.caption("Days count from the last observation. Hours measure issuance to London "
               "midnight at the start of the target. Missing means completed but unscored.")
    table = pd.DataFrame(status["leads"])
    st.dataframe(table.drop(columns="missing_dates"), hide_index=True, width="stretch")
    if not table.scored.sum():
        st.info("No prospective outcomes scored yet.")
    else:
        st.caption("Positive gain favors Ridge. Coverage is the fraction inside the 90% interval.")
        if not status["review_ready"]:
            st.warning("Monitoring only. Insufficient evidence for the first scheduled review.")
    with st.expander("Missing observations and skipped issuance"):
        st.write("Completed targets awaiting observations", table.missing_dates.explode().dropna().tolist())
        st.write("Missing dates in latest snapshot", latest["snapshot"]["missing"])
        st.write("Skipped issuance", status["skipped"])
        st.write("Latest cycle", latest)
        st.code(status["head"])
    st.markdown("Weather data by [Open-Meteo](https://open-meteo.com/) · "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · derived errors and forecasts")
