"""Read-only V4 monitor. Optional signed public summaries. No weather requests or writes."""
import os
from pathlib import Path
import sqlite3

import pandas as pd
import requests
import streamlit as st

from thermocast.prospective import report
from thermocast.public_monitor import monitor


@st.cache_data(ttl=300, show_spinner=False)
def public_summary(primary, backup, key):
    return monitor(primary, backup, key)


def render_public(config):
    try:
        status = public_summary(*config)
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError):
        st.error("Public copies unavailable or verification failed. Results withheld.")
        return
    if not status["cycles"]:
        st.info("No prospective cycles recorded.")
        return
    if status["stale"]:
        st.warning("This report is over 36 hours old. Check the scheduled workflow.")
    st.write(f"Verified copies · {status['cycles']} cycles · {status['missed_cycles']} missed")
    st.caption(f"Counts and errors as of {status['as_of']} UTC. Days from observation, "
               "hours to target midnight. Errors in °C. Positive gain favors Ridge.")
    table = pd.DataFrame(status["leads"])
    st.dataframe(table, hide_index=True, width="stretch")
    if not table.scored.sum():
        st.info("No prospective outcomes scored yet.")
    elif not status["review_ready"]:
        st.warning("Monitoring only. Insufficient evidence for the first scheduled review.")
    st.code(status["checkpoint"]["head"])


def render():
    st.subheader("Prospective validation")
    st.caption("V4 · Direct Ridge vs persistence · Open-Meteo London gridded daily mean "
               "temperature (°C). Historical V3 experiments and synthetic tests are excluded.")
    path = os.getenv("THERMOCAST_V4_DB")
    config = tuple(os.getenv(k) for k in ("V42_PRIMARY", "V42_BACKUP", "V42_PUBLIC_KEY"))
    if any(config):
        if path or not all(config):
            st.error("Configure exactly one complete monitoring source.")
            return
        render_public(config)
        return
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
