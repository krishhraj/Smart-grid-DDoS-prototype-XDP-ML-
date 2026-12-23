#!/usr/bin/env python3
"""Streamlit dashboard for the live demo and the model comparison.

Run without root:
    streamlit run dashboard.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh

BASE = Path(__file__).resolve().parent
TIMESERIES = BASE / "logs" / "timeseries.csv"
EVENTS = BASE / "logs" / "events.csv"
COMPARISON = BASE / "results" / "model_comparison.csv"
IMPORTANCE = BASE / "results" / "feature_importance.csv"

TIMESERIES_COLUMNS = [
    "timestamp", "pps_total", "pps_max_source", "syn_ratio",
    "avg_pkt_size", "distinct_sources", "verdict",
]
EVENTS_COLUMNS = ["timestamp", "verdict", "anomaly_score", "blocked_ips"]


def read_csv(path, columns):
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame(columns=columns)


def status_badge(verdict):
    if verdict == "ATTACK":
        background, colour = "#ffe0e0", "#b00020"
    else:
        background, colour = "#e0f5e9", "#0b6b3a"
    st.markdown(
        f'<div style="background:{background};color:{colour};padding:0.55rem 1rem;'
        f'border-radius:0.5rem;font-weight:700;text-align:center;font-size:1.3rem;">'
        f"{verdict}</div>",
        unsafe_allow_html=True,
    )


def live_tab():
    timeseries = read_csv(TIMESERIES, TIMESERIES_COLUMNS)
    events = read_csv(EVENTS, EVENTS_COLUMNS)

    if timeseries.empty:
        st.info("Waiting for data — start agent.py and generate some traffic.")
        return

    timeseries["timestamp"] = pd.to_datetime(timeseries["timestamp"], errors="coerce")
    timeseries = timeseries.dropna(subset=["timestamp"])
    if timeseries.empty:
        st.info("Waiting for valid timestamps in logs/timeseries.csv.")
        return

    latest = timeseries.iloc[-1]
    verdict = str(latest["verdict"]).upper()

    first, second, third = st.columns(3)
    first.metric("Current PPS", f"{latest['pps_total']:,.0f}")
    second.metric("SYN ratio", f"{latest['syn_ratio']:.1%}")
    with third:
        st.caption("System status")
        status_badge(verdict)

    recent = timeseries.tail(60).copy()
    figure = px.line(
        recent,
        x="timestamp",
        y="pps_total",
        markers=True,
        labels={"timestamp": "time", "pps_total": "packets / second"},
        title="Packets per second (last 60 samples)",
    )
    attack = recent["verdict"].astype(str).str.upper() == "ATTACK"
    groups = (attack != attack.shift()).cumsum()
    for _, chunk in recent[attack].groupby(groups[attack]):
        figure.add_vrect(
            x0=chunk["timestamp"].iloc[0],
            x1=chunk["timestamp"].iloc[-1] + pd.Timedelta(seconds=1),
            fillcolor="red",
            opacity=0.15,
            line_width=0,
        )
    figure.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=340)
    st.plotly_chart(figure, use_container_width=True)

    st.subheader("Recently blocked sources")
    blocked = []
    for value in events.tail(60)["blocked_ips"].dropna().astype(str):
        for ip in value.split(";"):
            if ip and ip not in blocked:
                blocked.append(ip)
    if blocked:
        sources = pd.DataFrame(
            [{"source_ip": ip, "blocked": "yes"} for ip in blocked[-5:]]
        )
    else:
        sources = pd.DataFrame([{"source_ip": "—", "blocked": "no"}])
    st.dataframe(sources, hide_index=True, use_container_width=True)
    st.caption(
        "Block events from the last ~60s. Per-source packet rates stay in the kernel map."
    )

    st.subheader("Last 10 events")
    if events.empty:
        st.info("No events logged yet.")
    else:
        st.dataframe(events.tail(10), hide_index=True, use_container_width=True)


def comparison_tab():
    st.write(
        "All three models trained on the same held-out split. "
        "Isolation Forest and Autoencoder are unsupervised; XGBoost is supervised."
    )
    table = read_csv(COMPARISON, [])
    if table.empty:
        st.info("Run compare.py first: python3 compare.py")
        return

    def highlight(row):
        ok = row["detection_rate"] >= 0.9 and row["false_positive_rate"] <= 0.05
        colour = "background-color: #c6efce" if ok else "background-color: #ffc7ce"
        return [colour, colour]

    styled = (
        table.style.format(
            {
                "detection_rate": "{:.3f}",
                "false_positive_rate": "{:.3f}",
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1": "{:.3f}",
                "training_time_s": "{:.2f}",
            }
        )
        .apply(
            highlight,
            axis=1,
            subset=["detection_rate", "false_positive_rate"],
        )
    )
    st.dataframe(styled, hide_index=True, use_container_width=True)

    importance = read_csv(IMPORTANCE, [])
    if not importance.empty:
        importance = importance.sort_values("importance")
        figure = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Which features drive the XGBoost decision",
        )
        figure.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=320)
        st.plotly_chart(figure, use_container_width=True)
    else:
        st.info("Run compare.py to create results/feature_importance.csv")


def main():
    st.set_page_config(page_title="Smart-grid DDoS demo", layout="wide")
    st_autorefresh(interval=1000, key="dashboard-refresh")
    st.title("Smart-grid DDoS mitigation")
    live, comparison = st.tabs(["Live monitoring", "Model comparison"])
    with live:
        live_tab()
    with comparison:
        comparison_tab()


if __name__ == "__main__":
    main()
