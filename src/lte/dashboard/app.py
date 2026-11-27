"""SLA early-warning dashboard for the RAN optimization team.

    uv run python -m lte.dashboard.build             # once, after Phases 1-4
    uv run streamlit run src/lte/dashboard/app.py

Replays the backtest period (Oct 2025 - Apr 2026) day by day: pick a date in the sidebar and
the dashboard shows what the models produced that evening, using only data up to that day.
"Evaluation mode" reveals what actually happened next, to judge the alerts.
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lte.config import KPIS, PROCESSED, ROOT, SITE_LEVEL_KPIS
from lte.plotting import AXIS, BLUE_RAMP, GRID, INK, INK_2, SERIES, SHADE

D = PROCESSED / "dashboard"
st.set_page_config(page_title="SLA early warning", layout="wide")


# --- data ---------------------------------------------------------------------------------
@st.cache_data
def load():
    meta = json.loads((D / "meta.json").read_text())
    return (meta, pd.read_parquet(D / "alerts.parquet"), pd.read_parquet(D / "kpi_series.parquet"),
            pd.read_parquet(D / "forecast.parquet"), pd.read_parquet(D / "incidents.parquet"),
            pd.read_parquet(D / "changepoints.parquet"), pd.read_parquet(D / "network_events.parquet"))


if not (D / "meta.json").exists():
    st.error("Dashboard data not found. Run `uv run python -m lte.dashboard.build` first.")
    st.stop()

meta, alerts, series, fc, inc, cps, events = load()
NAMES = meta["kpi_names"]
THR = meta["thresholds"]
ACTION_ICON = {"field": "🚐 field", "remote": "🖥 remote", "escalate": "📣 escalate"}


def fig_style(fig: go.Figure, height: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=dict(text=title, x=0, font=dict(size=14, color=INK)), font=dict(color=INK_2),
                      legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS)
    return fig


# --- sidebar --------------------------------------------------------------------------------
dates = pd.DatetimeIndex(sorted(alerts["date"].unique()))
st.sidebar.title("SLA early warning")
day = pd.Timestamp(st.sidebar.select_slider("Date (end of day)", options=list(dates.date), value=dates[-8].date()))
evaluation = st.sidebar.toggle("Evaluation mode: show what happened next", value=False,
                               help="Reveals the next 7 days. Off = what the team would have seen that evening.")
kpis = st.sidebar.multiselect("KPIs", KPIS, default=KPIS, format_func=lambda k: NAMES[k])
st.sidebar.caption(f"Replay of the backtest period {meta['first_date']} → {meta['last_date']}. "
                   "Every score is out-of-fold. Explanations are available from "
                   f"{meta['explained_from']} (last model saved).")

today = alerts[(alerts["date"] == day) & alerts["target"].isin(kpis)]

# --- header tiles -------------------------------------------------------------------------
active = inc[(inc["start"] <= day) & (inc["end"] >= day) & inc["kpi"].isin(kpis)]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cells breaching today", int(today.loc[today["breach_today"] == 1, "cell"].nunique()))
c2.metric("Active incidents", len(active))
c3.metric("…needing a technician", int((active["action"] == "field").sum()))
c4.metric("Healthy cells at elevated risk (P ≥ 0.3)",
          int(today.loc[today["healthy"] & (today["p_onset7"] >= 0.3), "cell"].nunique()))

tab_alerts, tab_inc, tab_cell, tab_net, tab_perf = st.tabs(
    ["Alerts", "Incidents", "Cell drill-down", "Network", "Model performance"])

# --- alerts -------------------------------------------------------------------------------
with tab_alerts:
    left, right = st.columns([3, 1])
    with right:
        lst = st.radio("List", ["New risks (healthy cells)", "All cells"],
                       help="New risks: cells clean for 3 days that may start breaching. "
                            "All cells: includes cells already in breach.")
        rank = st.radio("Rank by", ["Probability", "Impact (P × traffic at risk)"],
                        help="Impact favours busy cells: more traffic affected per breach.")
        k = st.slider("Rows", 5, 50, 15)
    new = lst.startswith("New")
    pcol = "p_onset7" if new else "p_breach7"
    d = today[today["healthy"]] if new else today
    # site-level KPIs carry the same value on every cell: one row per site (highest cell score),
    # traffic summed over its cells
    site_kpi = d["target"].isin(SITE_LEVEL_KPIS)
    if site_kpi.any():
        sl = d[site_kpi].sort_values(pcol, ascending=False).groupby(["site", "target"], as_index=False).agg(
            **{c: (c, "first") for c in d.columns if c not in ("site", "target", "traffic_7d", "cell")},
            traffic_7d=("traffic_7d", "sum"))
        sl["cell"] = sl["site"] + " (all cells)"
        d = pd.concat([d[~site_kpi], sl], ignore_index=True)
    d = d.assign(score=d[pcol] * (d["traffic_7d"].fillna(0) if rank.startswith("Impact") else 1))
    d = d.sort_values("score", ascending=False).head(k)
    show = pd.DataFrame({
        "cell": d["cell"], "KPI": d["target"].map(NAMES), "P(breach in 7 d)": d[pcol].round(2),
        "traffic at risk, 7 d (Gb)": d["traffic_7d"].round(0),
        "if it breaches": d["likely_action"].map(ACTION_ICON) + " · " + d["action_reason"],
        "why (top drivers)": d["reasons_onset7" if new else "reasons_breach7"].fillna("—"),
    })
    if evaluation:
        show["breached within 7 d?"] = d["outcome_y7"].map({1.0: "✅ yes", 0.0: "no"}).fillna("unknown")
    with left:
        st.subheader(f"{lst} · {day.date()}")
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"P(breach in 7 d)": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                         format="%.2f")})
        if evaluation:
            hit = (d["outcome_y7"] == 1).mean() if len(d) else np.nan
            st.caption(f"Precision of this list: {hit:.0%} of listed cell-KPIs breached within 7 days.")
        st.caption("Scope and action assume the neighbours also at high risk (P ≥ 0.5) break together; "
                   "rules from Phase 4, no trouble tickets behind them.")

# --- incidents ----------------------------------------------------------------------------
with tab_inc:
    thr_p = st.slider("Dispatch on day 1 if P(lasts ≥ 3 days) ≥", 0.0, 1.0, 0.2, 0.05,
                      help="Lower = fewer missed persistent incidents, more trips for problems that clear alone.")
    a = active.copy()
    a["days so far"] = (day - a["start"]).dt.days + 1
    a["new today/yesterday"] = a["days so far"] <= 2
    a["recommendation"] = np.where(
        a["action"] != "field", "remote / escalate as listed",
        np.where(a["days so far"] >= 3, "dispatch (persistent)",
                 np.where(a["p_persist"].fillna(1) >= thr_p, "dispatch now", "wait one day")))
    cols = {"kpi": "KPI", "site": "site", "n_cells": "cells", "scope": "scope", "start": "since",
            "days so far": "days", "action": "action", "p_persist": "P(lasts ≥ 3 d)", "recommendation": "recommendation",
            "reason": "likely cause"}
    out = a.sort_values(["action", "start"])[list(cols)].rename(columns=cols)
    out["KPI"] = out["KPI"].map(NAMES)
    out["since"] = out["since"].dt.date
    out["action"] = out["action"].map(ACTION_ICON)
    out["P(lasts ≥ 3 d)"] = out["P(lasts ≥ 3 d)"].round(2)
    if evaluation:
        out["actual duration (d)"] = a.sort_values(["action", "start"])["duration"].to_numpy()
    st.subheader(f"Active incidents · {day.date()}")
    st.dataframe(out, hide_index=True, width="stretch")

    watch = inc[(inc["end"] < day) & (inc["end"] >= day - pd.Timedelta(days=10)) & (inc["duration"] >= 3)
                & inc["kpi"].isin(kpis)].copy()
    watch["clean days"] = (day - watch["end"]).dt.days
    st.subheader("Monitoring: fixed recently, watch for relapse")
    st.caption("Persistent problems relapse within 14 days 73 % of the time; after 10 clean days, 21 % (Phase 4). "
               "Close the ticket after 10 clean days.")
    st.dataframe(watch.assign(KPI=watch["kpi"].map(NAMES))[["KPI", "site", "cells", "start", "end", "clean days"]]
                 .sort_values("clean days"), hide_index=True, width="stretch")

# --- cell drill-down ----------------------------------------------------------------------
with tab_cell:
    ranked = today.sort_values("p_breach7", ascending=False)["cell"].drop_duplicates().tolist()
    cc1, cc2 = st.columns(2)
    cell = cc1.selectbox("Cell (sorted by today's highest risk)", ranked or sorted(series["cell"].unique()))
    kpi = cc2.selectbox("KPI", kpis or KPIS, format_func=lambda k: NAMES[k])
    horizon_end = day + pd.Timedelta(days=7) if evaluation else day
    s = series[(series["cell"] == cell) & series["date"].between(day - pd.Timedelta(days=120), horizon_end)]

    fig = go.Figure()
    direction, thr = THR[kpi]
    fig.add_hline(y=thr, line=dict(color=INK_2, width=1, dash="dash"),
                  annotation_text=f"SLA threshold ({'≥' if direction == 'min' else '≤'} {thr:.2f})",
                  annotation_position="top left")
    fig.add_trace(go.Scatter(x=s["date"], y=s[kpi], mode="lines", name=NAMES[kpi], line=dict(color=SERIES[0], width=2)))
    b = s[s[f"breach__{kpi}"] == 1]
    fig.add_trace(go.Scatter(x=b["date"], y=b[kpi], mode="markers", name="breach",
                             marker=dict(color=SERIES[1], size=8, line=dict(color="white", width=1.5))))
    for cp in cps[(cps["cell"] == cell) & (cps["kpi"] == kpi) & cps["date"].between(s["date"].min(), day)]["date"]:
        fig.add_vline(x=cp, line=dict(color=SERIES[6], width=1, dash="dot"))
    if evaluation:
        fig.add_vrect(x0=day, x1=horizon_end, fillcolor=SHADE, line_width=0, layer="below",
                      annotation_text="next 7 days", annotation_position="top right")
    st.plotly_chart(fig_style(fig, 320, f"{cell} · {NAMES[kpi]} (dotted lines: detected level shifts)"),
                    width="stretch")

    g1, g2 = st.columns(2)
    risk = alerts[(alerts["cell"] == cell) & (alerts["target"] == kpi) & (alerts["date"] <= day)]
    fr = go.Figure()
    fr.add_trace(go.Scatter(x=risk["date"], y=risk["p_breach7"], name="P(breach in 7 d)", line=dict(color=SERIES[0], width=2)))
    fr.add_trace(go.Scatter(x=risk["date"], y=risk["p_onset7"].where(risk["healthy"]), name="P(new degradation)",
                            line=dict(color=SERIES[2], width=2)))
    fr.update_yaxes(range=[0, 1])
    g1.plotly_chart(fig_style(fr, 280, "Model risk up to this day"), width="stretch")

    hist = series[(series["cell"] == cell) & series["date"].between(day - pd.Timedelta(days=28), horizon_end)]
    f = fc[(fc["cell"] == cell) & (fc["date"] == day)].sort_values("target_date")
    ft = go.Figure()
    ft.add_trace(go.Scatter(x=list(f["target_date"]) + list(f["target_date"][::-1]),
                            y=list(f["cqr_p90"]) + list(f["cqr_p10"][::-1]), fill="toself", fillcolor=BLUE_RAMP[0],
                            line=dict(width=0), name="80 % interval", hoverinfo="skip"))
    ft.add_trace(go.Scatter(x=f["target_date"], y=f["lgbm"], name="forecast", line=dict(color=SERIES[0], width=2)))
    ft.add_trace(go.Scatter(x=hist["date"], y=hist["dl_traffic"], name="actual", line=dict(color=INK, width=1.5)))
    g2.plotly_chart(fig_style(ft, 280, "DL traffic (Gb/day) and 7-day forecast"), width="stretch")

    row = today[(today["cell"] == cell) & (today["target"] == kpi)]
    if len(row) and isinstance(row["reasons_breach7"].iloc[0], str):
        st.markdown(f"**Why the model rates this cell {row['p_breach7'].iloc[0]:.2f}:** {row['reasons_breach7'].iloc[0]}")

# --- network ------------------------------------------------------------------------------
with tab_net:
    kn = st.selectbox("KPI ", kpis or KPIS, format_func=lambda k: NAMES[k], key="net_kpi")
    w = series[series["date"].between(day - pd.Timedelta(days=60), day)]
    h = w.groupby(["site", "date"])[f"breach__{kn}"].sum().unstack()
    fh = go.Figure(go.Heatmap(z=h.to_numpy(), x=h.columns, y=h.index, zmin=0, zmax=6,
                              colorscale=[[0, "#ffffff"], [0.01, BLUE_RAMP[0]], [1, BLUE_RAMP[-1]]],
                              colorbar=dict(title="cells"), hovertemplate="%{y} · %{x|%d %b}: %{z} cells<extra></extra>"))
    st.plotly_chart(fig_style(fh, 480, f"Cells breaching {NAMES[kn]}, per site, last 60 days"), width="stretch")
    ev = events[events["date"] <= day].sort_values("date", ascending=False)
    st.subheader("Network-wide level shifts detected so far")
    st.caption("More cells shifted level on the same KPI within ±3 days than chance allows (permutation test). "
               "Match against the change calendar: software upgrades, parameter campaigns, core changes.")
    st.dataframe(ev.assign(KPI=ev["kpi"].map(NAMES), direction=np.where(ev["improving %"] >= 50, "improving", "degrading"))
                 [["date", "KPI", "cells", "sites", "direction"]], hide_index=True, width="stretch")

# --- performance --------------------------------------------------------------------------
with tab_perf:
    st.markdown("Backtest over 6 rolling folds (Oct 2025 – Apr 2026). Details in the notebooks and README.")
    p2 = ROOT / "reports" / "phase2" / "metrics_main.csv"
    if p2.exists():
        m = pd.read_csv(p2)
        m = m[(m["task"] == "onset7") & m["target"].isin(KPIS)]
        best = m[m["model"].isin(["history", "lgbm[onset]"])].pivot(index="target", columns="model",
                                                                     values=["pr_auc", "warned %"])
        best.columns = [f"{a} · {b}" for a, b in best.columns]
        best.index = best.index.map(NAMES)
        st.subheader("Early warning on healthy cells: LightGBM vs breach-history baseline")
        st.dataframe(best.round(2), width="stretch")
    p5 = ROOT / "reports" / "phase5" / "metrics.csv"
    if p5.exists():
        m5 = pd.read_csv(p5)
        m5 = m5[m5["target"].isin(KPIS)].groupby(["model", "task"])["pr_auc"].mean().unstack().round(3)
        st.subheader("Federated learning (one client per site): mean PR-AUC over 8 KPIs")
        st.dataframe(m5, width="stretch")
