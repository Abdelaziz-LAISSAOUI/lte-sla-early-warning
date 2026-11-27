# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · Exploratory data analysis
#
# Daily LTE RAN KPIs for 114 cells (19 sites × 3 sectors × 2 bands), Aug 2024 – Apr 2026.
# IDs are anonymized (`SITE_07_S2_B3` = site 7, sector 2, Band 3).
#
# Questions this notebook answers:
# 1. How does traffic behave (trend, weekly cycle, Ramadan/Eid)?
# 2. What do the KPI distributions look like against the SLA thresholds?
# 3. How often, how long, and where do breaches happen?
# 4. What is the *scope* of a problem (one cell, one sector, whole site)? → action triage
# 5. How do KPIs relate to each other? → root-cause hints
# 6. What do the prediction labels and backtest folds look like?

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lte.backtest import folds_table, make_folds
from lte.config import KPIS, PROCESSED, QUALITY_KPIS, SITE_LEVEL_KPIS, load_sla_config
from lte.holidays import RAMADAN, calendar_features
from lte import plotting as P

P.setup()
pd.set_option("display.precision", 3)
panel = pd.read_parquet(PROCESSED / "panel.parquet")
labels = pd.read_parquet(PROCESSED / "labels.parquet")
thr = pd.read_csv(PROCESSED / "thresholds.csv").set_index("kpi")
cfg = load_sla_config()
cal = calendar_features(panel["date"])

NICE = {"availability": "Availability", "erab_drop": "E-RAB drop", "erab_estab_sr": "E-RAB estab. SR",
        "intra_ho_sr": "Intra-freq HO SR", "irat_ho_sr": "IRAT HO SR", "rrc_sr": "RRC setup SR",
        "s1_sr": "S1 setup SR", "ue_ctx_abn_rel": "UE ctx abnormal rel."}

# %% [markdown]
# ## 0 · Dataset overview

# %%
overview = pd.Series({
    "cells": panel.cell.nunique(), "sites": panel.site.nunique(),
    "first day": panel.date.min().date(), "last day": panel.date.max().date(),
    "days": panel.date.nunique(), "cell-days": len(panel),
    "missing rows (filled)": int(panel.row_missing.sum()),
    "cell fully down (avail = 0)": int(panel.is_down.sum()),
    "partial outage (0 < avail < 99)": int(panel.is_partial_outage.sum()),
})
overview.to_frame("value")

# %% [markdown]
# ## 1 · Traffic
# Network total of carried DL traffic (unit as exported: "Gb"). Grey bands = Ramadan.

# %%
net = panel.groupby("date")["dl_traffic"].sum() / 1000
roll = net.rolling(7, center=True).mean()

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_ylim(2.5, 12.8)
for _, start, end, _ in RAMADAN:
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=P.SHADE, zorder=0)
    ax.text(pd.Timestamp(start), 12.6, " Ramadan", color=P.INK_2, fontsize=8, va="top")
anom = panel.loc[panel.is_network_anomaly, "date"].unique()
ax.annotate("17–18 Jan 2026: traffic −71% / −44%\nwith all cells up (collection gap or\nnon-RAN event) → masked",
            xy=(anom[0], net[anom[0]]), xytext=(pd.Timestamp("2025-08-01"), 4.2),
            fontsize=8, color=P.INK_2, arrowprops=dict(arrowstyle="-", color=P.AXIS))
ax.plot(net.index, net.values, color=P.BLUE_RAMP[1], linewidth=0.8, label="daily")
ax.plot(roll.index, roll.values, color=P.SERIES[0], linewidth=1.8, label="7-day mean")
ax.set_title("Network DL traffic per day (thousand Gb)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.legend(loc="upper left", ncols=2)
P.save(fig, "01_traffic_network")
plt.show()

first, last = net.iloc[:90].mean(), net.iloc[-90:].mean()
print(f"First 90 days: {first:.2f}k, last 90 days: {last:.2f}k  ->  growth {100 * (last / first - 1):+.1f}%")

# %%
# Weekly cycle: each day's traffic relative to its own week's mean (removes trend)
wk = net.to_frame("t")
wk["week"] = wk.index.to_period("W")
wk["idx"] = wk["t"] / wk.groupby("week")["t"].transform("mean")
wk["dow"] = wk.index.day_of_week
dow_idx = wk.groupby("dow")["idx"].mean().rename(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))

fig, ax = plt.subplots(figsize=(6, 3))
colors = [P.SERIES[1] if d in ("Fri", "Sat") else P.SERIES[0] for d in dow_idx.index]
ax.bar(dow_idx.index, (dow_idx - 1) * 100, color=colors, width=0.6)
ax.axhline(0, color=P.AXIS, linewidth=0.8)
ax.set_title("Traffic vs weekly mean (%) — weekend (Fri/Sat) in orange")
P.save(fig, "01_traffic_weekday")
plt.show()
((dow_idx - 1) * 100).round(1).to_frame("% vs week mean")

# %%
# Ramadan and Eid effects: compare with the 28 days before Ramadan
rows = []
for name, start, end, verified in RAMADAN:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    before = net[s - pd.Timedelta(days=28): s - pd.Timedelta(days=1)].mean()
    during = net[s:e].mean()
    last10 = net[e - pd.Timedelta(days=9): e].mean()
    rows.append({"period": name, "verified dates": verified, "28d before": before,
                 "Ramadan": during, "Ramadan vs before %": 100 * (during / before - 1),
                 "last 10 days vs before %": 100 * (last10 / before - 1)})
ram = pd.DataFrame(rows)

eid_days = cal.loc[cal.is_eid, "date"]
eid_rows = []
for d in eid_days:
    ref = net[[d - pd.Timedelta(weeks=w) for w in range(1, 5) if d - pd.Timedelta(weeks=w) in net.index]].mean()
    eid_rows.append({"date": d.date(), "traffic vs same weekday prior 4 wks %": 100 * (net[d] / ref - 1)})
display(ram.round(2))
pd.DataFrame(eid_rows).round(1)

# %%
# Band split: share of traffic carried on Band 3 (1800 MHz)
band = panel.groupby(["date", "band"])["dl_traffic"].sum().unstack()
share_b3 = (band["B3"] / band.sum(axis=1)).rolling(28, center=True).mean() * 100
per_cell = panel.groupby("band")["dl_traffic_target"].median()

fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(share_b3.index, share_b3.values, color=P.BAND_COLOR["B3"])
ax.set_title("Share of DL traffic on Band 3 / 1800 MHz (%, 28-day mean)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
P.save(fig, "01_band_share")
plt.show()
print("Median daily traffic per cell by band:", per_cell.round(1).to_dict())

# %% [markdown]
# ## 2 · KPI distributions vs SLA thresholds
# Threshold (dashed) = baseline percentile from the reference period (`configs/sla.yaml`).
# x-axis limited to the 0.5–99.5 % range of each KPI (values outside are not drawn; their share is noted); log y-axis.

# %%
fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
for ax, k in zip(axes.flat, KPIS):
    v = panel[k].dropna()
    lo, hi = v.quantile([0.005, 0.995])
    t = thr.loc[k, "threshold"]
    lo, hi = min(lo, t), max(hi, t)
    inside = v.between(lo, hi)
    ax.hist(v[inside], bins=60, color=P.SERIES[0], log=True)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel(f"{100 * (1 - inside.mean()):.1f}% of values outside axis range", fontsize=8)
    ax.axvline(t, color=P.INK, linestyle="--", linewidth=1)
    ax.set_title(NICE[k], fontsize=10)
    ax.text(0.02 if thr.loc[k, "breach_if"] == "<" else 0.98, 0.92,
            f"breach if {thr.loc[k, 'breach_if']} {t:.2f}", transform=ax.transAxes,
            ha="left" if thr.loc[k, "breach_if"] == "<" else "right", fontsize=8, color=P.INK_2)
fig.suptitle("KPI distributions (all cell-days)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "02_kpi_distributions")
plt.show()
thr

# %% [markdown]
# ## 3 · Breaches over time

# %%
b = labels[["cell", "date"] + [f"breach__{k}" for k in KPIS]].merge(panel[["cell", "date", "band", "site", "sector"]])
b.columns = [c.replace("breach__", "") for c in b.columns]
b["month"] = b["date"].dt.to_period("M").dt.to_timestamp()
monthly = b.groupby(["month", "band"])[KPIS].mean().mul(100)

fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
for ax, k in zip(axes.flat, KPIS):
    for bd in ["B1", "B3"]:
        s = monthly.xs(bd, level="band")[k]
        ax.plot(s.index, s.values, color=P.BAND_COLOR[bd], label=f"Band {bd[1]}")
    ax.set_title(NICE[k], fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
axes.flat[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Breach rate per month (% of cell-days)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "03_breach_rate_monthly")
plt.show()
b.groupby("band")[KPIS].mean().mul(100).round(2)

# %% [markdown]
# ## 4 · Persistence — how long does a degradation last?

# %%
def episodes(s: pd.Series, cells: pd.Series) -> pd.Series:
    """Lengths of consecutive-breach runs per cell (unobserved days end a run)."""
    x = s.fillna(0).astype(int)
    run_id = ((x != x.groupby(cells).shift()) | (cells != cells.shift())).cumsum()
    runs = x.groupby(run_id).agg(["first", "size"])
    return runs.loc[runs["first"] == 1, "size"]

rows = []
for k in KPIS:
    lengths = episodes(b[k], b["cell"])
    nxt = b.groupby("cell")[k].shift(-1)
    m = b[k].notna() & nxt.notna()
    rows.append({"kpi": NICE[k], "episodes": len(lengths), "median days": lengths.median(),
                 "p90 days": lengths.quantile(0.9), "max days": lengths.max(),
                 "single-day %": 100 * (lengths == 1).mean(),
                 "base rate %": 100 * b[k].mean(),
                 "P(breach tomorrow | today) %": 100 * nxt[m & (b[k] == 1)].mean()})
persist = pd.DataFrame(rows).set_index("kpi")
persist.round(1)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(persist))
ax.barh(y + 0.2, persist["P(breach tomorrow | today) %"], height=0.38, color=P.SERIES[0], label="P(breach tomorrow | breach today)")
ax.barh(y - 0.2, persist["base rate %"], height=0.38, color=P.SERIES[1], label="base rate")
ax.set_yticks(y, persist.index)
ax.invert_yaxis()
ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_title("Breaches persist: tomorrow's risk given a breach today (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2, fontsize=8)
P.save(fig, "04_persistence")
plt.show()

# %% [markdown]
# ## 5 · Top offenders — are breaches concentrated in few cells?

# %%
rows = []
for k in KPIS:
    per_cell = b.groupby("cell")[k].sum().sort_values(ascending=False)
    cum = per_cell.cumsum() / per_cell.sum()
    rows.append({"kpi": NICE[k], "breach cell-days": int(per_cell.sum()),
                 "cells for 50% of breaches": int((cum < 0.5).sum() + 1),
                 "cells for 80%": int((cum < 0.8).sum() + 1),
                 "cells never breaching": int((per_cell == 0).sum()),
                 "worst cell": per_cell.index[0], "worst cell share %": 100 * per_cell.iloc[0] / per_cell.sum()})
conc = pd.DataFrame(rows).set_index("kpi")
conc.round(1)

# %%
# Heatmap: top 25 cells by share of days breaching any *cell-level quality* KPI
qk = [k for k in QUALITY_KPIS if k not in SITE_LEVEL_KPIS]
b["quality_any"] = b[qk].max(axis=1)
top = b.groupby("cell")["quality_any"].mean().nlargest(25).index
hm = b[b.cell.isin(top)].groupby(["cell", "month"])["quality_any"].mean().unstack().loc[top] * 100

fig, ax = plt.subplots(figsize=(12, 7))
im = ax.imshow(np.ma.masked_equal(hm.values, 0), aspect="auto", cmap=P.SEQ_CMAP, vmin=0, vmax=100)
ax.set_yticks(range(len(hm)), hm.index, fontsize=8)
ax.set_xticks(range(len(hm.columns)), [d.strftime("%b %y") for d in hm.columns], rotation=90, fontsize=8)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.outline.set_visible(False)
cb.set_label("% of days with a quality-KPI breach")
ax.set_title("Top-25 offender cells by month (white = no breach)")
P.save(fig, "05_top_offenders_heatmap")
plt.show()

# %% [markdown]
# ## 6 · Problem scope — one cell, one sector, or the whole site?
# For each site-day with at least one breaching cell, how many of the 6 cells breach?
# This is the evidence behind the remote-vs-field triage rules.

# %%
def scope(g: pd.DataFrame, k: str) -> str:
    hit = g[g[k] == 1]
    n = len(hit)
    if n == 6:
        return "whole site (6/6)"
    if n == 1:
        return "single cell"
    if n == 2 and hit["sector"].nunique() == 1:
        return "one sector, both bands"
    return "several cells"

order = ["single cell", "one sector, both bands", "several cells", "whole site (6/6)"]
scope_rows = {}
for k in [k for k in KPIS if k not in SITE_LEVEL_KPIS]:
    hits = b.loc[b[k] == 1, ["site", "date"]].drop_duplicates()
    sub = b.merge(hits, on=["site", "date"])
    s = sub.groupby(["site", "date"])[[k, "sector"]].apply(scope, k=k).value_counts(normalize=True)
    scope_rows[NICE[k]] = s.reindex(order).fillna(0) * 100
scope_df = pd.DataFrame(scope_rows).T[order]

fig, ax = plt.subplots(figsize=(10, 3.8))
left = np.zeros(len(scope_df))
for col, color in zip(order, P.ORDINAL_4):
    ax.barh(scope_df.index, scope_df[col], left=left, color=color, label=col,
            edgecolor=P.SURFACE, linewidth=1.5)
    left += scope_df[col].values
ax.invert_yaxis()
ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_xlim(0, 100)
ax.set_title("Scope of breach events (% of affected site-days)")
ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8)
P.save(fig, "06_problem_scope")
plt.show()
scope_df.round(1)

# %% [markdown]
# ## 7 · KPI relationships
# Left: Spearman correlation between KPIs on available cell-days.
# Right: P(column KPI breaches | row KPI breaches) on the same cell-day — which failures travel together.

# %%
num = panel.loc[~panel.is_down, KPIS + ["dl_traffic"]]
corr = num.corr(method="spearman")
names = [NICE.get(c, "DL traffic") for c in corr.columns]

co = pd.DataFrame(index=KPIS, columns=KPIS, dtype=float)
for i in KPIS:
    m = b[i] == 1
    for j in KPIS:
        co.loc[i, j] = b.loc[m, j].mean() * 100

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.8))
im1 = a1.imshow(corr.values, cmap=P.DIV_CMAP, vmin=-1, vmax=1)
a1.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
a1.set_yticks(range(len(names)), names, fontsize=8)
for (r, c), v in np.ndenumerate(corr.values):
    a1.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else P.INK)
a1.set_title("Spearman correlation"); a1.grid(False)
cb = fig.colorbar(im1, ax=a1, shrink=0.7); cb.outline.set_visible(False)

im2 = a2.imshow(co.values.astype(float), cmap=P.SEQ_CMAP, vmin=0, vmax=100)
a2.set_xticks(range(len(KPIS)), [NICE[k] for k in KPIS], rotation=60, ha="right", fontsize=8)
a2.set_yticks(range(len(KPIS)), [NICE[k] for k in KPIS], fontsize=8)
for (r, c), v in np.ndenumerate(co.values.astype(float)):
    a2.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else P.INK)
a2.set_title("P(column breach | row breach), %"); a2.grid(False)
cb = fig.colorbar(im2, ax=a2, shrink=0.7); cb.outline.set_visible(False)
fig.tight_layout()
P.save(fig, "07_kpi_relationships")
plt.show()

# %% [markdown]
# ## 8 · Prediction labels and backtest folds
# `y7` = any breach in the next 7 days. `onset7` = same, restricted to cells clean for the last 3 days
# (the valuable case: warning *before* a degradation starts).

# %%
lab_rows = []
for k in KPIS + ["any"]:
    lab_rows.append({"kpi": NICE.get(k, "any KPI"), "breach rate %": 100 * labels[f"breach__{k}"].mean(),
                     "y7 positive %": 100 * labels[f"y7__{k}"].mean(),
                     "onset7 rows": int(labels[f"onset7__{k}"].notna().sum()),
                     "onset7 positive %": 100 * labels[f"onset7__{k}"].mean(),
                     "onset7 positives": int(labels[f"onset7__{k}"].sum())})
pd.DataFrame(lab_rows).set_index("kpi").round(2)

# %%
folds = make_folds(panel.date.min(), panel.date.max(), horizon=cfg["labels"]["horizon_days"])
ft = folds_table(folds)
for k in ["any", "rrc_sr", "erab_drop", "s1_sr", "availability"]:
    ft[f"onset+ {k}"] = [int(labels.loc[labels.date.between(f.test_start, f.test_end), f"onset7__{k}"].sum()) for f in folds]
ft

# %% [markdown]
# ## 9 · Robustness of the threshold choice
# Breach and onset rates if the SLA tail were 1 %, 2 % (default) or 5 %.

# %%
from lte.labels import make_labels

sens = []
for p in cfg["sensitivity"]["percentiles"]:
    L = make_labels(panel, cfg, percentile=p)
    for k in ["any", "erab_drop", "rrc_sr", "s1_sr"]:
        sens.append({"tail %": p, "kpi": k, "breach rate %": 100 * L[f"breach__{k}"].mean(),
                     "onset7 positive %": 100 * L[f"onset7__{k}"].mean()})
pd.DataFrame(sens).pivot(index="kpi", columns="tail %").round(2)

# %% [markdown]
# ## Key findings
#
# **Traffic**
# - Network DL traffic grew **+18.7 %** (first vs last 90 days). Friday is the peak day (**+7 %** vs the weekly mean), consistent with the Fri–Sat weekend.
# - Ramadan raises daily traffic only modestly (**+2–3 %**, up to **+5 %** in its last 10 days). Daily data hides the intra-day shift to night-time usage.
# - Eid al-Adha cuts traffic by **~13 %**; Eid al-Fitr 2025 raised it by 5–10 %.
# - Band 3's share of traffic rose from ~47 % to ~50 % in early 2026 — the same period its RRC breach rate climbed (hypothesis: load shifting onto the weaker layer; to test in Phase 2).
# - 17–18 Jan 2026: a network-wide traffic collapse with all cells available and normal ratio KPIs → collection gap or non-RAN event; masked from the traffic target.
#
# **SLA breaches**
# - **Band 3 (1800 MHz) is the weak layer**: 2–4× the Band 1 breach rate for E-RAB estab., RRC, S1, E-RAB drop and UE ctx release, and its RRC breach rate has climbed to ~8 % of cell-days by 2026.
# - Breaches are **two regimes**: most episodes last one day (65–80 % single-day), but a few chronic cells stay in breach for months (max 205 days). That makes P(breach tomorrow | today) high (45–77 %) for most KPIs.
# - Breaches are **concentrated**: 2–3 cells account for half of all E-RAB drop, E-RAB estab., RRC and IRAT breach days; **SITE_19** dominates. Availability, intra-freq HO and S1 breaches are spread out (8–26 cells for 50 %).
#
# **Scope → action triage**
# - Availability breaches are **36 % whole-site** and 19 % same-sector-both-bands → power/transmission/shared RF → field visit.
# - Quality-KPI breaches are mostly **single-cell** (63–82 %) → remote configuration first. RRC has a strong same-sector component (31 %).
#
# **KPI relationships**
# - Two clusters: *accessibility* (E-RAB estab. ↔ RRC ↔ S1, ρ 0.6–0.8) and *retainability* (E-RAB drop ↔ UE ctx abnormal release, ρ 0.84).
# - Traffic is barely related to quality (|ρ| ≤ 0.24) → load is not the main driver of breaches in this network.
# - Availability and intra-freq HO breaches are nearly independent of the others.
#
# **Implications for modelling (Phase 2)**
# - A persistence baseline will be strong on `y7`; the real test is **`onset7`** (cell clean for 3 days).
# - Per-cell history features (chronic offender, days since last breach) and sector-twin / site features are justified by the scope analysis.
# - Each test fold has 50–300 onset positives per KPI — enough to evaluate, but per-KPI results will be noisy; also report the pooled `any` label.
