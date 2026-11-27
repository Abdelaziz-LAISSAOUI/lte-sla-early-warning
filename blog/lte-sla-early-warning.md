---
title: "Predicting SLA breaches in an LTE network, with federated learning"
description: "An end-to-end project on real LTE RAN KPIs: data, EDA, breach prediction, traffic forecasting, action triage, fix detection, federated learning and a dashboard."
tags: [telecom, LTE, machine learning, time series, federated learning, LightGBM, PyTorch, Flower]
---

# Predicting SLA breaches in an LTE network, with federated learning

**TL;DR.** I built an early-warning system for an LTE radio network using 600 days of real daily KPIs
from 114 cells. It predicts which cells will break their service-level thresholds in the next 7 days,
explains why, estimates how much traffic is at risk, suggests whether the fix is remote or needs a
technician, and detects when a fix worked. The prediction model is also trained with federated learning,
one client per site, so no site has to share its raw data. This article walks through every step and
every decision, including the things that did not work.

---

## Contents

1. [Context: who keeps a mobile network healthy?](#1-context-who-keeps-a-mobile-network-healthy)
2. [The problem and why it matters](#2-the-problem-and-why-it-matters)
3. [LTE in five minutes](#3-lte-in-five-minutes)
4. [The data and the KPIs](#4-the-data-and-the-kpis)
5. [Preparing the data](#5-preparing-the-data)
6. [Defining a breach](#6-defining-a-breach)
7. [Exploratory data analysis](#7-exploratory-data-analysis)
8. [How the models are evaluated](#8-how-the-models-are-evaluated)
9. [Predicting breaches](#9-predicting-breaches)
10. [Forecasting traffic and ranking by impact](#10-forecasting-traffic-and-ranking-by-impact)
11. [From alerts to actions: triage, dispatch and fix detection](#11-from-alerts-to-actions-triage-dispatch-and-fix-detection)
12. [Federated learning: one client per site](#12-federated-learning-one-client-per-site)
13. [The dashboard](#13-the-dashboard)
14. [Limitations](#14-limitations)
15. [Perspectives](#15-perspectives)
16. [References](#references)

---

## 1. Context: who keeps a mobile network healthy?

A mobile network has two big parts. The **core network** handles subscribers, sessions and the link to
the internet. The **radio access network (RAN)** is the part your phone talks to: the antennas on
rooftops and towers, and the base stations behind them. In LTE (4G), a base station is called an
**eNodeB**.

Mobile operators often outsource part of the network operation to the equipment vendor. The two sides
sign a **service-level agreement (SLA)**. The SLA lists **key performance indicators (KPIs)**, such as
"call setup success rate" or "drop rate", and a threshold for each one. If a KPI goes past its threshold,
the vendor must fix it, and repeated breaches can cost money.

During my internship I worked with a **RAN optimization team**. Their job is to keep every cell's KPIs
on the right side of the SLA thresholds. When a KPI breaks, they act in one of two ways:

- **Remote work:** change a configuration parameter from the operations support system (OSS), for
  example a handover threshold, a power setting or a neighbour list.
- **Field work:** send a technician to the site, for example to fix a power supply, a cable, an antenna
  or a radio unit.

The data used here is a daily export of RAN KPIs that I obtained during that internship. The
original identifiers are anonymized everywhere in this article.

## 2. The problem and why it matters

Today the typical workflow is **reactive**: a KPI breaks, an alarm or a daily report shows it, and the
team reacts. This has three costs:

1. **Users suffer first.** By the time the team sees the breach, users have already had failed
   connections or dropped sessions.
2. **The team works blind on priorities.** A long report of breaching cells does not say which ones
   will get worse, which ones will clear by themselves, and which ones carry the most traffic.
3. **Field visits are expensive.** Sending a technician costs time and money. Sending one for a
   problem that would have cleared overnight is waste.

So the questions I wanted to answer were:

- **Which cells will breach an SLA KPI in the next 7 days?** Especially cells that look healthy today.
- **Why?** The team will not trust a black box.
- **Which alerts matter most?** A breach on a busy cell affects more users.
- **What should we do?** Remote or field, now or tomorrow, and did the fix work?
- **Can we do this without pooling everyone's data?** A vendor team may serve several operators.
  Operators can be reluctant to have their network data mixed in one place. Federated learning trains
  one model while each site keeps its own data.

## 3. LTE in five minutes

You need a few terms to read the rest of the article.

**Site, sector, cell, band.** A *site* is one physical location with one eNodeB. Antennas on a site
usually point in three directions, called *sectors* (about 120° each). Each sector can transmit on
several frequency *bands*. One sector on one band is one *cell*. In this network every site has 3
sectors × 2 bands = 6 cells:

- **Band 1** (2100 MHz): smaller coverage, often more capacity in this network.
- **Band 3** (1800 MHz): wider coverage per site.

The band is given by the downlink channel number, the EARFCN: 126 is Band 1 and 1680 is Band 3.

**How a phone gets service.** To send or receive data, a phone goes through three steps:

1. **RRC connection setup.** The phone and the eNodeB open a radio signalling link (Radio Resource
   Control).
2. **S1 signalling connection.** The eNodeB opens a signalling link for this phone towards the core
   network (the S1 interface goes to the MME, the core's control node).
3. **E-RAB setup.** The network creates a data bearer (E-UTRAN Radio Access Bearer) that carries the
   user's traffic, with a given quality of service.

If any step fails, the user cannot get service. While the user is connected, the bearer can be released
abnormally: that is a **drop**. When the user moves, the network moves the connection to another cell:
that is a **handover**. It can go to another LTE cell (intra-LTE) or to a 2G/3G cell (inter-RAT, or
IRAT) when LTE coverage ends.

KPIs follow these steps. The usual families are:

- **Accessibility:** can users connect? (RRC, S1 and E-RAB setup success)
- **Retainability:** do connections stay up? (E-RAB drop, abnormal releases)
- **Mobility:** do handovers succeed?
- **Availability:** is the cell on air?

The standard definitions are in 3GPP TS 32.450 [1], built from counters defined in TS 32.425 [2].
Vendors implement them with their own counter names, so exact formulas can differ slightly.

## 4. The data and the KPIs

The dataset is one row per cell per day:

| | |
|---|---|
| Sites (eNodeBs) | 19 |
| Cells | 114 (19 sites × 3 sectors × 2 bands) |
| Period | 21 Aug 2024 – 12 Apr 2026 (600 days) |
| Cell-days | 68,400 |
| Source granularity | 15-minute counters (ROP), aggregated to daily in this export |
| Coverage | Part of the country, not the whole network |

Each row has an identifier block (date, eNodeB, cell, EARFCN) and nine KPIs. Below, for each KPI:
what it measures, how it is usually computed, the threshold I used (section 6 explains how I set them),
and what happens in the network when it is breached.

### Cell availability (%)

- **Measures:** the share of time the cell was able to carry traffic.
- **Computed as:** `100 × (1 − downtime / period length)`. Downtime counts both automatic outages
  (faults) and manual ones (locked for maintenance).
- **Threshold:** breach if **below 99.5 %** (fixed, a common SLA value; about 7 minutes of downtime
  per day).
- **When breached:** the cell is off air for part of the day. Users in its area move to neighbouring
  cells if they can, which overloads them, or lose service. Availability problems usually come from
  power cuts, transmission (backhaul) failures or hardware faults, so they often need a site visit.

### E-RAB drop rate (%)

- **Measures:** the share of data bearers that the network released abnormally (eNodeB-initiated drops).
- **Computed as:** `100 × abnormal E-RAB releases / total E-RAB releases`.
- **Threshold:** breach if **above 0.49 %**.
- **When breached:** users lose their session: a video freezes, a VoLTE call drops, a download stops.
  Typical causes are poor radio coverage, interference, or bad handover settings.

### E-RAB establishment success rate (%)

- **Measures:** the share of bearer setup attempts that succeed.
- **Computed as:** `100 × successful E-RAB setups / E-RAB setup attempts`.
- **Threshold:** breach if **below 99.11 %**.
- **When breached:** the phone is connected but cannot get its data bearer. The user sees "no data"
  or a call that never starts. Causes include admission control (the cell refuses new bearers when
  loaded), transport problems, or core-side rejections.

### Intra-frequency handover success rate (%)

- **Measures:** the share of handovers to a neighbour cell on the same frequency that succeed.
- **Computed as:** `100 × successful handover executions / handover attempts`.
- **Threshold:** breach if **below 97.90 %**.
- **When breached:** users moving between cells lose their connection during the handover. This often
  points to missing or wrong neighbour relations, or handover thresholds that fire too late.
- **Note:** in this export this KPI is reported **once per site** and copied to all six cells. I treat
  it as a site-level KPI.

### IRAT handover success rate (%)

- **Measures:** the share of handovers from LTE to 2G/3G that succeed.
- **Computed as:** `100 × successful IRAT handovers / IRAT handover attempts`.
- **Threshold:** breach if **below 57.1 %**.
- **When breached:** a user leaving LTE coverage fails to move to 2G/3G and drops. The threshold looks
  low because there are few IRAT attempts per cell per day, so the ratio is coarse (for example 4 out of
  7 = 57 %) and normally quite variable.

### RRC connection setup success rate (%)

- **Measures:** the share of RRC connection requests that complete.
- **Computed as:** `100 × RRC connection setup complete / RRC connection requests`.
- **Threshold:** breach if **below 99.55 %**.
- **When breached:** phones cannot even start a connection. Users see failed attempts or slow starts.
  Causes include uplink interference, coverage holes, or too many users for the cell's signalling
  resources.

### S1 signalling connection setup success rate (%)

- **Measures:** the share of attempts to open the S1 signalling link to the core that succeed.
- **Computed as:** `100 × S1 signalling connections established / attempts`.
- **Threshold:** breach if **below 99.52 %**.
- **When breached:** the radio part worked but the link to the core failed. If it happens on many cells
  at once, the cause is usually transport (backhaul) or the core network, not the radio.

### UE context abnormal release rate (%)

- **Measures:** the share of UE contexts (the eNodeB's record of a connected phone) that are released
  abnormally.
- **Computed as:** `100 × abnormal UE context releases / total UE context releases`.
- **Threshold:** breach if **above 1.49 %**.
- **When breached:** like a drop, the user loses the connection. It is closely related to E-RAB drop,
  and the data confirms it (section 7).

### Downlink traffic volume

- **Measures:** the data volume delivered to users in the cell during the day (unit as exported: "Gb").
- **Threshold:** none. It is not an SLA KPI, but it tells us how many users a breach affects. It also
  shows load, which can cause breaches.

## 5. Preparing the data

**Anonymization.** The first step after loading replaces real site and cell names with codes like
`SITE_07_S2_B3` (site 7, sector 2, Band 3). The mapping is stored separately and never leaves my machine.

**Finding the sectors.** Cell names end with a letter: R, S, T on Band 1 and M, N, O on Band 3. The band
was easy to confirm from the EARFCN. Which Band 1 cell shares a sector with which Band 3 cell was not
documented. I inferred it from outages: when exactly two cells of a site were down on the same day, 107
of 108 times the pair was R↔M, S↔N or T↔O. Cells that fail together share hardware, so these are the
sector pairs. I call the other-band cell of the same sector the **sector twin**.

**A complete grid.** I rebuilt the full grid of 114 cells × 600 days. Only 60 rows were missing; they
are marked as missing, not filled with guesses.

**Outages.** Ratio KPIs mean nothing when the cell is off.

- **Cell fully down** (availability = 0): 410 cell-days. All quality KPIs are set to missing.
- **Partial outage** (0 < availability < 99): 983 cell-days. Quality KPIs are kept (they look
  normal), but traffic on those days is not used as a forecasting target because it measures the fault,
  not demand.

**A network-wide anomaly.** On 17–18 January 2026, total traffic dropped by 71 % and 44 % while every
cell was available and the ratio KPIs looked normal. This is probably a data collection gap or an event
outside the RAN. I flag days where network traffic falls below 70 % of its trailing 28-day median. The
rule uses only past days, so it can run in real time. Only those two days are flagged, and their traffic
is masked.

## 6. Defining a breach

**The contractual thresholds were not available**, and I could not ask after the internship ended. I
looked for public thresholds from the Algerian regulator (ARPCE) for these OSS counters and found none.
So I defined thresholds from the data itself:

- **Reference period:** the first six months (21 Aug 2024 – 20 Feb 2025).
- **Threshold:** the worst 2 % of cell-days in that period. For "higher is better" KPIs, the 2nd
  percentile; for "lower is better" KPIs (drop rates), the 98th percentile.
- **Availability:** fixed at 99.5 %, a common SLA value.

Why this choice: it gives a threshold that means "clearly worse than this network's normal behaviour",
it is fitted only on the past, and it is easy to change. To check that the conclusions do not depend on
it, I re-ran the main experiments with the worst 1 % and the worst 5 %.

From the thresholds I built three labels for every cell, KPI and day *t*:

- **`breach`:** the KPI is on the wrong side of its threshold on day *t*.
- **`y7`:** the cell breaches on at least one day in *t+1 … t+7*. Unknown if fewer than 4 of those days
  are observed.
- **`onset7`:** the same as `y7`, but only for cells that were observed and clean on days *t−2 … t*.
  For other cells it is undefined.

Why two prediction labels? `y7` includes cells that are already breaching. Predicting that a breaching
cell will still breach is easy and not very useful: the team already knows. `onset7` is the hard and
useful case: **warn before a degradation starts**.

## 7. Exploratory data analysis

### Traffic

![Network DL traffic over time, with Ramadan periods shaded](figures/01_traffic_network.png)

- Total traffic grew **+18.7 %** between the first and the last 90 days.
- On **17–18 January 2026** traffic collapses while every cell is up: the anomaly from section 5.

![Traffic by day of week, relative to the week's mean](figures/01_traffic_weekday.png)

- **Friday is the peak day (+7 %)**, then Saturday (+2 %). In Algeria the weekend is Friday–Saturday.
- **Ramadan** changes daily traffic only a little: +2–3 %, up to +5 % in its last 10 days. Daily data
  hides the real effect, which is a shift of usage to the night.
- **Eid al-Adha** cuts traffic by about 13 %.

These patterns are why the models get calendar features: weekday, holidays, Ramadan day and distance
to Eid. They are known in advance, so the model can use the calendar of the days it predicts.

![Share of traffic carried on Band 3](figures/01_band_share.png)

Band 3's share of traffic rose from about 47 % to 50 % in early 2026. Keep this in mind for later.

### KPI distributions

![Distribution of each KPI with the SLA threshold](figures/02_kpi_distributions.png)

Most KPIs are packed near their best value (99–100 % for success rates, near 0 for drop rates), with a
long tail of bad days. This is why I use percentiles to set thresholds and not means: the bad tail is
what matters.

### Breaches over time

![Monthly breach rate per KPI and band](figures/03_breach_rate_monthly.png)

- Breach rates per KPI range from about 1.3 % (IRAT) to 3.1 % (S1) of cell-days. Across all KPIs,
  12 % of cell-days have at least one breach.
- **Band 3 is the weak layer.** It breaches 2–4 times more often than Band 1 on E-RAB establishment,
  RRC, S1, E-RAB drop and UE context release. Its RRC breach rate climbed to about 8 % of cell-days in
  2026.

### How long do breaches last?

![Breach episode length and probability of breaching tomorrow](figures/04_persistence.png)

Breaches come in **two regimes**:

- **Most episodes last one day** (65–80 % depending on the KPI).
- **A few chronic cells stay in breach for months**, up to 205 days.

Because of the chronic cells, the probability of breaching tomorrow given a breach today is high
(45–77 %). A simple "it breached today, so it will breach again" rule will be hard to beat on `y7`. This
is another reason to focus on `onset7`.

### Are breaches concentrated?

![Top offender cells: share of days breaching each KPI](figures/05_top_offenders_heatmap.png)

Yes. **Two or three cells hold half of all breach days** for E-RAB drop, E-RAB establishment, RRC and
IRAT. One site, which I call SITE_19, dominates. Availability, intra-frequency handover and S1 breaches
are more spread out (8–26 cells make up half). This justifies giving the models each cell's own breach
history.

### One cell, one sector, or the whole site?

![Scope of breaches: single cell, sector, several cells, whole site](figures/06_problem_scope.png)

For every site-day with a breach, I counted how many of the six cells breached the same KPI:

| KPI | Single cell | Both bands of one sector | Several cells | Whole site |
|---|---|---|---|---|
| Availability | 44 % | 19 % | 1 % | **36 %** |
| E-RAB drop | 69 % | 3 % | 28 % | 0 % |
| E-RAB estab. SR | **82 %** | 13 % | 5 % | 0 % |
| RRC setup SR | 63 % | **31 %** | 6 % | 0 % |
| S1 setup SR | 73 % | 7 % | 19 % | 2 % |
| UE ctx abnormal rel. | 79 % | 6 % | 15 % | 0 % |

This is the most useful table for operations. **A whole-site availability breach** points to power or
transmission: a technician must go. **A single-cell quality breach** points to configuration: try remote
work first. **Both bands of one sector** point to shared hardware such as the antenna path. The triage
rules in section 11 are built on this.

### How do the KPIs relate?

![KPI correlations and co-breach probabilities](figures/07_kpi_relationships.png)

- **Two clusters.** *Accessibility* KPIs move together (E-RAB establishment, RRC, S1; Spearman ρ
  0.6–0.8). *Retainability* KPIs move together (E-RAB drop and UE context release; ρ 0.84).
- **Traffic is barely related to quality** (|ρ| ≤ 0.24). Load is not the main cause of breaches here.
- Availability and intra-frequency handover breaches are almost independent of the rest.

### What the EDA changed in the plan

- Focus on **early warning (`onset7`)**, because persistence makes `y7` easy.
- Give the models **per-cell breach history**, **sector-twin** and **site** context.
- Predict **each KPI separately**: the KPIs fail for different reasons and at different scopes.
- Build **remote/field triage on breach scope**.

## 8. How the models are evaluated

### A backtest that respects time

With time series, a random train/test split leaks the future into training. I use a **rolling-origin
backtest** [3]: 6 consecutive test windows of 28 days, from 20 Oct 2025 to 5 Apr 2026. For each window,
models train only on earlier data.

There is one more trap. A training row on day *t* has a label built from days *t+1 … t+7*. If *t* is
just before the test window, its label "sees" test days. So **training stops 8 days before each test
window** (horizon + 1). Every training label is fully known before the first test day.

Inside each training period, the last 56 days (with the same gap) serve as a validation window for
early stopping. All features use trailing windows only. A unit test enforces this: it rewrites all data
after a cutoff date and checks that no feature before the cutoff changes.

### Metrics

Breaches are rare (1–9 % of rows), so accuracy is useless: predicting "no breach" everywhere scores
over 90 %. I use:

- **PR-AUC (average precision).** It summarizes precision and recall over all thresholds and is more
  informative than ROC-AUC when positives are rare [4]. A random model scores the base rate.
- **Recall at a daily budget.** The team can review only so many cells per day. Each day I take the top
  *K* cells by score (*K* = 10 of all cells for `y7`, *K* = 5 healthy cells for `onset7`) and measure the
  share of positives inside those lists.
- **Warning rate and lead time.** An *onset event* is a breach day on a cell that was clean for the 3
  days before. It is **warned** if the cell was on the daily top-5 new-risk list on any of the 7 days
  before. Lead time is the number of days between the first warning and the breach.

## 9. Predicting breaches

### Baselines

Before any machine learning, two simple rules:

- **Persistence:** breaching today means breaching soon.
- **History:** recent breach frequency (weighted 7-, 28- and 90-day counts).

A model is only useful if it beats these.

### Features

For each cell and day I compute **139 features**, all from data up to the end of that day:

- **Headroom.** For each KPI, the signed distance to its threshold, positive on the healthy side. This
  puts all KPIs on the same "how close to breaking" scale. For headroom and log traffic: today's
  value, 7- and 28-day means, worst day of the last week, 7-day volatility, trend (7-day mean minus
  28-day mean), and a z-score of today against the last 28 days.
- **Breach history.** For each KPI and for "any KPI": breaching today, breach days in the last 7, 28
  and 90 days, days since the last breach, and the length of the current breach run.
- **Neighbours.** The sector twin's breach days in the last 7 days; how many other cells of the site
  are breaching; the cell's share of its sector's traffic and its trend.
- **Outages.** Full and partial outage days in the last 7 and 28 days.
- **Static and calendar.** Band, weekday, Ramadan, and holidays or Ramadan days in the next 7 days.

### Models

- **Logistic regression** (median imputation, scaling, strong L2 regularization): a linear reference.
- **LightGBM** [5], gradient-boosted trees. It handles missing values, mixed scales and interactions with
  little tuning, and it is fast. One model per KPI and per task (`y7` and `onset7`). The number of trees
  is chosen by early stopping on the validation window, then the model is retrained on all training
  data with 10 % more trees.
- **A multi-task GRU** [6]: a small recurrent network that reads the last 28 days of a cell and outputs
  all 9 breach probabilities at once. Its inputs use only the cell's own site, so a site can compute
  them alone. This is the model I later train with federated learning. It has 32,009 parameters.

### Results

![Onset PR-AUC per KPI and model](figures/08_onset_pr_auc.png)

Early warning on healthy cells (`onset7`), pooled over the 6 test windows:

| KPI | Base rate | Best baseline PR-AUC | LightGBM PR-AUC | Windows won | Warned (baseline → LightGBM) | Median lead |
|---|---|---|---|---|---|---|
| E-RAB drop | 1.8 % | 0.12 | **0.26** | 6/6 | 55 % → **75 %** | 6 days |
| UE ctx abnormal rel. | 2.2 % | 0.16 | **0.27** | 5/6 | 58 % → **68 %** | 7 days |
| IRAT HO SR | 1.0 % | 0.13 | **0.47** | 4/6 | 57 % → **76 %** | 5.5 days |
| RRC setup SR | 2.9 % | 0.37 | **0.42** | 4/6 | 73 % → **76 %** | 6 days |
| S1 setup SR | 7.6 % | 0.23 | 0.28 | 5/6 | 37 % → 42 % | 4 days |
| Availability | 9.1 % | **0.19** | 0.17 | 2/6 | no gain | |

![Recall as a function of the daily alert budget](figures/09_recall_vs_budget.png)

**Where machine learning helps:** retainability and mobility KPIs. For E-RAB drop, the model warns of
three quarters of new degradations, about 6 days ahead, against 55 % for the history rule.

**Where it does not:** availability. Outages come from power cuts and transmission failures, which give
no warning in daily KPIs. A single "any KPI" label also does not work well, because it mixes problems
with different causes. The useful product is **one alert list per KPI**.

**The GRU** is within 0.055 PR-AUC of LightGBM on every all-cells target and better on two. That makes
it a reasonable model to federate.

### Why does the model raise an alert?

I explain each prediction with **SHAP** values [7], computed exactly for tree models with TreeSHAP [8]
(built into LightGBM).

![SHAP importance by feature group](figures/10_shap_importance.png)

- **53–79 % of the signal is the KPI's own headroom level and trend.** The model mostly sees a KPI
  sliding towards its threshold over 1–4 weeks before it crosses.
- **13–39 % is breach history.**
- **Twin and site context add 1–3 %.**

This is reassuring: the model uses the signals an engineer would look at, and it can say so for each
alert ("E-RAB drop: 7- vs 28-day trend").

### A hypothesis tested and rejected

The EDA suggested that Band 3 degraded as it took more traffic. If that were true, the traffic share
feature should matter. It ranked 18th of 139, and within each cell the correlation between Band 3
traffic share and RRC headroom was about 0.01. **Load shifting does not explain Band 3's problems** in
this data.

### Is it the threshold?

With the SLA tail set at 1 % and 5 % instead of 2 %, LightGBM still beats the history baseline on every
per-KPI onset target. The conclusions do not depend on the threshold choice. One caution: results vary a
lot between test windows, because each window has few new degradations. Differences below about 0.03
PR-AUC are not meaningful.

## 10. Forecasting traffic and ranking by impact

A dropped-call problem on a cell carrying 200 Gb a day touches far more users than the same problem on a
20 Gb cell. To rank alerts by impact, I need each cell's traffic for the next week.

### The forecast

- **Target:** daily DL traffic per cell, 1 to 7 days ahead.
- **One global LightGBM** for all cells and horizons, with the horizon *h* as a feature (a "direct"
  multi-horizon strategy).
- **Target scaling:** log traffic on day *t+h* minus the cell's current level (the 28-day median of
  log traffic). Busy and quiet cells then look alike, so one model fits all.
- **Inputs:** recent values and the 7-day mean relative to the level, the same weekday 1–4 weeks ago,
  volatility, the level's 28-day trend, recent outages, the sector twin's traffic, network-wide traffic,
  and the **calendar of the target day** (weekday, weekend, holiday, Ramadan day, days to and since Eid).
- **Masked targets:** outage and anomaly days are not used as targets.

**Baselines:** the same weekday last week, the mean of the last 4 same weekdays, and the 28-day median.

### Results

Error is measured with WAPE: total absolute error divided by total traffic.

| WAPE | Same weekday last week | Mean of 4 weekdays | 28-day median | **LightGBM** |
|---|---|---|---|---|
| All horizons | 11.8 % | 11.3 % | 11.6 % | **9.7 %** |
| 1 day ahead | 11.7 % | 11.2 % | 11.0 % | **8.5 %** |
| 7 days ahead | 11.9 % | 11.3 % | 12.1 % | **10.5 %** |
| Ramadan days | 10.8 % | 10.3 % | 10.2 % | **7.9 %** |

![Forecast error by horizon](figures/11_forecast_wape_by_horizon.png)

The model has **14 % less error** than the best baseline overall and **23 % less on Ramadan days**: it
knows which day of Ramadan it is, while lag baselines only follow a week late. Around Eid it is barely
better, because the training data holds only one Eid al-Fitr.

### Honest uncertainty

A forecast should come with a range. I trained LightGBM quantile models for the 10th and 90th
percentiles. Out of sample, the "80 %" range only contained the actual value **75 %** of the time:
quantile models are over-confident.

I fixed this with **conformalized quantile regression (CQR)** [9]. On the validation window, measure how
far actual values fall outside the range, take the 80th percentile of that distance, and widen the
range by that margin. Pooled coverage became **80.0 %**.

![One cell's forecast with its 80 % interval](figures/12_forecast_example.png)

### Impact ranking

Impact score = P(breach in 7 days) × forecast traffic over those 7 days. I compared it with ranking by
probability alone. The measure is the share of **breach-affected traffic** caught by the daily list,
where affected traffic is the cell's normal traffic on each breach day. It is computed from past data,
independently of the forecast model.

![Impact ranking vs probability ranking](figures/13_impact_ranking.png)

- Impact ranking catches more affected traffic on most KPIs: availability 14 → 23 %, S1 26 → 32 %.
- It costs 2–5 points of incident recall on some KPIs, because small cells drop off the list.
- **A negative result:** ranking by P × the cell's *current* traffic level works just as well as
  P × forecast. Over a week, impact depends on how big the cell is, not on next week's fluctuations. The
  forecast is still useful for showing "Gb at risk" and for capacity planning, but it is not what makes
  the ranking work.

## 11. From alerts to actions: triage, dispatch and fix detection

### Incidents, not cell-days

One problem often shows up on several cells and several days. I first merge breach days into
**episodes**: consecutive breach days of one KPI on one cell, bridging a single clean day so that a cell
flickering around its threshold counts once. Then I merge episodes of the same KPI that start within a
day of each other on the same site into one **incident**, which is what one ticket would cover. Result:
**3,749 episodes → 2,117 incidents**.

### Triage rules

Each incident gets a **scope**, computed from what breaches on its first day and the day before, which
is what the team sees when the alarm arrives:

- **Network:** the same KPI starts breaching on at least 4 sites that day.
- **Site:** at least 4 of the site's 6 cells.
- **Sector:** the sector twin breaches too.
- **Band:** at least 2 cells of the same band.
- **Cell:** alone.

Then a rule set maps KPI and scope to an action:

| KPI | Scope | Action | Likely cause |
|---|---|---|---|
| Any | Network | **Escalate** | Core, transport, or a software/parameter change |
| Availability | Site | **Field** | Power or transmission |
| Availability | Sector | **Field** | Shared radio path, antenna or feeder |
| Availability | Band | Remote | Baseband, licence or carrier configuration |
| Availability | Cell | Remote | Reset or unlock first; field if it repeats |
| S1 setup | Several cells | **Field** | Transport / backhaul link |
| Handover (intra, IRAT) | Any | Remote | Neighbour relations, handover thresholds |
| Other quality KPIs | Sector or site | **Field** | Antenna path, VSWR, external interference |
| Other quality KPIs | Band | Remote | Carrier parameters, load balancing |
| Other quality KPIs | Cell | Remote | Parameter tuning (power, tilt, thresholds) |

**75 % of incidents are remote, 23 % field, 2.5 % escalation.** There are no trouble tickets in the
data, so these rules encode standard troubleshooting practice, not the operator's own process. They sit
in one function that a team can edit.

### Should the technician go today?

![Incident duration by action](figures/14_duration_by_action.png)

**55 % of field incidents clear by themselves within a day**: power comes back, a transmission link
recovers. Sending a technician for all of them on day one wastes most trips.

So I trained a small model that scores each incident **at the end of its first day** and predicts
whether it will last 3 days or more. Its inputs: the KPI, the scope, how deep the breach is, the number
of cells, band, traffic, the cell's breach days in the last 28 days, and the history of the same site
and KPI. For that history, only incidents already closed before the start date are used.

| Model | PR-AUC (base rate 0.25) |
|---|---|
| KPI base rate | 0.29 |
| Site's own history | 0.35 |
| **LightGBM** | **0.53** |

![Self-clearing incidents held vs persistent incidents handled on day 1](figures/15_hold_curve.png)

If the team wants to act on day one for 90 % of the incidents that turn out to persist, the model lets
it **hold about a quarter of the self-clearing incidents** for one more day. At 80 % it holds nearly
half. The strongest signal is how chronic the cell already is. The gain is real but modest: the test set
has 620 incidents.

### When can a ticket be closed?

![Relapse probability after k clean days](figures/16_relapse_curve.png)

For problems that lasted at least 3 days: **73 % come back within 14 days.** After 7 clean days, a third
still come back; after 10 clean days, 21 %. A practical rule: **keep a ticket in monitoring for about 10
clean days** before closing it, and treat a relapse as the same incident.

### Did the fix work? Change-point detection

A repair or a parameter change moves a KPI to a new level in one step; natural recovery drifts back.
To find steps, I run **change-point detection** on each cell's KPI headroom:

- **Method:** PELT [10] with a squared-error cost, through the `ruptures` library [11].
- **Pre-processing:** a 3-day median filter removes one-day spikes. A level must hold at least 7 days.
- **Penalty:** β·σ²·log *n*, where σ is the cell's day-to-day noise (median absolute deviation of daily
  differences). A larger β means fewer, more certain change points.

There is no list of real interventions to validate against, so I **injected synthetic steps of known
size** into the real series, at random days and with random signs, and checked whether the detector
found them within ±7 days. With β = 8, steps of 2σ are found 67 % of the time and steps of 3σ 90 % of
the time, usually within one day. Sub-σ shifts are invisible to any detector on data this noisy.

Applied to the real data, **44 % of long degradations (7 days or more) end with an improving step**,
against 6 % expected by chance.

![A 33-day degradation ending in a step](figures/17_step_fix_example.png)

### Network-wide changes

When many cells shift level on the same day, the cause is not local. It is a software upgrade, a
parameter campaign or a core change. To decide what "many" means, I used a **permutation test**: shift
each cell's change points by a random offset 200 times (keeping how many each cell has), and take the
95th percentile of the busiest week as the threshold.

![Network-wide level shifts](figures/18_network_events.png)

This finds **16 events**. The largest: on 20 Oct 2024, **S1 setup success improved on 64 cells across
all 19 sites at once**, most likely a change on the core or transport side. On 31 Mar 2026, RRC setup
success got worse on 26 cells. In operations, these are the events to check against the change calendar.

## 12. Federated learning: one client per site

### Why

A vendor team may serve several operators. Pooling all their network data in one place to train a model
raises confidentiality questions, and moving raw 15-minute counters from every site is heavy. In
**federated learning (FL)** [12], each participant trains on its own data and sends only model updates.
A server averages them into a shared model.

I simulated the simplest realistic setup: **one client per site, 19 clients**, all taking part in every
round. This is "cross-silo" FL [13]: few, reliable participants.

**What leaves a site:**

| When | What |
|---|---|
| Once | Label counts per target, to weight the rare positive class |
| Each round | Model weights (128 KB) |
| Evaluation | Histograms of scores for positives and negatives (1,000 bins) |

The histograms are enough to compute PR-AUC on the server without sharing any individual score or label.
SLA thresholds are shared contract values, not learned from pooled data.

### Setups compared

| Setup | Data | Model |
|---|---|---|
| Centralized | All sites pooled | One GRU (reference: what pooling achieves) |
| Local only | Each site alone | 19 separate GRUs |
| FedAvg [12] | Federated | One global GRU |
| FedProx [14] | Federated, proximal term μ = 0.01 | One global GRU |
| FedAvg + fine-tune | Federated, then 4 local epochs per site | 19 personalized GRUs |

FedProx adds a penalty that keeps each site's local model close to the global one. It is designed for
participants whose data differ a lot.

### Making FedAvg work

The first FedAvg runs learned very slowly. On the validation window, after the same amount of compute,
FedAvg reached a PR-AUC around 0.35 while centralized training reached 0.54.

To rule out a bug, I ran FedAvg with **a single client holding all the data**. It matched centralized
training exactly. So the problem was real: **site heterogeneity**. One site is chronic, others are
almost clean, and each local model pulls in its own direction (client drift).

I tested several fixes on the first fold's validation window:

- local SGD instead of Adam;
- server-side momentum (FedAvgM) [15] and a server-side Adam (FedAdam) [16];
- fewer local steps per round;
- **keeping each site's Adam optimizer state between rounds**, which is allowed in cross-silo FL because
  each site is a stable participant.

The last one helped most. Round counts and learning rates were then **fixed once** and reused on all
test windows.

![Validation curves: centralized, local, FedAvg, FedProx, fine-tuning](figures/19_fl_validation_curves.png)

### Results

Mean PR-AUC over the 8 KPIs, on the same 6 test windows as before:

| | All cells | New degradations | New degradations warned |
|---|---|---|---|
| Centralized (data pooled) | **0.516** | **0.233** | 49 % |
| Local only | 0.421 | 0.202 | 46 % |
| FedAvg | 0.430 | 0.186 | 45 % |
| **FedProx** | **0.473** | 0.202 | 47 % |
| **FedAvg + fine-tune** | 0.435 | **0.212** | **50 %** |

![Test results by setup](figures/20_fl_test_results.png)

- **FedProx closes about 55 % of the gap** between local-only and centralized training on the all-cells
  task.
- **Fine-tuning gives the best early warning**: it warns of as many new degradations as the centralized
  model.
- **Plain FedAvg is not enough.** On early warning it is worse than each site training alone.
- **A lesson about validation.** Fine-tuning looked almost as good as centralized on the validation
  window (0.53 vs 0.54) but did worse on test (0.435). It over-fits each site's own history. IRAT shows it
  most: IRAT breaches nearly stopped in 2026 on the sites that used to have them. One validation window
  was not enough to see this.

![Per-site comparison: local-only vs federated + fine-tune](figures/21_fl_per_site.png)

**Who gains?** The federated + fine-tuned model beats the site's own model on **17 of 19 sites**.
Mid-sized sites gain most. The largest site does not gain: it has enough data on its own.

### Communication

A site uploads 3–4 MB per training run (24–32 rounds × 128 KB). For the daily aggregates used here,
shipping the data itself would be cheaper (about 0.4 MB per site). So **on this data the case for FL is
confidentiality, not bandwidth.** On the source data, 15-minute counters with thousands of counters per
cell, raw data would reach gigabytes per site while the model traffic stays the same.

### Differential privacy

FL keeps raw data local, but model updates can still leak information. **DP-FedAvg** [17] clips each
site's update to a maximum size and adds Gaussian noise to the average. This gives a site-level
(ε, δ) guarantee, which I computed with Rényi differential privacy [18], δ = 10⁻³.

| Noise multiplier | ε | Mean PR-AUC (all cells) |
|---|---|---|
| None (no clipping) | ∞ | 0.391 |
| 0 (clipping only) | ∞ | 0.394 |
| 0.5 | 84 | 0.284 |
| 1 | 30 | 0.142 |
| 2 | 12 | 0.106 |
| 4 | 5.3 | 0.076 |

Clipping is free. **Any useful level of noise destroys the model.** The noise on the average shrinks as
1 / (number of sites), and site-level DP is designed for thousands of participants, not 19. With so few
sites, the practical protections are **secure aggregation** [19] (the server only sees the sum of
updates) and contracts.

### Running it in Flower

The same client training code is wrapped in a **Flower** [20] `ClientApp` (one SuperNode per site) and
a `ServerApp` running Flower's FedProx strategy. In Flower's simulation runtime with 19 SuperNodes, all
nodes answered every round with no failures, and validation loss decreased. The full study (about 20
federated trainings) used an in-process engine with the same maths, because it is deterministic and much
faster on one machine.

## 13. The dashboard

All of this is useless if the team cannot use it. I built a **Streamlit** dashboard that replays the
test period day by day. You pick a date and see what the models produced that evening, using only data
up to that day and models that never saw it:

- **Alerts:** the new-risk list (healthy cells) or the all-cells list, ranked by probability or by
  impact, with the likely action if the breach happens and the top three SHAP reasons in plain words.
- **Incidents:** active incidents with scope, suggested action, probability of lasting 3 days or more,
  and a "dispatch now / wait one day" recommendation with an adjustable threshold. A monitoring list
  shows recently fixed problems to watch for relapse.
- **Cell drill-down:** the KPI against its threshold, breaches and detected level shifts, the model's
  risk history, and the 7-day traffic forecast with its range.
- **Network:** a per-site breach heatmap and the network-wide shifts detected so far.
- **Evaluation mode:** reveals what actually happened in the next 7 days, to judge the alerts.

## 14. Limitations

- **The thresholds are not the contractual ones.** They are percentiles of the network's own past.
  Results were re-run at 1 %, 2 % and 5 % tails, but real SLA values could change the picture.
- **Daily data only.** The source is 15-minute counters. Busy-hour problems and intra-day effects, such
  as Ramadan night traffic, are invisible in daily aggregates.
- **Part of the network.** 19 sites, not the whole country.
- **No trouble tickets.** Remote vs field triage is rule-based. Change points say *that* a KPI shifted,
  not *why*. Nothing here is validated against what the team actually did.
- **Few events.** Each 28-day test window holds tens to a few hundred new degradations per KPI, so
  results vary a lot between windows.
- **Simulated federation.** All clients ran on one machine. FL settings were tuned on one validation
  window, which over-rated fine-tuning.
- **Calendar.** Some Islamic holiday dates are unverified (±1 day), and the traffic unit ("Gb") is as
  exported.

## 15. Perspectives

- **Use the 15-minute data.** Busy-hour KPIs and intra-day patterns would likely make the models sharper,
  especially for load-related breaches.
- **Learn from tickets.** With real trouble tickets, triage could become a supervised model, and
  change points could be matched to real interventions.
- **Root cause.** The two KPI clusters (accessibility and retainability) suggest a next step: explain
  *which* subsystem failed, not just *that* a KPI broke, for example with alarms and configuration
  history.
- **Real federation.** Run Flower across real separate environments with secure aggregation, and explore
  federation across operators rather than sites, where the confidentiality argument is strongest.
- **Better personalization.** Fine-tuning over-fitted. Methods that share most of the model and adapt a
  small part per site, or regularized fine-tuning, are worth testing, with validation on several windows.
- **Close the loop.** Measure in practice how many breaches are avoided, how many field trips are saved,
  and whether the team trusts the explanations.

---

## References

[1] 3GPP TS 32.450, *Telecommunication management; Key Performance Indicators (KPI) for Evolved Universal
Terrestrial Radio Access Network (E-UTRAN): Definitions*.

[2] 3GPP TS 32.425, *Telecommunication management; Performance Management (PM); Performance measurements
Evolved Universal Terrestrial Radio Access Network (E-UTRAN)*.

[3] L. J. Tashman, "Out-of-sample tests of forecasting accuracy: an analysis and review," *International
Journal of Forecasting*, 16(4), 2000.

[4] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when
evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, 10(3), 2015.

[5] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 2017.

[6] K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine
translation," *EMNLP*, 2014.

[7] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.

[8] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for
trees," *Nature Machine Intelligence*, 2(1), 2020.

[9] Y. Romano, E. Patterson and E. Candès, "Conformalized quantile regression," *NeurIPS*, 2019.

[10] R. Killick, P. Fearnhead and I. A. Eckley, "Optimal detection of changepoints with a linear
computational cost," *Journal of the American Statistical Association*, 107(500), 2012.

[11] C. Truong, L. Oudre and N. Vayatis, "Selective review of offline change point detection methods,"
*Signal Processing*, 167, 2020.

[12] B. McMahan et al., "Communication-efficient learning of deep networks from decentralized data,"
*AISTATS*, 2017.

[13] P. Kairouz et al., "Advances and open problems in federated learning," *Foundations and Trends in
Machine Learning*, 14(1–2), 2021.

[14] T. Li et al., "Federated optimization in heterogeneous networks," *MLSys*, 2020.

[15] T.-M. H. Hsu, H. Qi and M. Brown, "Measuring the effects of non-identical data distribution for
federated visual classification," *arXiv:1909.06335*, 2019.

[16] S. J. Reddi et al., "Adaptive federated optimization," *ICLR*, 2021.

[17] H. B. McMahan, D. Ramage, K. Talwar and L. Zhang, "Learning differentially private recurrent
language models," *ICLR*, 2018.

[18] I. Mironov, "Rényi differential privacy," *IEEE Computer Security Foundations Symposium*, 2017.

[19] K. Bonawitz et al., "Practical secure aggregation for privacy-preserving machine learning," *ACM CCS*,
2017.

[20] D. J. Beutel et al., "Flower: A friendly federated learning research framework," *arXiv:2007.14390*,
2020.
