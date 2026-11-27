# Federated SLA-breach early warning for LTE RAN

Predict which LTE cells will breach their SLA KPI thresholds in the next 7 days, explain
why, suggest whether the fix is remote (configuration) or on-site (technician), and train
the model with **federated learning** so each site keeps its own data.

Built on real daily KPIs from an LTE network: 19 eNodeBs × 3 sectors × 2 bands = 114
cells, 600 days (Aug 2024 – Apr 2026). The raw data is not included in this repository.

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Environment, anonymization, project structure | ✅ |
| 1 | Cleaning, SLA labels, leakage-safe backtest, EDA | ✅ |
| 2 | Centralized breach prediction (persistence → LightGBM → GRU), SHAP | ✅ |
| 3 | Traffic forecast + impact-weighted alert ranking | ✅ |
| 4 | Action triage (remote vs field) + fix detection | ✅ |
| 5 | Federated learning, one client per site (Flower) | ⏳ |
| 6 | Dashboard | ⏳ |

## Quick start

```bash
uv sync                                   # Python 3.12 environment
cp /path/to/data.xlsx data/raw/data.xlsx  # raw export (not in git)
uv run python -m lte.pipeline             # -> data/processed/{panel,labels}.parquet
uv run pytest                             # leakage, label and cleaning tests
uv run jupytext --to ipynb --set-kernel lte-kpis --execute notebooks/01_eda.py
uv run python -u -m lte.train_phase2      # Phase 2 experiments (~50 min on 4 CPU cores)
uv run python -m lte.train_phase2 --percentile 5 --tag p5 --models baselines lgbm   # threshold sensitivity
uv run jupytext --to ipynb --set-kernel lte-kpis --execute notebooks/02_breach_model.py
uv run python -u -m lte.train_phase3      # Phase 3 forecast + impact ranking (~3 min; needs Phase 2 preds)
uv run jupytext --to ipynb --set-kernel lte-kpis --execute notebooks/03_traffic_impact.py
uv run python -u -m lte.train_phase4      # Phase 4 triage, persistence model, change points (~1 min)
uv run jupytext --to ipynb --set-kernel lte-kpis --execute notebooks/04_triage_fixes.py
```

(First time: `uv run python -m ipykernel install --sys-prefix --name lte-kpis`.)

## Layout

```
configs/sla.yaml        SLA thresholds, label and outage settings
src/lte/
  load.py               raw Excel -> typed DataFrame
  anonymize.py          site/cell IDs -> SITE_07_S2_B3 (mapping kept in data/private/)
  clean.py              complete cell x day panel, outage + anomaly masking
  labels.py             thresholds, breach flags, y7 / onset7 labels
  backtest.py           rolling-origin folds with a label-horizon gap
  holidays.py           Algerian calendar (weekend, holidays, Ramadan)
  features.py           139 leak-free tabular features (headroom, trends, breach history, twin/site)
  models/tabular.py     baselines, logistic regression, LightGBM
  models/gru.py         multi-task GRU over 28-day sequences (all 9 targets in one network)
  evaluate.py           PR-AUC, alert-budget recall, onset-event warning rate and lead time
  train_phase2.py       rolling-origin experiment runner
  forecast.py           1-7 day traffic forecast rows (log ratio to the cell's level), baselines, WAPE
  train_phase3.py       forecast backtest, conformal intervals, impact-weighted ranking
  triage.py             breach episodes -> incidents, scope, remote/field/escalate rules, persistence features
  fixes.py              change points (PELT), injection test, network events, relapse curve
  train_phase4.py       Phase 4 runner
  plotting.py           shared chart style
notebooks/01_eda.py     EDA (jupytext; .ipynb is generated)
notebooks/02_breach_model.py  Phase 2 results, SHAP, sensitivity
notebooks/03_traffic_impact.py  Phase 3 forecast accuracy, intervals, impact ranking
notebooks/04_triage_fixes.py    Phase 4 triage, dispatch timing, relapse, change points
reports/phase2..4/      metrics tables (CSV)
reports/figures/        exported charts
tests/                  unit tests
```

## Data and labels

**KPIs (daily, per cell):** availability, E-RAB drop, E-RAB establishment SR, intra-freq
HO SR (site-level), IRAT HO SR, RRC setup SR, S1 setup SR, UE context abnormal release,
DL traffic volume.

**Cell naming.** Suffixes R/S/T are Band 1 (EARFCN 126, 2100 MHz), M/N/O are Band 3
(EARFCN 1680, 1800 MHz). Sector pairs R↔M, S↔N, T↔O were *inferred from the data*:
107 of 108 two-cell site outages hit exactly one of these pairs.

**Cleaning.**
- Cell fully down (availability = 0): quality KPIs undefined; traffic masked.
- Partial outage (availability < 99): quality KPIs kept (they look normal), traffic masked
  as a forecasting target.
- Network-wide traffic collapse with all cells up (17–18 Jan 2026): traffic masked.

**Labels** (`src/lte/labels.py`):
- `breach__k`: KPI *k* breaches its threshold today.
- `y7__k`: any breach in the next 7 days.
- `onset7__k`: same, only for cells clean for the last 3 days (early warning *before* a
  degradation starts, the hard and useful case).

**Backtest.** 6 consecutive 28-day test folds (Oct 2025 – Apr 2026). Training stops
`horizon + 1` days before each test window so no training label sees test-period outcomes.

## Key EDA findings

- Traffic +18.7 % over the period; Friday peak (+7 %); Eid al-Adha −13 %.
- Band 3 (1800 MHz) breaches 2–4× more often than Band 1 on most quality KPIs.
- Breaches are concentrated: 2–3 cells hold half of all E-RAB / RRC / IRAT breach days.
- Most breach episodes last one day, but chronic cells stay in breach for months.
- Availability breaches are often whole-site (36 %): field work. Quality breaches are mostly
  single-cell (63–82 %): remote configuration first.
- KPIs form two clusters, accessibility (E-RAB estab./RRC/S1) and retainability
  (E-RAB drop/UE ctx release); traffic is barely related to quality.

## Phase 2 results: early warning on healthy cells (onset7)

Pooled over 6 rolling test folds (Oct 2025 – Apr 2026). "Warned" = share of new degradations
where the cell appeared on a daily list of the 5 highest-risk healthy cells in the 7 days before.

| KPI | Base rate | Best baseline PR-AUC | Best model PR-AUC | Folds won | Warned (baseline → model) | Median lead |
|---|---|---|---|---|---|---|
| E-RAB drop | 1.8 % | 0.12 | **0.26** (LightGBM) | 6/6 | 55 % → **75 %** | 6 d |
| UE ctx abnormal release | 2.2 % | 0.16 | **0.27** (LightGBM) | 5/6 | 58 % → **68 %** | 7 d |
| IRAT HO SR | 1.0 % | 0.13 | **0.47** (LightGBM) | 4/6 | 57 % → **76 %** | 5.5 d |
| RRC setup SR | 2.9 % | 0.37 | **0.42** (LightGBM) | 4/6 | 73 % → **76 %** | 6 d |
| S1 setup SR | 7.6 % | 0.23 | 0.28 (LightGBM) | 5/6 | 37 % → 42 % | 4 d |
| Availability | 9.1 % | **0.19** | 0.17 | 2/6 | no gain: outages are sudden | |

- **Where ML helps:** retainability and mobility KPIs (E-RAB drop, UE context release, IRAT), which
  degrade gradually. SHAP shows 53–79 % of the signal is the KPI *sliding towards its threshold*
  (7/28-day headroom level and trend) before it crosses.
- **Where it does not:** availability (power/transmission failures are sudden) and a pooled
  "any KPI" label. The product should be per-KPI alerts.
- **GRU** (one network, 9 KPIs) is within 0.055 PR-AUC of LightGBM on every all-cells target and
  better on two, so it is a credible model to federate in Phase 5.
- **Rejected hypothesis:** Band-3 traffic share does not explain Band-3 RRC degradation
  (within-cell correlation ≈ 0).
- Conclusions hold with the SLA tail at 1 %, 2 % and 5 %. Fold-to-fold spread is large
  (few events per 28-day window), so differences under ~0.03 PR-AUC are not meaningful.

## Phase 3 results: traffic forecast and impact-weighted alerts

**Forecast** (daily DL traffic per cell, 1–7 days ahead, one global LightGBM, same 6 folds):

| | Same weekday last week | Mean of 4 same weekdays | 28-day median | **LightGBM** |
|---|---|---|---|---|
| WAPE, all horizons | 11.8 % | 11.3 % | 11.6 % | **9.7 %** |
| WAPE, 1 day ahead | 11.7 % | 11.2 % | 11.0 % | **8.5 %** |
| WAPE, 7 days ahead | 11.9 % | 11.3 % | 12.1 % | **10.5 %** |
| WAPE, Ramadan days | 10.8 % | 10.3 % | 10.2 % | **7.9 %** |

- 14 % lower error than the best baseline overall, 23 % on Ramadan days (the calendar features know the
  Ramadan day; lag baselines lag). Barely better around Eid: one Eid al-Fitr in the training data.
- **Calibrated 80 % interval:** raw 10/90 % quantile models cover only 75 %; conformalized quantile
  regression (CQR) on the inner validation window brings it to **80.0 %**.

**Impact ranking.** Score = P(breach in 7 d) × forecast traffic over those 7 days. On the new-risk list
(top 5 healthy cells/day), the share of breach-affected traffic captured rises on most KPIs, e.g.
availability 14 → 23 %, S1 26 → 32 %, E-RAB estab. 37 → 40 %, at a cost of 2–5 points of incident recall
on E-RAB drop, UE context release, RRC and S1. Choosing between the two is an operational decision
(count of incidents vs traffic affected).

**Honest negative:** ranking by P × *current* traffic level gives the same result as P × forecast.
Over a week, impact is decided by cell size, not by next week's fluctuation. The forecast's value is the
day-level "Gb at risk" and the interval, not the ranking.

## Phase 4 results: triage, dispatch timing, fix detection

**Incidents and triage.** 3,749 cell-level breach episodes merge into 2,117 incidents (cells of a site
breaking together = one ticket). Rules on breach *scope* (cell / band / sector / site / network) assign
an action: **75 % remote, 23 % field, 2.5 % escalate**. There are no trouble tickets, so the rules are
standard RAN practice kept in one editable function, not labels learned from the operator.

**Should a technician go today?** 55 % of field incidents clear within a day. A model scored on the
first day predicts whether an incident will last ≥ 3 days:

| | PR-AUC (base rate 0.25) | Self-clearing incidents held, acting on 90 % of persistent ones day 1 |
|---|---|---|
| KPI base rate | 0.29 | 14 % |
| Site's own history | 0.35 | 27 % (0 % at 95 %: tied scores) |
| **LightGBM** | **0.53** | 23 % (47 % at 80 % sensitivity) |

Strongest signal: how chronic the cell already is (breach days in the last 28 days).

**When to close a ticket.** 73 % of persistent problems relapse within 14 days; after 7 clean days a
third still do, after 10 days 21 %. Keep tickets in monitoring for ~10 clean days.

**Fix and change detection** (PELT change points on KPI headroom, `ruptures`):
- Validated by injecting synthetic steps into the real series: 2σ steps found 67 % of the time,
  3σ steps 90 %, usually within a day.
- 44 % of long degradations (≥ 7 days) end with an improving step (6 % expected by chance): the
  signature of an intervention rather than a drift.
- 16 network-wide level shifts, thresholded with a permutation test. Largest: S1 setup success improved
  on 64 cells across all 19 sites on 20 Oct 2024 (a core/transport-side change); RRC setup degraded on
  26 cells on 31 Mar 2026.

## Assumptions & limitations

- **SLA thresholds are not the contractual ones.** They are baseline percentiles
  (worst 2 % over the first 6 months; availability fixed at 99.5 %). Results are re-run at
  1 % and 5 % tails. No public ARPCE thresholds for OSS counters were found.
- **Daily aggregates only.** The source produces 15-minute counters; busy-hour behaviour
  and intra-day effects (e.g. Ramadan night traffic) are invisible here.
- **Partial network.** 19 sites, not the whole country.
- **Remote-vs-field triage is rule-based**, derived from breach scope, not from real trouble
  tickets; change points show *that* a level shifted, not *why*.
- **Federated clients are simulated** (one per site) on a single machine.
- Some Islamic holiday dates are unverified (±1 day); see `src/lte/holidays.py`.
- Traffic unit is as exported ("Gb"); not confirmed whether gigabits or gigabytes.

## Data confidentiality

The raw export, processed data and ID mapping live under `data/`, which is gitignored.
Before making this repository public, decide whether aggregate figures and notebook
outputs (anonymized) are acceptable to share, or publish with a synthetic dataset instead.
