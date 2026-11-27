# Federated SLA-breach early warning for LTE RAN

A decision-support system for a RAN **optimization team**: the people who keep each cell's KPIs within
the thresholds agreed with the mobile operator, and who fix breaches either remotely (configuration) or
by sending a technician. Built on **real daily KPIs from a live LTE network**: 19 eNodeBs, 114 cells,
600 days (Aug 2024 – Apr 2026).

Every evening it answers four questions:

1. **Which cells will breach an SLA KPI in the next 7 days, and why?** Per-KPI risk models with
   plain-language SHAP explanations, including early warning for cells that look healthy today.
2. **Which alerts matter most?** Ranking by expected impact, using a 1–7 day traffic forecast with
   calibrated uncertainty.
3. **What should we do about it?** Remote vs field vs escalate triage from the breach's scope, a model
   that says whether to send a technician today or wait, and change-point detection that confirms a fix.
4. **Can we train it without pooling data?** Federated learning with one client per site, because one
   vendor team serves several operators and their data should stay apart.

Everything is evaluated on a leakage-safe rolling backtest and served in a Streamlit dashboard that
replays the test period day by day. *The raw data is under NDA and is not in this repository.*

## Highlights

| | Result |
|---|---|
| Early warning on healthy cells | LightGBM warns of **75 %** of new E-RAB drop degradations (baseline 55 %), ~6 days ahead; PR-AUC 0.12 → 0.26 |
| Traffic forecast, 1–7 days | WAPE **9.7 %** vs 11.3 % for the best baseline; conformal 80 % interval covers **80.0 %** |
| Dispatch timing | Persistence model (PR-AUC 0.53 vs 0.29) lets the team hold ~¼ of self-clearing incidents while acting on 90 % of persistent ones on day 1 |
| Fix detection | Change-point detector validated by synthetic injection; 16 network-wide shifts found, including one on **all 19 sites on the same day** |
| Federated learning | FedProx **0.473** vs 0.421 local-only vs 0.516 centralized (mean PR-AUC); federated + fine-tune beats a site's own model on **17 of 19 sites** |

Negative results are reported as findings: no gain on availability (outages are sudden), traffic forecast
adds nothing to the ranking over the current traffic level, site-level differential privacy is not viable
with 19 sites, and a hypothesis from the EDA (Band 3 load) was tested and rejected.

## How it fits together

```mermaid
flowchart LR
    A[Daily KPI export<br/>114 cells x 600 days] --> B[Clean + anonymize<br/>outage / anomaly masks]
    B --> C[SLA labels<br/>breach, y7, onset7]
    C --> D[Breach risk<br/>LightGBM, GRU, SHAP]
    B --> E[Traffic forecast<br/>LightGBM + CQR]
    D --> F[Impact ranking<br/>P x traffic at risk]
    E --> F
    C --> G[Incidents + triage<br/>remote / field / escalate]
    G --> H[Dispatch timing<br/>will it persist?]
    B --> I[Change points<br/>fix + network events]
    D --> J[Federated GRU<br/>19 sites, Flower]
    F --> K[Streamlit dashboard]
    H --> K
    I --> K
```

## Results

All results are pooled over **6 rolling test folds of 28 days (Oct 2025 – Apr 2026)**, trained only on
data before each fold. Details, charts and caveats are in the notebooks.

### 1. Breach prediction ([notebook 02](notebooks/02_breach_model.ipynb))

Early warning on cells clean for the last 3 days. "Warned" = the cell was on a daily list of the 5
highest-risk healthy cells during the week before the degradation started.

| KPI | Best baseline PR-AUC | LightGBM PR-AUC | Folds won | Warned (baseline → model) | Median lead |
|---|---|---|---|---|---|
| E-RAB drop | 0.12 | **0.26** | 6/6 | 55 % → **75 %** | 6 d |
| UE context abnormal release | 0.16 | **0.27** | 5/6 | 58 % → **68 %** | 7 d |
| IRAT HO SR | 0.13 | **0.47** | 4/6 | 57 % → **76 %** | 5.5 d |
| RRC setup SR | 0.37 | **0.42** | 4/6 | 73 % → **76 %** | 6 d |
| S1 setup SR | 0.23 | 0.28 | 5/6 | 37 % → 42 % | 4 d |
| Availability | **0.19** | 0.17 | 2/6 | no gain: outages are sudden | |

- ML helps where KPIs **degrade gradually**: SHAP attributes 53–79 % of the signal to the KPI sliding
  towards its threshold over 7–28 days.
- A multi-task GRU (one network, 9 targets) is within 0.055 PR-AUC of LightGBM and is the model federated
  below. Conclusions hold with the SLA tail at 1 %, 2 % and 5 %.

### 2. Traffic forecast and impact ranking ([notebook 03](notebooks/03_traffic_impact.ipynb))

| WAPE | Same weekday last week | Mean of 4 weekdays | 28-day median | **LightGBM** |
|---|---|---|---|---|
| All horizons | 11.8 % | 11.3 % | 11.6 % | **9.7 %** |
| 1 day / 7 days ahead | 11.7 / 11.9 % | 11.2 / 11.3 % | 11.0 / 12.1 % | **8.5 / 10.5 %** |
| Ramadan days | 10.8 % | 10.3 % | 10.2 % | **7.9 %** |

- Conformalized quantile regression fixes over-confident intervals (75 % → **80.0 %** coverage).
- Ranking alerts by P × traffic at risk captures more breach-affected traffic (availability 14 → 23 %,
  S1 26 → 32 %) at a cost of 2–5 points of incident recall. Ranking by P × the cell's *current* traffic
  does just as well, so cell size decides impact, not next week's fluctuation.

### 3. Triage, dispatch timing, fix detection ([notebook 04](notebooks/04_triage_fixes.ipynb))

- 3,749 cell-level breach episodes → **2,117 incidents** (cells breaking together = one ticket). Rules
  on breach scope assign **75 % remote, 23 % field, 2.5 % escalate**.
- **55 % of field incidents clear within a day.** A first-day persistence model (PR-AUC 0.53, base rate
  0.25) holds 23 % of self-clearing incidents at 90 % sensitivity (47 % at 80 %).
- **73 % of persistent problems relapse within 14 days**; after 10 clean days, 21 %. Close tickets after
  ~10 clean days.
- **Change points** (PELT, `ruptures`), validated by injecting synthetic steps into the real series (2σ
  steps found 67 % of the time, 3σ 90 %): 44 % of long degradations end in a step improvement (6 % by
  chance). A permutation test flags 16 network-wide shifts, e.g. S1 setup success improving on 64 cells
  across all 19 sites on 20 Oct 2024.

### 4. Federated learning, one client per site ([notebook 05](notebooks/05_federated.ipynb))

19 clients, all in every round. Sites share only model weights, label counts and binned score histograms
(enough to compute PR-AUC centrally without sharing a single label).

| Mean PR-AUC over 8 KPIs | All cells | New degradations | New degradations warned |
|---|---|---|---|
| Centralized (data pooled) | **0.516** | **0.233** | 49 % |
| Local only (each site alone) | 0.421 | 0.202 | 46 % |
| FedAvg | 0.430 | 0.186 | 45 % |
| **FedProx** (μ = 0.01) | **0.473** | 0.202 | 47 % |
| **FedAvg + per-site fine-tune** | 0.435 | **0.212** | **50 %** |

- FedProx closes ~55 % of the gap between local-only and centralized training; fine-tuning matches the
  centralized early-warning rate. Plain FedAvg is not enough.
- Federated + fine-tune beats the site's own model on 17 of 19 sites; mid-sized sites gain most.
- Site heterogeneity slows FedAvg (~24 rounds vs 3 centralized epochs). Keeping each site's optimizer
  state between rounds was the biggest fix; a one-client FedAvg run reproduces centralized training,
  ruling out a bug.
- **DP-FedAvg:** clipping is free, but any meaningful site-level ε (≈ 5–30) cuts PR-AUC from 0.39 to
  0.08–0.14 with only 19 sites. Secure aggregation is the realistic next step.
- The client code also runs as a **Flower** ClientApp/ServerApp (FedProx strategy), smoke-tested with 19
  SuperNodes in Flower's simulation runtime.

### 5. Dashboard

`streamlit run src/lte/dashboard/app.py` replays the test period: pick a date and see that evening's
alert lists (by probability or impact, with likely action and SHAP drivers), active incidents with a
dispatch recommendation, a relapse watch list, a cell drill-down (KPI vs SLA, detected level shifts, risk
history, traffic forecast) and a network heatmap. An evaluation toggle reveals what happened next.

## Methodology

**Data.** Daily per-cell KPIs: availability, E-RAB drop, E-RAB establishment SR, intra-frequency HO SR
(site-level), IRAT HO SR, RRC setup SR, S1 setup SR, UE context abnormal release, DL traffic. Bands from
EARFCN (126 = Band 1 / 2100 MHz, 1680 = Band 3 / 1800 MHz). Sector pairing across bands was inferred from
the data: 107 of 108 two-cell outages hit one of the pairs. Site and cell IDs are anonymized on load.

**Cleaning.** Full outages blank the quality KPIs; partial outages and a network-wide traffic collapse
(17–18 Jan 2026, detected with a causal rule) are masked as forecasting targets.

**Labels.** `breach` (today), `y7` (any breach in the next 7 days) and `onset7` (y7, only for cells clean
for 3 days). Thresholds = worst 2 % of a 6-month reference period (availability fixed at 99.5 %).

**Leakage control.** Rolling-origin folds with a gap of horizon + 1 days between training and test; inner
validation windows with the same gap; every feature built from trailing windows only, checked by tests
that rewrite the future and assert nothing earlier changes. All dashboard scores are out-of-fold.

**Algerian calendar.** Friday–Saturday weekend, public holidays, Ramadan day and Eid proximity as known-in-
advance features.

## Reproduce

```bash
uv sync --all-extras                        # Python 3.12; extras: fl (Flower), dashboard (Streamlit)
uv run python -m ipykernel install --sys-prefix --name lte-kpis
cp /path/to/data.xlsx data/raw/data.xlsx    # raw export (not in git)
uv run python -m lte.pipeline               # clean panel, labels, thresholds
uv run pytest                               # 35 tests
```

<details>
<summary>Experiments, notebooks and dashboard</summary>

```bash
uv run python -u -m lte.train_phase2        # breach models (~50 min on 4 cores)
uv run python -m lte.train_phase2 --percentile 5 --tag p5 --models baselines lgbm   # sensitivity (also 1)
uv run python -u -m lte.train_phase3        # traffic forecast + impact ranking (~3 min)
uv run python -u -m lte.train_phase4        # triage, persistence, change points (~1 min)
uv run python -m lte.fl.experiment tune <setup>   # FL tuning on fold 0
uv run python -m lte.fl.experiment fold <k>       # k = 0..5 (~1.3 h each on 1 core; run in parallel)
uv run python -m lte.fl.experiment report
uv run python -m lte.fl.flower_app --rounds 2     # Flower simulation smoke test
for nb in notebooks/0*.py; do uv run jupytext --to ipynb --set-kernel lte-kpis --execute "$nb"; done
uv run python -m lte.dashboard.build              # dashboard bundle (~1 min)
uv run streamlit run src/lte/dashboard/app.py
```
</details>

## Repository layout

```
configs/sla.yaml            SLA thresholds, label and outage settings
src/lte/
  load, anonymize, clean    raw export -> anonymized, complete cell x day panel
  labels, backtest          SLA labels; rolling folds with a label-horizon gap
  holidays, features        Algerian calendar; 139 leak-free tabular features
  models/                   baselines, logistic regression, LightGBM, multi-task GRU
  evaluate                  PR-AUC, alert-budget recall, warning rate and lead time
  forecast                  traffic forecast rows, baselines, WAPE
  triage, fixes             incidents, scope, triage rules, persistence; change points, relapse
  fl/                       federated engine, experiments, Flower app
  dashboard/                bundle builder and Streamlit app
  train_phase{2,3,4}        experiment runners
notebooks/                  01 EDA, 02 breach models, 03 forecast, 04 triage, 05 federated
reports/                    metrics tables (CSV) and figures
tests/                      leakage, labels, cleaning, forecast, triage, FL and dashboard tests
```

## Limitations

- **SLA thresholds are not the contractual ones** (not available): baseline percentiles, with results
  re-run at 1 % and 5 % tails.
- **Daily aggregates only.** The source counters are 15-minute; busy-hour effects are invisible here.
- **Partial network:** 19 sites, not the whole country.
- **No trouble tickets:** triage is rule-based from breach scope; change points show *that* a KPI shifted,
  not *why*.
- **Federated clients are simulated** on one machine; FL settings were tuned on one validation window,
  which over-rated per-site fine-tuning.
- Some Islamic holiday dates are unverified (±1 day); traffic unit is as exported ("Gb").

## Data confidentiality

The raw export, processed data, trained models and the ID mapping live under `data/`, which is
gitignored. Site and cell IDs in all outputs are anonymized. Before making this repository public,
confirm that the aggregate figures and notebook outputs may be shared, or publish with a synthetic
dataset instead.
