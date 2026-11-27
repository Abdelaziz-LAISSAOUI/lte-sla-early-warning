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
| 2 | Centralized breach prediction (persistence → LightGBM → GRU), SHAP | ⏳ |
| 3 | Traffic forecast + impact-weighted alert ranking | ⏳ |
| 4 | Action triage (remote vs field) + fix detection | ⏳ |
| 5 | Federated learning, one client per site (Flower) | ⏳ |
| 6 | Dashboard | ⏳ |

## Quick start

```bash
uv sync                                   # Python 3.12 environment
cp /path/to/data.xlsx data/raw/data.xlsx  # raw export (not in git)
uv run python -m lte.pipeline             # -> data/processed/{panel,labels}.parquet
uv run pytest                             # leakage, label and cleaning tests
uv run jupytext --to ipynb --set-kernel lte-kpis --execute notebooks/01_eda.py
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
  plotting.py           shared chart style
notebooks/01_eda.py     EDA (jupytext; .ipynb is generated)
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

## Assumptions & limitations

- **SLA thresholds are not the contractual ones.** They are baseline percentiles
  (worst 2 % over the first 6 months; availability fixed at 99.5 %). Results are re-run at
  1 % and 5 % tails. No public ARPCE thresholds for OSS counters were found.
- **Daily aggregates only.** The source produces 15-minute counters; busy-hour behaviour
  and intra-day effects (e.g. Ramadan night traffic) are invisible here.
- **Partial network.** 19 sites, not the whole country.
- **Remote-vs-field labels will be rule-based**, derived from breach scope, not from real
  trouble tickets.
- **Federated clients are simulated** (one per site) on a single machine.
- Some Islamic holiday dates are unverified (±1 day); see `src/lte/holidays.py`.
- Traffic unit is as exported ("Gb"); not confirmed whether gigabits or gigabytes.

## Data confidentiality

The raw export, processed data and ID mapping live under `data/`, which is gitignored.
Before making this repository public, decide whether aggregate figures and notebook
outputs (anonymized) are acceptable to share, or publish with a synthetic dataset instead.
