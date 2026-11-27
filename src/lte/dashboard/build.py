"""Precompute everything the dashboard shows into data/processed/dashboard/ (gitignored).

    uv run python -m lte.dashboard.build

The dashboard replays the backtest period (Oct 2025 - Apr 2026) as if it were live:
for each day it shows what the models produced *that evening*, using only out-of-fold
predictions (each fold's models never saw that fold's test days).

Inputs: outputs of Phases 1-4 in data/processed/. Explanations (SHAP) exist for the last
fold only, because that is the fold whose models were saved; for earlier days the
dashboard shows the alert without reasons.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from lte.backtest import make_folds
from lte.config import KPIS, PROCESSED, load_sla_config
from lte.features import build_features
from lte.fixes import network_events
from lte.labels import make_labels
from lte.triage import triage_rule

OUT = PROCESSED / "dashboard"
MODELS = PROCESSED / "models"

KPI_NAMES = {"availability": "Availability", "erab_drop": "E-RAB drop", "erab_estab_sr": "E-RAB estab. SR",
             "intra_ho_sr": "Intra-freq HO SR", "irat_ho_sr": "IRAT HO SR", "rrc_sr": "RRC setup SR",
             "s1_sr": "S1 setup SR", "ue_ctx_abn_rel": "UE ctx abnormal rel.", "any": "any KPI",
             "traffic": "DL traffic"}
SUFFIX = {"now": "level today", "m7": "7-day level", "m28": "28-day level", "min7": "worst day of the week",
          "std7": "7-day volatility", "trend": "7- vs 28-day trend", "z": "today vs 28-day norm",
          "breach": "breaching today", "cnt7": "breach days, last 7 d", "cnt28": "breach days, last 28 d",
          "cnt90": "breach days, last 90 d", "days_since": "days since last breach", "run": "current breach run"}
SPECIAL = {"traffic_share_in_sector__m7": "share of sector traffic (7 d)",
           "traffic_share_in_sector__trend": "sector traffic share trend",
           "site__cells_breaching_now": "other site cells breaching today",
           "site__cells_breaching_7d": "site cells breaching (7-day avg)",
           "is_down__cnt7": "outage days, last 7 d", "is_down__cnt28": "outage days, last 28 d",
           "is_partial_outage__cnt7": "partial-outage days, last 7 d",
           "is_partial_outage__cnt28": "partial-outage days, last 28 d",
           "band_b3": "Band 3 cell", "dow": "day of week", "is_ramadan": "Ramadan",
           "holiday_next7": "holiday in the next 7 days", "ramadan_next7": "Ramadan days ahead"}


def describe(feature: str) -> str:
    """Readable name for a feature, e.g. 'erab_drop__trend' -> 'E-RAB drop: 7- vs 28-day trend'."""
    if feature in SPECIAL:
        return SPECIAL[feature]
    parts = feature.split("__")
    if parts[0] == "twin":
        return f"sector twin: {KPI_NAMES.get(parts[1], parts[1])} breach days, last 7 d"
    return f"{KPI_NAMES.get(parts[0], parts[0])}: {SUFFIX.get(parts[1], parts[1])}"


def _reasons(booster: lgb.Booster, X: pd.DataFrame, top: int = 3) -> list[str]:
    """Top features pushing each row's risk up (LightGBM's built-in TreeSHAP)."""
    contrib = booster.predict(X[booster.feature_name()], pred_contrib=True)[:, :-1]
    names = np.array([describe(f) for f in booster.feature_name()])
    order = np.argsort(-contrib, axis=1)[:, :top]
    return ["; ".join(n for n, c in zip(names[o], contrib[i, o]) if c > 0) for i, o in enumerate(order)]


def build() -> None:
    cfg = load_sla_config()
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg)
    thr = labels.attrs["thresholds"]
    folds = make_folds(panel["date"].min(), panel["date"].max(), horizon=cfg["labels"]["horizon_days"])
    OUT.mkdir(parents=True, exist_ok=True)

    # --- alerts: out-of-fold LightGBM per KPI, both lists -------------------------------
    p2 = pd.read_parquet(PROCESSED / "phase2_preds_main.parquet")
    p2 = p2[p2["model"].isin(["lgbm[y7]", "lgbm[onset]"]) & p2["target"].isin(KPIS)]
    p2["task"] = p2["model"].map({"lgbm[y7]": "y7", "lgbm[onset]": "onset7"})
    alerts = (p2.pivot_table(index=["cell", "date", "fold", "target"], columns="task", values="score")
              .reset_index().rename(columns={"y7": "p_breach7", "onset7": "p_onset7"}))
    alerts.columns.name = None
    clear = cfg["labels"]["onset_clear_days"]
    lab = []
    for k in KPIS:
        b = labels[f"breach__{k}"]
        g = b.groupby(labels["cell"])
        # healthy = observed clean on the last `clear` days, known at the end of day t (no future labels)
        healthy = pd.concat([g.shift(h) == 0 for h in range(clear)], axis=1).all(axis=1)
        lab.append(pd.DataFrame({"cell": labels["cell"], "date": labels["date"], "target": k,
                                 "breach_today": b, "healthy": healthy,
                                 "outcome_y7": labels[f"y7__{k}"]}))  # what happened next: evaluation only
    alerts = alerts.merge(pd.concat(lab, ignore_index=True), on=["cell", "date", "target"], how="left")

    # traffic at risk over the next 7 days (Phase 3 forecast, out-of-fold)
    fc = pd.read_parquet(PROCESSED / "phase3_forecast.parquet")
    tr = fc.groupby(["cell", "origin"]).agg(traffic_7d=("lgbm", "sum"), traffic_7d_lo=("cqr_p10", "sum"),
                                            traffic_7d_hi=("cqr_p90", "sum")).reset_index()
    alerts = alerts.merge(tr.rename(columns={"origin": "date"}), on=["cell", "date"], how="left")

    # likely action if the breach happens: scope from which neighbours are also at risk
    meta = panel.drop_duplicates("cell").set_index("cell")[["site", "sector", "band"]]
    alerts = alerts.join(meta, on="cell")
    hi = alerts["p_breach7"] >= 0.5
    at_risk = alerts[hi].groupby(["date", "target", "site"])["cell"].agg(set)
    twin_of = {c: f"{r.site}_S{r.sector}_{'B3' if r.band == 'B1' else 'B1'}" for c, r in meta.iterrows()}

    def scope(r):
        cells = at_risk.get((r.date, r.target, r.site), set())
        if len(cells) >= 4:
            return "site"
        if twin_of[r.cell] in cells and r.cell in cells:
            return "sector"
        return "cell"

    alerts["likely_scope"] = [scope(r) for r in alerts.itertuples()]
    act = [triage_rule(k, s, False) for k, s in zip(alerts["target"], alerts["likely_scope"])]
    alerts["likely_action"] = [a for a, _ in act]
    alerts["action_reason"] = [r for _, r in act]

    # --- SHAP reasons, last fold only ---------------------------------------------------
    f5 = folds[-1]
    X = build_features(panel, labels, thr)
    in5 = panel["date"].between(f5.test_start, f5.test_end).to_numpy()
    key5 = panel.loc[in5, ["cell", "date"]].reset_index(drop=True)
    rs = []
    for task, col in [("y7", "reasons_breach7"), ("onset", "reasons_onset7")]:
        for k in KPIS:
            b = lgb.Booster(model_file=str(MODELS / f"lgbm_{task}_{k}_fold5.txt"))
            rs.append(key5.assign(target=k, col=col, text=_reasons(b, X[in5])))
    rs = pd.concat(rs).pivot_table(index=["cell", "date", "target"], columns="col", values="text",
                                   aggfunc="first").reset_index()
    rs.columns.name = None
    alerts = alerts.merge(rs, on=["cell", "date", "target"], how="left")
    alerts.to_parquet(OUT / "alerts.parquet", index=False)

    # --- KPI series for the cell view ---------------------------------------------------
    keep = ["cell", "site", "sector", "band", "date", *KPIS, "dl_traffic", "is_down", "is_partial_outage"]
    series = panel[keep].copy()
    for k in KPIS:
        series[f"breach__{k}"] = labels[f"breach__{k}"].to_numpy()
    series.to_parquet(OUT / "kpi_series.parquet", index=False)
    fc.rename(columns={"origin": "date"})[["cell", "date", "h", "target_date", "actual", "lgbm", "cqr_p10",
                                           "cqr_p90"]].to_parquet(OUT / "forecast.parquet", index=False)

    # --- incidents with out-of-fold persistence probability ------------------------------
    inc = pd.read_parquet(PROCESSED / "phase4_incidents.parquet")
    pp = pd.read_parquet(PROCESSED / "phase4_persistence_preds.parquet")
    pp = pp[pp["model"] == "lgbm"][["incident", "score"]].rename(columns={"score": "p_persist"})
    inc.merge(pp, on="incident", how="left").to_parquet(OUT / "incidents.parquet", index=False)

    cps = pd.read_parquet(PROCESSED / "phase4_changepoints.parquet")
    cps.to_parquet(OUT / "changepoints.parquet", index=False)
    ev = network_events(cps, sorted(panel["cell"].unique()), pd.DatetimeIndex(sorted(panel["date"].unique())))
    ev.to_parquet(OUT / "network_events.parquet", index=False)

    meta_out = {"thresholds": {k: list(v) for k, v in thr.items()}, "kpi_names": KPI_NAMES,
                "first_date": str(alerts["date"].min().date()), "last_date": str(alerts["date"].max().date()),
                "explained_from": str(f5.test_start.date())}
    (OUT / "meta.json").write_text(json.dumps(meta_out, indent=1))
    print(f"alerts {alerts.shape}, series {series.shape}, incidents {len(inc)}, change points {len(cps)}")


if __name__ == "__main__":
    build()
