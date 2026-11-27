"""Phase 3: traffic forecast + impact-weighted alert ranking.

    uv run python -m lte.train_phase3

1. Forecast daily DL traffic per cell 1-7 days ahead on the Phase 2 rolling folds
   (baselines vs. a global LightGBM, with a 10-90 % prediction interval).
2. Re-rank the Phase 2 breach alerts by expected impact = P(breach in 7 d) x forecast
   traffic over those 7 days, and measure how much breach-affected traffic the daily
   lists capture.

Writes forecasts to data/processed/ (gitignored) and metrics to reports/phase3/.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from lte.backtest import make_folds
from lte.config import KPIS, PROCESSED, ROOT, load_sla_config
from lte.evaluate import daily_alerts
from lte.forecast import FEATURES, bias, build_forecast_rows, coverage, level_only, seasonal_naive, to_gb, wape, weekday_mean4
from lte.holidays import calendar_features
from lte.labels import make_labels
from lte.models.tabular import inner_split

REPORTS = ROOT / "reports" / "phase3"
INNER_VAL_DAYS = 56
MODELS_DIR = PROCESSED / "models"
REG_PARAMS = {
    "objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "num_threads": 4, "seed": 7, "deterministic": True, "force_row_wise": True,
}
QUANTILES = {"p10": 0.1, "p90": 0.9}


def _fit(params, X_tr, y_tr, X_val, y_val, X_full, y_full) -> tuple[lgb.Booster, lgb.Booster]:
    """Early-stop a probe on the inner validation window, refit on all training rows.
    Returns (refit, probe); the probe's validation predictions calibrate the interval."""
    dtr = lgb.Dataset(X_tr, y_tr)
    probe = lgb.train(params, dtr, 3000, valid_sets=[lgb.Dataset(X_val, y_val, reference=dtr)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    final = lgb.train(params, lgb.Dataset(X_full, y_full), max(50, int(probe.best_iteration * 1.1)))
    return final, probe


def conformal_margin(y_val, lo_val, hi_val, target: float) -> float:
    """Conformalized quantile regression (Romano et al., 2019): widen [lo, hi] by the
    margin that makes the inner-validation coverage equal to `target`."""
    e = np.maximum(lo_val - y_val, y_val - hi_val)
    n = len(e)
    return float(np.quantile(e, min(1.0, target * (1 + 1 / n))))


def run_forecast(panel: pd.DataFrame, folds) -> pd.DataFrame:
    rows = build_forecast_rows(panel)
    has_y = rows["y"].notna()
    out = []
    for f in folds:
        t0 = time.time()
        # a training row's target lies at origin + h <= train_end + 7 < test_start: no overlap
        tr = (rows["origin"] <= f.train_end) & has_y
        itr, ival = inner_split(rows["origin"], f.train_end, INNER_VAL_DAYS, 7)
        itr, ival = itr & has_y, ival & has_y
        te = rows["origin"].between(f.test_start, f.test_end)
        R = rows[te]
        pred = {"seasonal_naive": seasonal_naive(R), "weekday_mean4": weekday_mean4(R), "level": level_only(R)}
        args = (rows.loc[itr, FEATURES], rows.loc[itr, "y"], rows.loc[ival, FEATURES], rows.loc[ival, "y"],
                rows.loc[tr, FEATURES], rows.loc[tr, "y"])
        point, _ = _fit(REG_PARAMS, *args)
        pred["lgbm"] = to_gb(R, point.predict(R[FEATURES]))
        q = {name: _fit({**REG_PARAMS, "objective": "quantile", "alpha": a}, *args) for name, a in QUANTILES.items()}
        lo, hi = q["p10"][0].predict(R[FEATURES]), q["p90"][0].predict(R[FEATURES])
        pred["lgbm_p10"], pred["lgbm_p90"] = to_gb(R, lo), to_gb(R, hi)
        Xv, yv = args[2], args[3].to_numpy()
        m = conformal_margin(yv, q["p10"][1].predict(Xv), q["p90"][1].predict(Xv), 0.8)
        pred["cqr_p10"], pred["cqr_p90"] = to_gb(R, lo - m), to_gb(R, hi + m)
        if f.k == folds[-1].k:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            point.save_model(MODELS_DIR / f"forecast_lgbm_fold{f.k}.txt")
        out.append(R[["cell", "origin", "h", "target_date", "actual", "lvl"]].assign(fold=f.k, **pred))
        print(f"forecast fold {f.k}: {point.num_trees()} trees, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(out, ignore_index=True)


def forecast_metrics(fc: pd.DataFrame) -> pd.DataFrame:
    models = ["seasonal_naive", "weekday_mean4", "level", "lgbm"]
    d = fc[fc["actual"].notna()]
    cal = calendar_features(d["target_date"]).set_index("date")
    ram = d["target_date"].map(cal["is_ramadan"]).astype(bool)
    hol = d["target_date"].map(cal["is_holiday"]).astype(bool)
    scopes = [("all", d), *[(f"h={h:.0f}", g) for h, g in d.groupby("h")],
              *[(f"fold {k}", g) for k, g in d.groupby("fold")],
              ("Ramadan days", d[ram]), ("holidays", d[hol]), ("other days", d[~ram & ~hol])]
    rows = []
    for scope, sub in scopes:
        a = sub["actual"].to_numpy()
        r = {"scope": scope, "n": len(sub)}
        for m in models:
            r[f"wape_{m}"] = wape(a, sub[m].to_numpy())
        r["bias_lgbm"] = bias(a, sub["lgbm"].to_numpy())
        r["coverage_p10_p90"] = coverage(a, sub["lgbm_p10"].to_numpy(), sub["lgbm_p90"].to_numpy())
        r["coverage_cqr"] = coverage(a, sub["cqr_p10"].to_numpy(), sub["cqr_p90"].to_numpy())
        rows.append(r)
    return pd.DataFrame(rows)


# --- impact ranking ----------------------------------------------------------------
def reference_traffic(panel: pd.DataFrame) -> pd.DataFrame:
    """'Normal' demand of a cell on day d: median traffic of the 28 days before d.

    Used only as ground truth for how much traffic a breach day touches; independent of
    the forecast model so the evaluation does not reward the model for its own output.
    """
    w = panel.pivot(index="date", columns="cell", values="dl_traffic_target").sort_index()
    ref = w.shift(1).rolling(28, min_periods=7).median()
    return ref.stack(future_stack=True).rename("ref").reset_index()


def affected_traffic(panel: pd.DataFrame, labels: pd.DataFrame, kpis, horizon: int = 7) -> pd.DataFrame:
    """For each (cell, origin t) and KPI k: sum over t+1..t+h of breach_k x reference traffic."""
    ref = reference_traffic(panel)
    d = labels[["cell", "date", *[f"breach__{k}" for k in kpis]]].merge(ref, on=["cell", "date"])
    d = d.sort_values(["cell", "date"])
    out = d[["cell", "date"]].copy()
    for k in kpis:
        bt = (d[f"breach__{k}"].fillna(0) * d["ref"].fillna(0)).groupby(d["cell"])
        out[f"aff__{k}"] = sum(bt.shift(-h).fillna(0) for h in range(1, horizon + 1))
    return out


def capture(df: pd.DataFrame, k: int, weight: str, label: str, eligible: str | None) -> tuple[float, float]:
    """(traffic-weighted capture, plain recall) of the daily top-k list."""
    alert = daily_alerts(df, k, eligible)
    pool = df if eligible is None else df[df[eligible]]
    a = alert.loc[pool.index]
    w = pool[weight]
    pos = pool[label] == 1
    return float(w[a].sum() / max(w.sum(), 1e-9)), float((a & pos).sum() / max(pos.sum(), 1))


def run_impact(panel, labels, fc, preds) -> pd.DataFrame:
    exp_traffic = (fc.groupby(["cell", "origin"])["lgbm"].sum().rename("exp_traffic_7d")
                   .reset_index().rename(columns={"origin": "date"}))
    aff = affected_traffic(panel, labels, KPIS)
    level = fc[fc["h"] == 1][["cell", "origin", "lvl"]].rename(columns={"origin": "date"})
    level["level_7d"] = 7 * np.expm1(level.pop("lvl"))

    rows = []
    for task, model, k, elig in [("y7", "lgbm[y7]", 10, None), ("onset7", "lgbm[onset]", 5, "healthy")]:
        p = preds[(preds["model"] == model) & preds["target"].isin(KPIS)]
        p = p.merge(exp_traffic, on=["cell", "date"]).merge(level, on=["cell", "date"])
        for kpi, g in p.groupby("target"):
            g = g.merge(aff[["cell", "date", f"aff__{kpi}"]], on=["cell", "date"])
            g = g.merge(labels[["cell", "date", f"{task}__{kpi}"]], on=["cell", "date"])
            g["healthy"] = g[f"{task}__{kpi}"].notna()
            g = g.reset_index(drop=True)
            base = g["score"].copy()
            for rank_by, s in [("probability", base), ("p x level", base * g["level_7d"]),
                               ("p x forecast", base * g["exp_traffic_7d"])]:
                cap, rec = capture(g.assign(score=s), k, f"aff__{kpi}", f"{task}__{kpi}", elig)
                rows.append({"task": task, "kpi": kpi, "rank_by": rank_by,
                             "traffic_capture": cap, "recall": rec})
    return pd.DataFrame(rows)


def run() -> None:
    cfg = load_sla_config()
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg)
    folds = make_folds(panel["date"].min(), panel["date"].max(), horizon=cfg["labels"]["horizon_days"])
    REPORTS.mkdir(parents=True, exist_ok=True)

    fc = run_forecast(panel, folds)
    fc.to_parquet(PROCESSED / "phase3_forecast.parquet", index=False)
    fm = forecast_metrics(fc)
    fm.to_csv(REPORTS / "forecast_metrics.csv", index=False)
    with pd.option_context("display.width", 200):
        print(fm.round(4).to_string(index=False))

    preds = pd.read_parquet(PROCESSED / "phase2_preds_main.parquet")
    im = run_impact(panel, labels, fc, preds)
    im.to_csv(REPORTS / "impact_ranking.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(im.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
