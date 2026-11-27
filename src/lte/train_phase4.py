"""Phase 4: action triage (remote / field / escalate), dispatch timing, fix detection.

    uv run python -m lte.train_phase4

1. Breach episodes -> incidents (one per problem), scope, rule-based triage.
2. "Will this incident persist?" model, scored on the incident's first day, on the same
   rolling folds as Phase 2: lets the team hold a technician for incidents likely to clear.
3. Relapse curve: how many clean days before a fix can be trusted.
4. Change points (validated by synthetic injection): step-like fixes and network-wide shifts.

Writes tables to reports/phase4/ and episode/incident data to data/processed/ (gitignored).
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from lte.backtest import make_folds
from lte.config import PROCESSED, QUALITY_KPIS, ROOT, load_sla_config
from lte.evaluate import score_metrics
from lte.features import headroom
from lte.fixes import detect_all, injection_test, network_events, relapse_curve
from lte.labels import make_labels
from lte.models.tabular import fit_logreg
from lte.triage import PERSIST_DAYS, add_scope, episodes, incident_features, incidents

REPORTS = ROOT / "reports" / "phase4"
BETA = 8.0
CP_KPIS = [k for k in QUALITY_KPIS if k != "intra_ho_sr"]  # site-level KPI: one series per site, skip
PERSIST_LGBM = {
    "objective": "binary", "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
    "verbose": -1, "num_threads": 4, "seed": 7, "deterministic": True, "force_row_wise": True,
}
PERSIST_ROUNDS = 300


def scaled_headroom(panel, thresholds, ref_period) -> dict[str, pd.DataFrame]:
    hr = headroom(panel, thresholds)
    in_ref = panel["date"].between(pd.Timestamp(ref_period["start"]), pd.Timestamp(ref_period["end"]))
    out = {}
    for k in CP_KPIS:
        q75, q25 = np.nanpercentile(hr.loc[in_ref, k], [75, 25])
        s = hr[k] / max(q75 - q25, 1e-3)
        out[k] = pd.DataFrame({"date": panel["date"], "cell": panel["cell"], "v": s}).pivot(
            index="date", columns="cell", values="v")
    return out


def run_persistence(inc: pd.DataFrame, F: pd.DataFrame, folds) -> pd.DataFrame:
    y = (inc["duration"] >= PERSIST_DAYS).astype(float)
    known = ~(inc["censored"] & (inc["duration"] < PERSIST_DAYS))
    out = []
    for f in folds:
        # an incident's label is resolved PERSIST_DAYS - 1 days after it starts
        tr = known & (inc["start"] <= f.test_start - pd.Timedelta(days=PERSIST_DAYS))
        te = known & inc["start"].between(f.test_start, f.test_end)
        if te.sum() == 0:
            continue
        Xtr, Xte = F[tr], F[te]
        kpi_rate = y[tr].groupby(inc.loc[tr, "kpi"]).mean()
        prior = inc.loc[te, "kpi"].map(kpi_rate).fillna(y[tr].mean()).to_numpy()
        hist = Xte["site_kpi_persist_rate"].fillna(pd.Series(prior, index=Xte.index)).to_numpy()
        lr = fit_logreg(Xtr, y[tr].to_numpy())
        gbm = lgb.train(PERSIST_LGBM, lgb.Dataset(Xtr, y[tr]), PERSIST_ROUNDS)
        scores = {"KPI base rate": prior, "site history": hist,
                  "logreg": lr.predict_proba(Xte)[:, 1], "lgbm": gbm.predict(Xte)}
        for m, s in scores.items():
            out.append(inc.loc[te, ["incident", "kpi", "action", "scope", "start", "duration"]].assign(
                fold=f.k, model=m, score=s, y=y[te].to_numpy()))
    return pd.concat(out, ignore_index=True)


def hold_curve(d: pd.DataFrame, sensitivities=(0.8, 0.9, 0.95)) -> dict:
    """Share of transient incidents that can wait one day while still dispatching at once
    on at least `sens` of the persistent ones (pooled over folds)."""
    r = {}
    pos = np.sort(d.loc[d["y"] == 1, "score"].to_numpy())
    neg = d.loc[d["y"] == 0, "score"].to_numpy()
    for s in sensitivities:
        thr = pos[int(np.floor((1 - s) * len(pos)))]  # flag score >= thr -> >= s of positives
        r[f"transient held @ {int(s * 100)}% sens."] = 100 * (neg < thr).mean()
    return r


def persistence_metrics(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, scope), d in [((m, "all"), d) for m, d in pp.groupby("model", sort=False)] + \
                         [((m, "field only"), d[d["action"] == "field"]) for m, d in pp.groupby("model", sort=False)]:
        r = {"model": m, "incidents": scope, **score_metrics(d["y"].to_numpy(), d["score"].to_numpy()),
             **hold_curve(d)}
        r["pr_auc_fold_std"] = np.nanstd([score_metrics(g["y"].to_numpy(), g["score"].to_numpy())["pr_auc"]
                                          for _, g in d.groupby("fold")])
        rows.append(r)
    return pd.DataFrame(rows)


def step_fixes(ep: pd.DataFrame, cps: pd.DataFrame, n_days: int, window: int = 7, min_duration: int = 7):
    """Persistent episodes whose end coincides with an improving change point, vs chance."""
    long = ep[(ep["duration"] >= min_duration) & ~ep["censored"] & ep["kpi"].isin(CP_KPIS)]
    imp = cps[cps["shift"] > 0]
    by = {k: g["date"].to_numpy() for k, g in imp.groupby(["cell", "kpi"])}
    hit = []
    for r in long.itertuples():
        d = by.get((r.cell, r.kpi), np.array([], dtype="datetime64[ns]"))
        hit.append(bool(np.any(np.abs((d - np.datetime64(r.end)) / np.timedelta64(1, "D")) <= window)))
    long = long.assign(step_fix=hit)
    # chance: improving change points per cell-KPI series x window length
    n_series = len(CP_KPIS) * ep["cell"].nunique()
    chance = min(1.0, len(imp) / n_series / n_days * (2 * window + 1))
    return long, chance


def run() -> None:
    cfg = load_sla_config()
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg)
    thr = labels.attrs["thresholds"]
    folds = make_folds(panel["date"].min(), panel["date"].max(), horizon=cfg["labels"]["horizon_days"])
    REPORTS.mkdir(parents=True, exist_ok=True)

    # 1. episodes, incidents, triage -----------------------------------------------------------
    ep = add_scope(episodes(panel, labels), panel, labels)
    inc, ep["incident"] = incidents(ep)
    ep.to_parquet(PROCESSED / "phase4_episodes.parquet", index=False)
    inc.to_parquet(PROCESSED / "phase4_incidents.parquet", index=False)
    tri = pd.crosstab(inc["kpi"], inc["action"], margins=True, margins_name="total")
    tri.to_csv(REPORTS / "triage_by_kpi.csv")
    dur = inc[~inc["censored"]].groupby(["action", "scope"])["duration"].agg(
        incidents="count", median_days="median",
        one_day_pct=lambda s: 100 * (s == 1).mean(), persistent_pct=lambda s: 100 * (s >= PERSIST_DAYS).mean(),
        p90_days=lambda s: s.quantile(0.9)).reset_index()
    dur.to_csv(REPORTS / "duration_by_action.csv", index=False)
    print(tri, "\n", dur.round(1).to_string(index=False), flush=True)

    # 2. will it persist? ----------------------------------------------------------------------
    F = incident_features(inc, panel, labels, thr, cfg["reference_period"])
    pp = run_persistence(inc, F, folds)
    pp.to_parquet(PROCESSED / "phase4_persistence_preds.parquet", index=False)
    pm = persistence_metrics(pp)
    pm.to_csv(REPORTS / "persistence_metrics.csv", index=False)
    print(pm.round(3).to_string(index=False), flush=True)
    gbm = lgb.train(PERSIST_LGBM, lgb.Dataset(F, (inc["duration"] >= PERSIST_DAYS).astype(float)), PERSIST_ROUNDS)
    (PROCESSED / "models").mkdir(parents=True, exist_ok=True)
    gbm.save_model(PROCESSED / "models" / "persistence_lgbm_all.txt")

    # 3. relapse curve -------------------------------------------------------------------------
    rc = relapse_curve(ep)
    rc.to_csv(REPORTS / "relapse_curve.csv", index=False)
    print(rc.round(1).to_string(index=False), flush=True)

    # 4. change points -------------------------------------------------------------------------
    W = scaled_headroom(panel, thr, cfg["reference_period"])
    series = [W[k][c].to_numpy(dtype=float) for k in ["erab_drop", "rrc_sr", "ue_ctx_abn_rel", "s1_sr"]
              for c in W[k].columns]
    inj = injection_test(series, deltas=[0.5, 1, 1.5, 2, 3], betas=[4, BETA, 16])
    inj.to_csv(REPORTS / "changepoint_injection.csv", index=False)
    print(inj.round(1).to_string(index=False), flush=True)

    cps = detect_all(W, BETA)
    cps.to_parquet(PROCESSED / "phase4_changepoints.parquet", index=False)
    ev = network_events(cps, sorted(panel["cell"].unique()), pd.DatetimeIndex(sorted(panel["date"].unique())))
    ev.to_csv(REPORTS / "network_events.csv", index=False)
    print(ev.round(1).to_string(index=False), flush=True)
    long, chance = step_fixes(ep, cps, panel["date"].nunique())
    sf = pd.DataFrame([{"persistent episodes (>=7 d, ended)": len(long),
                        "ended with an improving step %": 100 * long["step_fix"].mean(),
                        "chance %": 100 * chance}])
    sf.to_csv(REPORTS / "step_fixes.csv", index=False)
    print(sf.round(1).to_string(index=False))


if __name__ == "__main__":
    run()
