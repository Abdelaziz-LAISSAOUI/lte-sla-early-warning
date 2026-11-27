"""Metrics for breach-risk scores.

Two operational views on top of PR-AUC / ROC-AUC:

* Alert budget (recall@K): each day the team reviews the K highest-risk cells. What
  share of positive labels falls inside those daily lists?
  - y7 ("will breach within 7 days"): ranked among all cells, K = 10 of 114.
  - onset7 ("currently healthy cell will start breaching"): ranked among healthy cells
    only - a separate "new risks" list, because chronic offenders are already known.

* Onset events: a breach day d on a cell that was observed clean on d-3..d-1. The event
  is *warned* if the cell appeared on the new-risk list on any of days d-7..d-1; lead time
  = days between the earliest such alert and d.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def score_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    ok = ~np.isnan(y)
    y, s = y[ok].astype(int), s[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": len(y), "pos": int(y.sum()), "base_rate": y.mean(), "pr_auc": np.nan, "roc_auc": np.nan}
    return {"n": len(y), "pos": int(y.sum()), "base_rate": y.mean(),
            "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}


def daily_alerts(df: pd.DataFrame, k: int, eligible: str | None = None) -> pd.Series:
    """Boolean: row is among the top-k scores of its date (optionally among eligible rows)."""
    pool = df if eligible is None else df[df[eligible]]
    rank = pool.groupby("date")["score"].rank(method="first", ascending=False)
    return (rank <= k).reindex(df.index, fill_value=False)


def budget_metrics(df: pd.DataFrame, label: str, k: int, eligible: str | None = None) -> dict:
    alert = daily_alerts(df, k, eligible)
    y = df[label]
    known = y.notna() if eligible is None else y.notna() & df[eligible]
    tp = (alert & (y == 1)).sum()
    return {f"recall@{k}": tp / max((known & (y == 1)).sum(), 1),
            f"precision@{k}": tp / max((alert & known).sum(), 1)}


def onset_events(breach: pd.DataFrame, clear_days: int = 3) -> pd.DataFrame:
    """(cell, date) of breach days preceded by `clear_days` observed clean days."""
    b = breach.sort_values(["cell", "date"])
    g = b.groupby("cell")["breach"]
    clean = pd.concat([g.shift(h) == 0 for h in range(1, clear_days + 1)], axis=1).all(axis=1)
    return b.loc[(b["breach"] == 1) & clean, ["cell", "date"]]


def event_warning(df: pd.DataFrame, events: pd.DataFrame, k: int, horizon: int = 7) -> dict:
    """Share of onset events warned by the healthy-cell top-k list, and lead times."""
    alert = df.loc[daily_alerts(df, k, "healthy"), ["cell", "date"]].assign(alert=True)
    first_day, last_day = df["date"].min(), df["date"].max()
    ev = events[(events["date"] - pd.Timedelta(days=horizon) >= first_day)
                & (events["date"] - pd.Timedelta(days=1) <= last_day)].copy()
    if ev.empty:
        return {"events": 0, "warned %": np.nan, "median lead (d)": np.nan}
    lead = pd.Series(0, index=ev.index)
    for h in range(1, horizon + 1):
        hit = ev.assign(date=ev["date"] - pd.Timedelta(days=h)).merge(alert, how="left", on=["cell", "date"])
        lead = np.where(hit["alert"].fillna(False).to_numpy(), h, lead)
    lead = pd.Series(lead)
    warned = lead > 0
    return {"events": len(ev), "warned %": 100 * warned.mean(),
            "median lead (d)": lead[warned].median() if warned.any() else np.nan}


def evaluate(
    preds: pd.DataFrame, labels: pd.DataFrame, *, k_all: int = 10, k_new: int = 5,
    clear_days: int = 3, horizon: int = 7,
) -> pd.DataFrame:
    """preds: cell, date, fold, target, model, score. Returns one row per (target, model, task)."""
    rows = []
    for (target, model), p in preds.groupby(["target", "model"], sort=False):
        lab = labels[["cell", "date", f"y7__{target}", f"onset7__{target}", f"breach__{target}"]]
        d = p.merge(lab, on=["cell", "date"], how="left")
        d["healthy"] = d[f"onset7__{target}"].notna()
        trained_on_onset = model.endswith("[onset]")
        tasks = ["onset7"] if trained_on_onset else ["y7", "onset7"]
        for task in tasks:
            col = f"{task}__{target}"
            sub = d if task == "y7" else d[d["healthy"]]
            r = {"target": target, "model": model, "task": task,
                 **score_metrics(sub[col].to_numpy(dtype=float), sub["score"].to_numpy())}
            if task == "y7":
                r.update(budget_metrics(d, col, k_all))
            else:
                r.update(budget_metrics(d, col, k_new, eligible="healthy"))
                events = onset_events(
                    labels[["cell", "date", f"breach__{target}"]].rename(columns={f"breach__{target}": "breach"}),
                    clear_days,
                )
                r.update(event_warning(d, events, k_new, horizon))
            fold_ap = [score_metrics(f[col].to_numpy(dtype=float), f["score"].to_numpy())["pr_auc"]
                       for _, f in sub.groupby("fold")]
            r["pr_auc_fold_std"] = np.nanstd(fold_ap)
            rows.append(r)
    return pd.DataFrame(rows)
