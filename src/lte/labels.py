"""SLA thresholds and forward-looking breach labels.

For each cell c, KPI k and day t:
  breach__k[t]  = 1 if KPI k breaches its threshold on day t, 0 if not, NaN if unobserved
  y7__k[t]      = 1 if any breach in t+1 .. t+H, 0 if none and >= min_valid days observed
  onset7__k[t]  = y7__k[t], but only where days t-(C-1) .. t were all observed and clean
                  (the cell is currently healthy) - NaN otherwise.

`any` aggregates all SLA KPIs: a day breaches `any` if at least one KPI breaches.
"""

import numpy as np
import pandas as pd


def fit_thresholds(
    panel: pd.DataFrame, cfg: dict, percentile: float | None = None
) -> dict[str, tuple[str, float]]:
    """Return {kpi: (direction, threshold)}.

    Percentile thresholds are fitted on the reference period only. `percentile`
    overrides the config tail size for sensitivity runs (p for "min" KPIs,
    100 - p for "max" KPIs); fixed thresholds are left unchanged.
    """
    ref = cfg["reference_period"]
    in_ref = panel["date"].between(pd.Timestamp(ref["start"]), pd.Timestamp(ref["end"]))
    out = {}
    for kpi, spec in cfg["kpis"].items():
        direction = spec["direction"]
        if "fixed" in spec:
            out[kpi] = (direction, float(spec["fixed"]))
            continue
        p = spec["percentile"]
        if percentile is not None:
            p = percentile if direction == "min" else 100 - percentile
        values = panel.loc[in_ref, kpi].dropna()
        out[kpi] = (direction, float(np.percentile(values, p)))
    return out


def breach_flags(panel: pd.DataFrame, thresholds: dict[str, tuple[str, float]]) -> pd.DataFrame:
    flags = {}
    for kpi, (direction, thr) in thresholds.items():
        v = panel[kpi]
        hit = v > thr if direction == "max" else v < thr
        flags[kpi] = hit.astype(float).where(v.notna())
    flags = pd.DataFrame(flags, index=panel.index)
    # any: 1 if some KPI breached, 0 if all observed KPIs are clean, NaN if none observed
    flags["any"] = flags.max(axis=1, skipna=True)
    return flags


def _forward_labels(
    b: pd.Series, cells: pd.Series, horizon: int, min_valid: int, clear_days: int
) -> tuple[pd.Series, pd.Series]:
    g = b.groupby(cells, sort=False)
    fut = pd.concat([g.shift(-h) for h in range(1, horizon + 1)], axis=1)
    hit = (fut == 1).any(axis=1)
    n_valid = fut.notna().sum(axis=1)
    y = pd.Series(np.where(hit, 1.0, np.where(n_valid >= min_valid, 0.0, np.nan)), index=b.index)
    past = pd.concat([g.shift(h) for h in range(clear_days)], axis=1)
    healthy = (past == 0).all(axis=1)
    return y, y.where(healthy)


def make_labels(panel: pd.DataFrame, cfg: dict, percentile: float | None = None) -> pd.DataFrame:
    """Labels aligned row-for-row with `panel` (which must be sorted by cell, date)."""
    if not panel[["cell", "date"]].equals(
        panel[["cell", "date"]].sort_values(["cell", "date"]).reset_index(drop=True)
    ):
        raise ValueError("panel must be sorted by cell, date with a fresh index")
    lc = cfg["labels"]
    thresholds = fit_thresholds(panel, cfg, percentile)
    flags = breach_flags(panel, thresholds)
    out = panel[["cell", "date"]].copy()
    for kpi in [*thresholds, "any"]:
        y, onset = _forward_labels(
            flags[kpi], panel["cell"], lc["horizon_days"], lc["min_valid_days"],
            lc["onset_clear_days"],
        )
        out[f"breach__{kpi}"] = flags[kpi]
        out[f"y7__{kpi}"] = y
        out[f"onset7__{kpi}"] = onset
    out.attrs["thresholds"] = thresholds
    return out


def thresholds_table(thresholds: dict[str, tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"kpi": k, "breach_if": ">" if d == "max" else "<", "threshold": t}
         for k, (d, t) in thresholds.items()]
    )
