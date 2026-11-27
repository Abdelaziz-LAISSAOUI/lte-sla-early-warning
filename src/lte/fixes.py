"""Fix detection: was a degradation fixed, and when can the team trust that it was?

Two complementary tools:

1. **Relapse curve (online).** After a persistent episode ends, how likely is it to come
   back within 14 days, given the cell has now been clean for k days? This tells the team
   how many clean days to wait before closing a ticket.

2. **Change points (offline, PELT with an L2 cost via ruptures).** A real fix (parameter change, repaired
   hardware) shows up as a *step* in the KPI, not a drift. We detect level shifts in each
   cell's KPI headroom, then
   - mark a persistent episode as "fixed by a step change" when an improving change point
     falls near its end (vs. fading out gradually);
   - flag dates where many cells shift at once: network-wide changes (software upgrade,
     parameter campaign) that the optimization team should know about.
   The detector is validated by injecting synthetic steps into real series.
"""

import numpy as np
import pandas as pd
import ruptures as rpt

MIN_SIZE = 7  # a level must hold at least a week


def robust_sigma(x: np.ndarray) -> float:
    d = np.diff(x[~np.isnan(x)])
    return float(np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2)) or 1e-3


def prepare(x: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Clip, fill gaps, 3-day median filter (removes one-day spikes; PELT is for levels)."""
    s = pd.Series(np.clip(x, -clip, clip)).interpolate(limit_direction="both")
    return s.rolling(3, center=True, min_periods=1).median().to_numpy()


def change_points(x: np.ndarray, beta: float = 4.0, sigma: float | None = None) -> list[int]:
    """Indices where a new level starts (PELT, L2 cost, penalty beta * sigma^2 * log n)."""
    y = prepare(x)
    if np.all(np.isnan(y)) or np.nanstd(y) == 0:
        return []
    # day-to-day noise of the raw series (the median filter would understate it)
    sigma = robust_sigma(np.clip(x, -10, 10)) if sigma is None else sigma
    pen = beta * sigma ** 2 * np.log(len(y))
    # KernelCPD with a linear kernel = L2 cost (PELT search), implemented in C
    bkps = rpt.KernelCPD(kernel="linear", min_size=MIN_SIZE).fit(y.reshape(-1, 1)).predict(pen=pen)
    return [b for b in bkps if b < len(y)]


def segment_shifts(x: np.ndarray, cps: list[int]) -> list[float]:
    """Mean level after minus before each change point (on the prepared series)."""
    y = prepare(x)
    edges = [0, *cps, len(y)]
    means = [np.mean(y[a:b]) for a, b in zip(edges[:-1], edges[1:])]
    return [means[i + 1] - means[i] for i in range(len(cps))]


def detect_all(hr_wide: dict[str, pd.DataFrame], beta: float = 4.0) -> pd.DataFrame:
    """hr_wide: {kpi: date x cell scaled headroom}. One row per change point."""
    rows = []
    for k, W in hr_wide.items():
        dates = W.index
        for cell in W.columns:
            x = W[cell].to_numpy(dtype=float)
            if np.isnan(x).mean() > 0.5:
                continue
            cps = change_points(x, beta)
            for cp, shift in zip(cps, segment_shifts(x, cps)):
                rows.append({"kpi": k, "cell": cell, "date": dates[cp], "shift": shift})
    return pd.DataFrame(rows, columns=["kpi", "cell", "date", "shift"])


def injection_test(series: list[np.ndarray], deltas, betas, tol: int = 7, seed: int = 0) -> pd.DataFrame:
    """Inject a step of delta * sigma at a random day into real series; measure detection.

    hit   = a change point within +-tol days of the injected step that the original series
            did not already have there (so real shifts are not credited).
    delay = |detected - true| for hits.
    false alarms are measured on the untouched series: change points per series-year.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for beta in betas:
        base_cps = [change_points(x, beta) for x in series]
        fa = sum(len(c) for c in base_cps) / (sum(len(x) for x in series) / 365)
        for delta in deltas:
            hits, eligible, delays = 0, 0, []
            for x, c0 in zip(series, base_cps):
                n = len(x)
                tau = int(rng.integers(60, n - 60))
                sigma = robust_sigma(np.clip(x, -10, 10))
                xi = x.copy()
                xi[tau:] += delta * sigma * (1 if rng.random() < 0.5 else -1)
                if any(abs(c - tau) <= tol for c in c0):
                    continue  # a real shift already sits there; cannot credit the detector
                eligible += 1
                c1 = [c for c in change_points(xi, beta) if abs(c - tau) <= tol]
                if c1:
                    hits += 1
                    delays.append(min(abs(c - tau) for c in c1))
            rows.append({"beta": beta, "delta_sigma": delta, "detected %": 100 * hits / max(eligible, 1),
                         "median offset (d)": float(np.median(delays)) if delays else np.nan,
                         "change points / series-year (no injection)": fa})
    return pd.DataFrame(rows)


def relapse_curve(ep: pd.DataFrame, min_duration: int = 3, window: int = 14, max_k: int = 10) -> pd.DataFrame:
    """P(the same cell+KPI breaches again within `window` days of the episode end |
    it has stayed clean for k days), for persistent, completed episodes."""
    ep = ep.sort_values(["cell", "kpi", "start"])
    nxt = ep.groupby(["cell", "kpi"])["start"].shift(-1)
    gap = (nxt - ep["end"]).dt.days  # days from last breach day to the next breach day
    last_day = ep["end"].max()
    ok = (ep["duration"] >= min_duration) & ~ep["censored"] & (ep["end"] <= last_day - pd.Timedelta(days=window))
    g = gap[ok]
    rows = []
    for k in range(1, max_k + 1):
        alive = g.isna() | (g > k)  # still clean after k days
        relapse = alive & (g <= window)
        rows.append({"clean_days": k, "episodes": int(alive.sum()),
                     "relapse_within_14d %": 100 * relapse.sum() / max(alive.sum(), 1)})
    return pd.DataFrame(rows)


def network_events(cps: pd.DataFrame, cells, dates: pd.DatetimeIndex, window: int = 3,
                   n_null: int = 200, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Dates where unusually many cells shift level on the same KPI within +-window days.

    "Unusually many" is calibrated with a permutation null: each cell's change points are
    circularly shifted by a random offset (keeping how many shifts each series has), and
    the threshold is the (1 - alpha) quantile of the busiest window over the whole period.
    So under independence there is at most a 5 % chance of a single false event per KPI.
    """
    rng = np.random.default_rng(seed)
    T, cells = len(dates), list(cells)
    pos = {c: i for i, c in enumerate(cells)}
    kernel = np.ones(2 * window + 1)
    rows = []
    for k, g in cps.groupby("kpi"):
        M = np.zeros((len(cells), T))
        M[g["cell"].map(pos).to_numpy(), dates.get_indexer(g["date"])] = 1

        def busiest(m):  # cells with >= 1 change point in each +-window span
            return np.array([np.convolve(r, kernel, "same") > 0 for r in m]).sum(axis=0)

        null_max = []
        for _ in range(n_null):
            shifted = np.array([np.roll(r, rng.integers(T)) for r in M])
            null_max.append(busiest(shifted).max())
        thr = np.quantile(null_max, 1 - alpha)
        count = busiest(M)
        above = np.flatnonzero(count > thr)
        # one event per run of consecutive days above threshold, centred on its peak
        for run in np.split(above, np.flatnonzero(np.diff(above) > 1) + 1):
            if len(run) == 0:
                continue
            t = run[np.argmax(count[run])]
            near = g[(g["date"] - dates[t]).abs().dt.days <= window]
            rows.append({"kpi": k, "date": dates[t], "cells": int(count[t]), "threshold": float(thr),
                         "share %": 100 * count[t] / len(cells), "sites": near["cell"].str[:7].nunique(),
                         "improving %": 100 * (near["shift"] > 0).mean(),
                         "median shift (IQR units)": float(near["shift"].median())})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
