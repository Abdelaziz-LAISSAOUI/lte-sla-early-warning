"""Daily DL-traffic forecast per cell, 1-7 days ahead.

Direct multi-horizon setup: one global model, one row per (cell, origin t, horizon h).
Everything is expressed relative to the cell's own level at the origin
(level = trailing 28-day median of log traffic), so a single model serves busy and
quiet cells alike, and the same code can later run per site in federated training.

    target    log1p(traffic[t+h]) - level[t]
    features  known at the end of day t (lags, rolling stats, network context)
              + calendar of the *target* day (weekday, holidays, Ramadan are known ahead)

Traffic on outage / partial-outage / network-anomaly days is masked (NaN) as a target:
those days measure the fault, not demand.
"""

import numpy as np
import pandas as pd

from lte.holidays import calendar_features

HORIZON = 7
LEVEL_WINDOW = 28


def _wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="cell", values=col).sort_index()


def build_forecast_rows(panel: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Long frame: cell, origin, h, target_date, features..., y (log ratio), actual (Gb), level."""
    L = np.log1p(_wide(panel, "dl_traffic_target"))
    dates, cells = L.index, L.columns
    level = L.rolling(LEVEL_WINDOW, min_periods=7).median()
    m7 = L.rolling(7, min_periods=3).mean()
    std7 = L.rolling(7, min_periods=3).std()
    level_prev = level.shift(LEVEL_WINDOW)
    down = _wide(panel, "is_down").astype(float)
    partial = _wide(panel, "is_partial_outage").astype(float)
    down28 = down.rolling(28, min_periods=1).sum()

    net = np.log(np.expm1(L).sum(axis=1, min_count=50))
    net_level = net.rolling(LEVEL_WINDOW, min_periods=7).median()

    meta = panel.drop_duplicates("cell").set_index("cell").loc[cells]
    # sector twin (same site and sector, other band): relative traffic now
    twin = [f"{r.site}_S{r.sector}_{'B3' if r.band == 'B1' else 'B1'}" for r in meta.itertuples()]
    rel = L - level
    twin_rel = rel[twin].set_axis(cells, axis=1)

    cal = calendar_features(pd.Series(dates)).set_index("date")
    # day index of the next/previous Eid, for "days to Eid" on the target day
    eid_days = cal.index[cal["is_eid"]]

    def stack(w: pd.DataFrame) -> np.ndarray:  # (T, C) -> T*C, date-major
        return np.asarray(w, dtype=np.float32).ravel()

    T, C = L.shape
    base = {
        "lvl": stack(level), "now": stack(rel), "m7": stack(m7 - level), "std7": stack(std7),
        "level_trend28": stack(level - level_prev), "down_now": stack(down), "partial_now": stack(partial),
        "down_28d": stack(down28), "twin_now": stack(twin_rel),
        "net_now": np.repeat((net - net_level).to_numpy(np.float32), C),
        "net_trend28": np.repeat((net_level - net_level.shift(LEVEL_WINDOW)).to_numpy(np.float32), C),
        "band_b3": np.tile((meta["band"] == "B3").to_numpy(np.float32), T),
        "sector": np.tile(meta["sector"].to_numpy(np.float32), T),
    }
    origin = np.repeat(dates.to_numpy(), C)
    cell = np.tile(cells.to_numpy(), T)
    Lv = L.to_numpy(np.float32)
    lvl = level.to_numpy(np.float32)

    def shifted(arr: np.ndarray, s: int) -> np.ndarray:
        """arr[t + s] aligned to origin t (NaN outside the range)."""
        out = np.full_like(arr, np.nan)
        if s >= 0:
            out[: T - s] = arr[s:]
        else:
            out[-s:] = arr[: T + s]
        return out

    frames = []
    for h in range(1, horizon + 1):
        target_dates = dates + pd.Timedelta(days=h)
        tcal = calendar_features(pd.Series(target_dates))
        tcal = tcal.set_index("date").reindex(target_dates)
        to_eid = np.array([((eid_days[eid_days >= d] - d).days.min() if (eid_days >= d).any() else 99)
                           for d in target_dates], dtype=np.float32)
        since_eid = np.array([((d - eid_days[eid_days <= d]).days.min() if (eid_days <= d).any() else 99)
                              for d in target_dates], dtype=np.float32)
        # same weekday as the target, in the past weeks (all <= t because h <= 7)
        wk = [shifted(Lv, h - 7 * j) - lvl for j in (1, 2, 3, 4)]
        f = dict(base)
        f.update({
            "h": np.full(T * C, h, dtype=np.float32),
            "same_wd_1": wk[0].ravel(), "same_wd_2": wk[1].ravel(),
            "same_wd_mean4": np.nanmean(np.stack(wk), axis=0).ravel(),
            "t_dow": np.repeat(tcal["dow"].to_numpy(np.float32), C),
            "t_weekend": np.repeat(tcal["is_weekend"].to_numpy(np.float32), C),
            "t_holiday": np.repeat(tcal["is_holiday"].to_numpy(np.float32), C),
            "t_ramadan_day": np.repeat(tcal["ramadan_day"].to_numpy(np.float32), C),
            "t_days_to_eid": np.repeat(np.minimum(to_eid, 30), C),
            "t_days_since_eid": np.repeat(np.minimum(since_eid, 30), C),
            "o_ramadan_day": np.repeat(cal["ramadan_day"].to_numpy(np.float32), C),
        })
        y_log = shifted(Lv, h).ravel()
        frames.append(pd.DataFrame({
            "cell": cell, "origin": origin, "target_date": np.repeat(target_dates.to_numpy(), C),
            **f, "y": y_log - lvl.ravel(), "actual": np.expm1(y_log),
        }))
    out = pd.concat(frames, ignore_index=True)
    # warnings from all-NaN nanmean are harmless; rows without a level cannot be forecast
    return out[out["lvl"].notna()].reset_index(drop=True)


FEATURES = [
    "h", "lvl", "now", "m7", "std7", "level_trend28", "down_now", "partial_now", "down_28d", "twin_now",
    "net_now", "net_trend28", "band_b3", "sector", "same_wd_1", "same_wd_2", "same_wd_mean4",
    "t_dow", "t_weekend", "t_holiday", "t_ramadan_day", "t_days_to_eid", "t_days_since_eid", "o_ramadan_day",
]


def to_gb(rows: pd.DataFrame, log_ratio: np.ndarray) -> np.ndarray:
    return np.expm1(rows["lvl"].to_numpy() + log_ratio).clip(min=0)


# --- baselines ---------------------------------------------------------------------
def seasonal_naive(rows: pd.DataFrame) -> np.ndarray:
    """Same weekday last week; falls back to the 28-day level if that day was masked."""
    return to_gb(rows, rows["same_wd_1"].fillna(0).to_numpy())


def weekday_mean4(rows: pd.DataFrame) -> np.ndarray:
    """Mean of the same weekday over the last 4 weeks (log scale)."""
    return to_gb(rows, rows["same_wd_mean4"].fillna(0).to_numpy())


def level_only(rows: pd.DataFrame) -> np.ndarray:
    return to_gb(rows, np.zeros(len(rows)))


# --- metrics -----------------------------------------------------------------------
def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    ok = ~np.isnan(actual)
    return float(np.abs(actual[ok] - pred[ok]).sum() / actual[ok].sum())


def bias(actual: np.ndarray, pred: np.ndarray) -> float:
    ok = ~np.isnan(actual)
    return float((pred[ok] - actual[ok]).sum() / actual[ok].sum())


def coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    ok = ~np.isnan(actual)
    return float(((actual[ok] >= lo[ok]) & (actual[ok] <= hi[ok])).mean())
