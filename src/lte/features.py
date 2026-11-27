"""Tabular features for breach prediction.

Every feature for (cell, t) uses only information available at the end of day t.
The panel is a complete cell x day grid, so each variable is pivoted to a wide
(date x cell) frame, rolled along time, and stacked back - fast and leak-free by
construction (rolling windows only look backwards).
"""

import numpy as np
import pandas as pd

from lte.config import KPIS, TRAFFIC
from lte.holidays import calendar_features

TARGETS = [*KPIS, "any"]
DAYS_SINCE_CAP = 365


def _wide(panel: pd.DataFrame, col: str | pd.Series) -> pd.DataFrame:
    s = panel[col] if isinstance(col, str) else col
    return pd.DataFrame({"date": panel["date"], "cell": panel["cell"], "v": s.values}).pivot(
        index="date", columns="cell", values="v"
    )


def _long(w: pd.DataFrame, index: pd.MultiIndex) -> np.ndarray:
    return w.stack(future_stack=True).reorder_levels(["cell", "date"]).reindex(index).to_numpy()


def _days_since(b: pd.DataFrame) -> pd.DataFrame:
    """Days since the last breach (0 = breach today), capped."""
    idx = pd.DataFrame(np.arange(len(b))[:, None].repeat(b.shape[1], 1), index=b.index, columns=b.columns)
    last = idx.where(b == 1).ffill()
    return (idx - last).fillna(DAYS_SINCE_CAP).clip(upper=DAYS_SINCE_CAP)


def _run_length(b: pd.DataFrame) -> pd.DataFrame:
    """Length of the breach run ending today (0 if not breaching today)."""
    x = (b == 1).astype(int)
    cs = x.cumsum()
    at_last_reset = cs.where(x == 0).ffill().fillna(0)
    return cs - at_last_reset


def headroom(panel: pd.DataFrame, thresholds: dict[str, tuple[str, float]]) -> pd.DataFrame:
    """Signed distance to the SLA threshold, positive = healthy side."""
    out = {}
    for k, (direction, thr) in thresholds.items():
        out[k] = (panel[k] - thr) if direction == "min" else (thr - panel[k])
    return pd.DataFrame(out, index=panel.index)


def build_features(
    panel: pd.DataFrame, labels: pd.DataFrame, thresholds: dict[str, tuple[str, float]]
) -> pd.DataFrame:
    """Feature matrix aligned row-for-row with `panel` (sorted by cell, date)."""
    index = pd.MultiIndex.from_frame(panel[["cell", "date"]])
    feats: dict[str, np.ndarray] = {}
    hr = headroom(panel, thresholds)

    # --- KPI level, trend, volatility --------------------------------------------
    for k in [*KPIS, "traffic"]:
        src = panel["dl_traffic_target"] if k == "traffic" else hr[k]
        w = _wide(panel, src)
        if k == "traffic":
            w = np.log1p(w)
        m7 = w.rolling(7, min_periods=3).mean()
        m28 = w.rolling(28, min_periods=7).mean()
        s28 = w.rolling(28, min_periods=7).std()
        feats[f"{k}__now"] = _long(w, index)
        feats[f"{k}__m7"] = _long(m7, index)
        feats[f"{k}__m28"] = _long(m28, index)
        feats[f"{k}__min7"] = _long(w.rolling(7, min_periods=3).min(), index)
        feats[f"{k}__std7"] = _long(w.rolling(7, min_periods=3).std(), index)
        feats[f"{k}__trend"] = _long(m7 - m28, index)  # short vs long mean
        feats[f"{k}__z"] = _long((w - m28) / s28.replace(0, np.nan), index)

    # --- breach history -------------------------------------------------------------
    for k in TARGETS:
        b = _wide(panel, labels[f"breach__{k}"])
        bf = b.fillna(0)
        feats[f"{k}__breach"] = _long(b, index)
        feats[f"{k}__cnt7"] = _long(bf.rolling(7, min_periods=1).sum(), index)
        feats[f"{k}__cnt28"] = _long(bf.rolling(28, min_periods=1).sum(), index)
        feats[f"{k}__cnt90"] = _long(bf.rolling(90, min_periods=1).sum(), index)
        feats[f"{k}__days_since"] = _long(_days_since(b), index)
        feats[f"{k}__run"] = _long(_run_length(b), index)

    # --- sector twin (same sector, other band) and site context ---------------------
    twin_of = panel.drop_duplicates("cell").set_index("cell")
    twin_map = {
        c: f"{r.site}_S{r.sector}_{'B3' if r.band == 'B1' else 'B1'}" for c, r in twin_of.iterrows()
    }
    for k in TARGETS:
        cnt7 = _wide(panel, labels[f"breach__{k}"]).fillna(0).rolling(7, min_periods=1).sum()
        twin = cnt7[[twin_map[c] for c in cnt7.columns]].set_axis(cnt7.columns, axis=1)
        feats[f"twin__{k}__cnt7"] = _long(twin, index)

    traffic = _wide(panel, "dl_traffic_target")
    twin_traffic = traffic[[twin_map[c] for c in traffic.columns]].set_axis(traffic.columns, axis=1)
    share = traffic / (traffic + twin_traffic)
    feats["traffic_share_in_sector__m7"] = _long(share.rolling(7, min_periods=3).mean(), index)
    feats["traffic_share_in_sector__trend"] = _long(
        share.rolling(7, min_periods=3).mean() - share.rolling(28, min_periods=7).mean(), index
    )

    any_now = labels.assign(site=panel["site"]).groupby(["site", "date"])["breach__any"].sum()
    site_any = panel[["site", "date"]].merge(any_now.rename("n").reset_index(), how="left")["n"]
    feats["site__cells_breaching_now"] = site_any.to_numpy() - np.nan_to_num(labels["breach__any"].to_numpy())
    feats["site__cells_breaching_7d"] = _long(
        _wide(panel, site_any).rolling(7, min_periods=1).mean(), index
    )

    # --- outages ----------------------------------------------------------------
    for col in ["is_down", "is_partial_outage"]:
        w = _wide(panel, panel[col].astype(float))
        feats[f"{col}__cnt7"] = _long(w.rolling(7, min_periods=1).sum(), index)
        feats[f"{col}__cnt28"] = _long(w.rolling(28, min_periods=1).sum(), index)

    # --- static + calendar (calendar of the *next* 7 days is known in advance) ------
    feats["band_b3"] = (panel["band"] == "B3").to_numpy(dtype=float)
    cal = calendar_features(panel["date"]).set_index("date")
    nxt = pd.DataFrame(index=cal.index)
    nxt["holiday_next7"] = cal["is_holiday"].astype(float)[::-1].rolling(7, min_periods=1).sum()[::-1].shift(-1)
    nxt["ramadan_next7"] = cal["is_ramadan"].astype(float)[::-1].rolling(7, min_periods=1).sum()[::-1].shift(-1)
    c = cal.join(nxt).reindex(panel["date"])
    feats["dow"] = c["dow"].to_numpy(dtype=float)
    feats["is_ramadan"] = c["is_ramadan"].to_numpy(dtype=float)
    feats["holiday_next7"] = c["holiday_next7"].to_numpy(dtype=float)
    feats["ramadan_next7"] = c["ramadan_next7"].to_numpy(dtype=float)

    return pd.DataFrame(feats, index=panel.index).astype("float32")
