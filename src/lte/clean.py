"""Turn the anonymized export into a complete, flagged cell x day panel."""

import numpy as np
import pandas as pd

from lte.config import KPIS, TRAFFIC

STATIC = ["site", "sector", "band", "earfcn_dl"]


def complete_grid(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (cell, date) over the full date range; absent rows become NaN."""
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    static = df[["cell", *STATIC]].drop_duplicates("cell")
    grid = pd.MultiIndex.from_product([static["cell"], dates], names=["cell", "date"])
    out = (
        df.drop(columns=STATIC)
        .set_index(["cell", "date"])
        .reindex(grid)
        .reset_index()
        .merge(static, on="cell", how="left")
    )
    out["row_missing"] = out["availability"].isna() & out[TRAFFIC].isna()
    return out


def flag_and_mask(df: pd.DataFrame, outage_cfg: dict) -> pd.DataFrame:
    """Add outage flags and a forecasting target with outage days masked.

    - is_down: availability <= down_availability. Quality KPIs are undefined (the
      export shows #DIV/0); traffic of 0 means "cell off", not "no demand".
    - is_partial_outage: down_availability < availability < traffic_mask_below.
      Quality KPIs look normal on these days (they are computed on served time),
      so they are kept, but traffic is depressed by the lost time.
    - dl_traffic_target: traffic with both kinds of outage day set to NaN.
    """
    out = df.copy()
    down = out["availability"] <= outage_cfg["down_availability"]
    partial = (~down) & (out["availability"] < outage_cfg["traffic_mask_below"])
    out["is_down"] = down
    out["is_partial_outage"] = partial
    quality = [k for k in KPIS if k != "availability"]
    out.loc[down, quality] = np.nan
    out["is_network_anomaly"] = network_traffic_anomaly(out, outage_cfg["network_drop_ratio"])
    masked = down | partial | out["row_missing"] | out["is_network_anomaly"]
    out["dl_traffic_target"] = out[TRAFFIC].where(~masked)
    return out


def network_traffic_anomaly(df: pd.DataFrame, drop_ratio: float, window: int = 28) -> pd.Series:
    """Flag dates whose network-wide traffic falls below `drop_ratio` x the median of
    the previous `window` days. Trailing (not centred) so the flag never depends on
    future data - masked traffic feeds the model features.

    Example: 17-18 Jan 2026 carried 29% / 56% of normal traffic with 100% availability
    and normal quality KPIs - a collection gap or a non-RAN event. Ratio KPIs remain
    valid, so only the traffic target is masked.
    """
    net = df.groupby("date")[TRAFFIC].sum()
    ratio = net / net.shift(1).rolling(window, min_periods=window // 4).median()
    bad_dates = ratio.index[ratio < drop_ratio]
    return df["date"].isin(bad_dates)


def build_panel(df_anon: pd.DataFrame, outage_cfg: dict) -> pd.DataFrame:
    panel = flag_and_mask(complete_grid(df_anon), outage_cfg)
    panel["dow"] = panel["date"].dt.day_of_week  # 0 = Monday; Algerian weekend = Fri (4), Sat (5)
    cols = ["cell", "site", "sector", "band", "earfcn_dl", "date", "dow", *KPIS, TRAFFIC,
            "dl_traffic_target", "is_down", "is_partial_outage", "is_network_anomaly", "row_missing"]
    return panel[cols].sort_values(["cell", "date"]).reset_index(drop=True)
