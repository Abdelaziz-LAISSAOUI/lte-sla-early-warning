import numpy as np
import pandas as pd

from test_phase2 import _panel, _random_export

def test_forecast_features_do_not_use_future_data():
    from lte.forecast import FEATURES, build_forecast_rows
    cutoff = pd.Timestamp("2024-03-01")
    raw_a = _random_export(4)
    raw_b = raw_a.copy()
    future = raw_b["date"] > cutoff
    raw_b.loc[future, "dl_traffic"] = _random_export(5).loc[future, "dl_traffic"].to_numpy()
    ra, rb = build_forecast_rows(_panel(raw_a)), build_forecast_rows(_panel(raw_b))
    past = (ra["origin"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(ra.loc[past, FEATURES], rb.loc[past, FEATURES])
    # the target itself must move when its date is in the rewritten future
    moved = past & (ra["target_date"] > cutoff).to_numpy() & ra["y"].notna().to_numpy()
    assert (ra.loc[moved, "y"] != rb.loc[moved, "y"]).any()


def test_forecast_target_is_log_ratio_to_level():
    from lte.forecast import build_forecast_rows, to_gb
    r = build_forecast_rows(_panel(_random_export(6, days=60)))
    ok = r["y"].notna()
    np.testing.assert_allclose(to_gb(r[ok], r.loc[ok, "y"].to_numpy()), r.loc[ok, "actual"], rtol=1e-4)


def test_affected_traffic_sums_next_week_breach_days():
    from lte.train_phase3 import affected_traffic
    dates = pd.date_range("2024-01-01", periods=40)
    panel = pd.DataFrame({"cell": "a", "date": dates, "dl_traffic_target": 10.0})
    labels = pd.DataFrame({"cell": "a", "date": dates, "breach__x": 0.0})
    labels.loc[[30, 32], "breach__x"] = 1.0
    aff = affected_traffic(panel, labels, ["x"]).set_index("date")["aff__x"]
    assert aff[dates[29]] == 20 and aff[dates[25]] == 20   # both breach days within t+1..t+7
    assert aff[dates[30]] == 10 and aff[dates[32]] == 0 and aff[dates[22]] == 0


def test_conformal_margin_reaches_target_coverage():
    from lte.train_phase3 import conformal_margin
    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    lo, hi = np.full_like(y, -0.5), np.full_like(y, 0.5)  # too narrow (~38 %)
    m = conformal_margin(y, lo, hi, 0.8)
    assert abs(((y >= lo - m) & (y <= hi + m)).mean() - 0.8) < 0.01
