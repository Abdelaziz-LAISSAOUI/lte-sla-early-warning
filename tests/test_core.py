import numpy as np
import pandas as pd
import pytest

from lte.anonymize import apply_mapping, build_mapping
from lte.backtest import make_folds
from lte.clean import build_panel
from lte.labels import _forward_labels, breach_flags, make_labels

OUTAGE = {"down_availability": 0.0, "traffic_mask_below": 99.0, "network_drop_ratio": 0.7}


# ---------- backtest ----------

@pytest.mark.parametrize("horizon", [1, 7, 28])
def test_folds_have_no_label_leakage(horizon):
    folds = make_folds("2024-08-21", "2026-04-12", n_folds=6, test_days=28, horizon=horizon)
    for f in folds:
        # the label of the last training row must be fully resolved before test starts
        assert f.train_end + pd.Timedelta(days=horizon) < f.test_start
        # the label of the last test row must be observable
        assert f.test_end + pd.Timedelta(days=horizon) <= pd.Timestamp("2026-04-12")


def test_folds_are_consecutive_and_disjoint():
    folds = make_folds("2024-08-21", "2026-04-12")
    for a, b in zip(folds, folds[1:]):
        assert b.test_start == a.test_end + pd.Timedelta(days=1)
    assert folds[-1].test_end == pd.Timestamp("2026-04-05")


def test_folds_reject_short_history():
    with pytest.raises(ValueError):
        make_folds("2025-09-01", "2026-04-12", min_train_days=365)


# ---------- labels ----------

def _series(values, cell="c"):
    b = pd.Series(values, dtype=float)
    return b, pd.Series([cell] * len(b))


def test_forward_label_window():
    #            t: 0  1  2  3  4  5  6  7  8  9
    b, cells = _series([0, 0, 0, 0, 0, 0, 1, 0, 0, 0])
    y, _ = _forward_labels(b, cells, horizon=3, min_valid=2, clear_days=1)
    # breach at t=6 is visible from t=3,4,5 only (window t+1..t+3)
    assert y.tolist()[:7] == [0, 0, 0, 1, 1, 1, 0]
    # t=8 has one future day (< min_valid) -> unknown; t=9 has none
    assert np.isnan(y.iloc[8]) and np.isnan(y.iloc[9])


def test_forward_label_does_not_include_today():
    b, cells = _series([1, 0, 0, 0, 0])
    y, _ = _forward_labels(b, cells, horizon=2, min_valid=1, clear_days=1)
    assert y.iloc[0] == 0


def test_onset_requires_clean_observed_history():
    #            t: 0  1    2  3  4  5
    b, cells = _series([0, 1, 0, 0, np.nan, 1] + [0] * 4)
    y, onset = _forward_labels(b, cells, horizon=1, min_valid=1, clear_days=2)
    assert np.isnan(onset.iloc[1])  # breached today
    assert np.isnan(onset.iloc[2])  # breached yesterday
    assert np.isnan(onset.iloc[3])  # t=2,3 clean, but the only future day (t=4) is unobserved
    assert np.isnan(onset.iloc[4])  # today unobserved
    assert np.isnan(onset.iloc[5])
    assert onset.iloc[7] == 0       # t=6,7 clean, t=8 observed clean


def test_labels_do_not_cross_cells():
    b = pd.Series([0, 0, 0, 1, 0, 0], dtype=float)
    cells = pd.Series(["a", "a", "a", "b", "b", "b"])
    y, _ = _forward_labels(b, cells, horizon=2, min_valid=1, clear_days=1)
    assert y.iloc[2] != 1  # b's breach must not leak into a's last row


def test_breach_direction_and_any():
    panel = pd.DataFrame({"lo": [99.0, 98.0, np.nan], "hi": [0.1, 0.1, 0.9]})
    f = breach_flags(panel, {"lo": ("min", 98.5), "hi": ("max", 0.5)})
    assert f["lo"].tolist()[:2] == [0, 1] and np.isnan(f["lo"].iloc[2])
    assert f["hi"].tolist() == [0, 0, 1]
    assert f["any"].tolist() == [0, 1, 1]


# ---------- anonymization + cleaning on a synthetic export ----------

def _fake_export():
    dates = pd.date_range("2024-01-01", periods=5)
    rows = []
    for site in ["XX9L", "XX1L"]:
        for suffix, earfcn in [("R", 126), ("S", 126), ("T", 126), ("M", 1680), ("N", 1680), ("O", 1680)]:
            for d in dates:
                rows.append({"date": d, "erbs_id": site, "earfcn_dl": earfcn,
                             "cell_id": site[:-1] + suffix, "availability": 100.0,
                             "erab_drop": 0.1, "erab_estab_sr": 99.9, "intra_ho_sr": 99.0,
                             "irat_ho_sr": 98.0, "rrc_sr": 99.9, "s1_sr": 99.9,
                             "ue_ctx_abn_rel": 0.5, "dl_traffic": 50.0})
    return pd.DataFrame(rows)


def test_anonymization_hides_original_ids():
    raw = _fake_export()
    mapping = build_mapping(raw)
    anon = apply_mapping(raw, mapping)
    text = anon.astype(str).to_csv()
    assert "XX" not in text
    assert set(anon["site"]) == {"SITE_01", "SITE_02"}
    assert mapping.loc[mapping.cell_id == "XX1R", "cell"].item() == "SITE_01_S1_B1"
    assert mapping.loc[mapping.cell_id == "XX1M", "cell"].item() == "SITE_01_S1_B3"


def test_panel_fills_gaps_and_masks_outages():
    raw = _fake_export()
    raw.loc[raw.cell_id == "XX1R", "availability"] = [100, 0, 50, 100, 100]
    raw = raw.drop(raw[(raw.cell_id == "XX1S") & (raw.date == "2024-01-03")].index)
    panel = build_panel(apply_mapping(raw, build_mapping(raw)), OUTAGE)
    assert len(panel) == 12 * 5

    c = panel[panel.cell == "SITE_01_S1_B1"].reset_index(drop=True)
    assert c["is_down"].tolist() == [False, True, False, False, False]
    assert c["is_partial_outage"].tolist() == [False, False, True, False, False]
    assert np.isnan(c.loc[1, "rrc_sr"])            # quality KPIs undefined when down
    assert c.loc[2, "rrc_sr"] == 99.9              # kept on partial outage
    assert c["dl_traffic_target"].isna().tolist() == [False, True, True, False, False]

    gap = panel[(panel.cell == "SITE_01_S2_B1") & (panel.date == "2024-01-03")]
    assert gap["row_missing"].item() and np.isnan(gap["dl_traffic_target"].item())


def test_make_labels_rejects_unsorted_panel():
    raw = _fake_export()
    panel = build_panel(apply_mapping(raw, build_mapping(raw)), OUTAGE)
    cfg = {"reference_period": {"start": "2024-01-01", "end": "2024-01-05"},
           "kpis": {"rrc_sr": {"direction": "min", "percentile": 2}},
           "labels": {"horizon_days": 2, "min_valid_days": 1, "onset_clear_days": 1}}
    with pytest.raises(ValueError):
        make_labels(panel.iloc[::-1].reset_index(drop=True), cfg)


def test_network_anomaly_masks_traffic_only():
    from lte.clean import network_traffic_anomaly
    dates = pd.date_range("2024-01-01", periods=40)
    df = pd.DataFrame({"date": np.repeat(dates, 2), "dl_traffic": 50.0})
    df.loc[df.date == dates[20], "dl_traffic"] = 10.0
    flag = network_traffic_anomaly(df, 0.7)
    assert set(df.loc[flag, "date"]) == {dates[20]}
