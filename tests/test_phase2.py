import numpy as np
import pandas as pd

from lte.anonymize import apply_mapping, build_mapping
from lte.clean import build_panel
from lte.config import KPIS
from lte.evaluate import event_warning, onset_events
from lte.features import build_features
from lte.labels import make_labels
from lte.models.gru import build_sequences

OUTAGE = {"down_availability": 0.0, "traffic_mask_below": 99.0, "network_drop_ratio": 0.7}
CFG = {
    "reference_period": {"start": "2024-01-01", "end": "2024-02-15"},
    "kpis": {
        "availability": {"direction": "min", "fixed": 99.5},
        "erab_drop": {"direction": "max", "percentile": 95},
        "erab_estab_sr": {"direction": "min", "percentile": 5},
        "intra_ho_sr": {"direction": "min", "percentile": 5},
        "irat_ho_sr": {"direction": "min", "percentile": 5},
        "rrc_sr": {"direction": "min", "percentile": 5},
        "s1_sr": {"direction": "min", "percentile": 5},
        "ue_ctx_abn_rel": {"direction": "max", "percentile": 95},
    },
    "labels": {"horizon_days": 7, "min_valid_days": 4, "onset_clear_days": 3},
}


def _random_export(seed: int, days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    rows = []
    for site in ["XX1L", "XX2L"]:
        for suffix, earfcn in [("R", 126), ("S", 126), ("T", 126), ("M", 1680), ("N", 1680), ("O", 1680)]:
            for d in dates:
                rows.append({
                    "date": d, "erbs_id": site, "earfcn_dl": earfcn, "cell_id": site[:-1] + suffix,
                    "availability": 100.0 if rng.random() > 0.03 else rng.choice([0.0, 95.0]),
                    "erab_drop": rng.gamma(2, 0.08), "erab_estab_sr": 100 - rng.gamma(2, 0.1),
                    "intra_ho_sr": 100 - rng.gamma(2, 0.4), "irat_ho_sr": 100 - rng.gamma(2, 1.0),
                    "rrc_sr": 100 - rng.gamma(2, 0.05), "s1_sr": 100 - rng.gamma(2, 0.05),
                    "ue_ctx_abn_rel": rng.gamma(2, 0.3), "dl_traffic": rng.gamma(10, 8),
                })
    return pd.DataFrame(rows)


def _panel(raw):
    return build_panel(apply_mapping(raw, build_mapping(raw)), OUTAGE)


def test_features_and_sequences_do_not_use_future_data():
    """Rewrite everything after a cutoff; features up to the cutoff must not change."""
    cutoff = pd.Timestamp("2024-03-01")
    raw_a = _random_export(1)
    raw_b = raw_a.copy()
    future = raw_b["date"] > cutoff
    other = _random_export(2)
    cols = [*KPIS, "dl_traffic"]
    raw_b.loc[future, cols] = other.loc[future, cols].to_numpy()

    pa, pb = _panel(raw_a), _panel(raw_b)
    la, lb = make_labels(pa, CFG), make_labels(pb, CFG)
    # thresholds come from the reference period (before the cutoff) -> identical
    assert la.attrs["thresholds"] == lb.attrs["thresholds"]
    thr = la.attrs["thresholds"]

    fa, fb = build_features(pa, la, thr), build_features(pb, lb, thr)
    past = (pa["date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(fa[past], fb[past])

    sa = build_sequences(pa, la, thr, CFG["reference_period"])
    sb = build_sequences(pb, lb, thr, CFG["reference_period"])
    t_past = np.asarray(sa.dates <= cutoff)
    np.testing.assert_array_equal(sa.X[:, t_past], sb.X[:, t_past])


def test_feature_matrix_shape_and_alignment():
    p = _panel(_random_export(3, days=40))
    lab = make_labels(p, CFG)
    f = build_features(p, lab, lab.attrs["thresholds"])
    assert len(f) == len(p) and f.index.equals(p.index)
    # breach-today feature must equal the label table's breach flag, row by row
    np.testing.assert_array_equal(f["rrc_sr__breach"].to_numpy(), lab["breach__rrc_sr"].to_numpy(dtype="float32"))


def test_onset_event_warning_and_lead_time():
    dates = pd.date_range("2024-01-01", periods=20)
    breach = pd.DataFrame({"cell": "a", "date": dates, "breach": 0.0})
    breach.loc[15, "breach"] = 1.0  # onset event on day 15
    events = onset_events(breach, clear_days=3)
    assert events["date"].tolist() == [dates[15]]

    # two cells scored every day; cell "a" ranks first on days 10 and 12 only
    df = pd.DataFrame({"cell": np.repeat(["a", "b"], 20), "date": np.tile(dates, 2), "healthy": True})
    df["score"] = np.where(df["cell"] == "b", 0.5, 0.1)
    df.loc[(df.cell == "a") & df.date.isin([dates[10], dates[12]]), "score"] = 0.9
    r = event_warning(df, events, k=1, horizon=7)
    assert r["events"] == 1 and r["warned %"] == 100 and r["median lead (d)"] == 5  # day 10 -> 15

    df["score"] = np.where(df["cell"] == "b", 0.5, 0.1)  # never alerted
    assert event_warning(df, events, k=1, horizon=7)["warned %"] == 0
