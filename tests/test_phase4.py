import numpy as np
import pandas as pd

from lte.fixes import change_points, network_events, relapse_curve
from lte.triage import add_scope, episodes, incidents, triage_rule

DATES = pd.date_range("2024-01-01", periods=30)
CELLS = [f"SITE_01_S{s}_{b}" for b in ("B1", "B3") for s in (1, 2, 3)]


def _grid(breach: dict[str, list[int]], kpi="erab_drop"):
    rows = []
    for c in CELLS:
        sector, band = int(c[9]), c[-2:]
        for i, d in enumerate(DATES):
            rows.append({"cell": c, "site": "SITE_01", "sector": sector, "band": band, "date": d,
                         "is_down": False, "is_partial_outage": False,
                         f"breach__{kpi}": float(i in breach.get(c, []))})
    df = pd.DataFrame(rows)
    return df, df


def test_episodes_bridge_one_day_gaps():
    panel, labels = _grid({CELLS[0]: [3, 4, 6, 10]})
    ep = episodes(panel, labels, kpis=["erab_drop"])
    assert ep[["start", "end"]].values.tolist() == [[DATES[3], DATES[6]], [DATES[10], DATES[10]]]
    assert ep["duration"].tolist() == [4, 1] and ep["breach_days"].tolist() == [3, 1]


def test_scope_and_incident_merge():
    # sector 1 on both bands starts the same day -> one 'sector' incident triaged to the field
    panel, labels = _grid({"SITE_01_S1_B1": [5, 6], "SITE_01_S1_B3": [5], "SITE_01_S3_B1": [20]})
    ep = add_scope(episodes(panel, labels, kpis=["erab_drop"]), panel, labels)
    assert ep.set_index("cell").loc["SITE_01_S1_B1", "scope"] == "sector"
    assert ep.set_index("cell").loc["SITE_01_S3_B1", "scope"] == "cell"
    inc, _ = incidents(ep)
    assert len(inc) == 2
    sector = inc[inc["n_cells"] == 2].iloc[0]
    assert sector["scope"] == "sector" and sector["action"] == "field" and sector["duration"] == 2


def test_triage_rules():
    assert triage_rule("availability", "site", True)[0] == "field"
    assert triage_rule("availability", "cell", True)[0] == "remote"
    assert triage_rule("erab_drop", "network", False)[0] == "escalate"
    assert triage_rule("s1_sr", "site", False)[0] == "field"
    assert triage_rule("rrc_sr", "cell", False)[0] == "remote"


def test_change_point_finds_a_clear_step():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[150:] += 4
    cps = change_points(x, beta=8)
    assert len(cps) == 1 and abs(cps[0] - 150) <= 2
    assert change_points(rng.normal(0, 1, 300), beta=8) == []


def test_relapse_curve_conditions_on_clean_days():
    d = pd.Timestamp("2024-01-01")
    ep = pd.DataFrame({
        "cell": ["a", "a", "b"], "kpi": "k", "duration": [5, 1, 5], "censored": False,
        "start": [d, d + pd.Timedelta(days=9), d], "end": [d + pd.Timedelta(days=4), d + pd.Timedelta(days=9),
                                                            d + pd.Timedelta(days=4)]})
    ep = pd.concat([ep, pd.DataFrame({"cell": ["z"], "kpi": "k", "duration": 1, "censored": False,
                                      "start": [d + pd.Timedelta(days=60)], "end": [d + pd.Timedelta(days=60)]})])
    rc = relapse_curve(ep).set_index("clean_days")
    # cell a relapses 5 days after its end, cell b never does
    assert rc.loc[1, "relapse_within_14d %"] == 50 and rc.loc[5, "relapse_within_14d %"] == 0


def test_network_events_need_simultaneous_shifts():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2024-01-01", periods=300)
    cells = [f"SITE_{i:02d}_S1_B1" for i in range(60)]
    rows = [{"kpi": "k", "cell": c, "date": dates[rng.integers(300)], "shift": 1.0} for c in cells]
    rows += [{"kpi": "k", "cell": c, "date": dates[200], "shift": 1.0} for c in cells[:30]]
    ev = network_events(pd.DataFrame(rows), cells, dates, n_null=100)
    assert len(ev) == 1 and abs((ev["date"].iloc[0] - dates[200]).days) <= 3
