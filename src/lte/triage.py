"""Breach episodes, their scope, and a remote-vs-field triage rule set.

An *episode* is a run of breach days of one KPI on one cell (one-day gaps are bridged,
so a cell flickering around its threshold counts once). For each episode we look at
what is breaching around it **on its first day** (and the day before), i.e. what the
optimization team would see when the alarm comes in:

    scope    network  the same KPI starts breaching on >= 4 sites the same day
             site     >= 4 of the site's 6 cells breach
             sector   the sector twin (other band, same antennas direction) breaches too
             band     >= 2 cells of the same band at the site, twin clean
             cell     alone

The rule set maps (KPI, scope, outage state) to an action:
    field     send a technician (power, transmission, radio unit, antenna path)
    remote    configuration / parameter work from the OSS
    escalate  network-wide: core, transport or a software/parameter campaign (NOC)

There are no trouble tickets in the data, so these rules encode standard RAN
troubleshooting practice, not the operator's own process. They are a transparent
starting point the team can edit, not ground truth.
"""

import numpy as np
import pandas as pd

from lte.config import KPIS, SITE_LEVEL_KPIS

GAP_DAYS = 1           # bridge gaps of up to this many clean/unknown days
NETWORK_MIN_SITES = 4  # simultaneous new breaches on this many sites = network event
SITE_MIN_CELLS = 4


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="date", columns="cell", values=col).sort_index()


def episodes(panel: pd.DataFrame, labels: pd.DataFrame, kpis=KPIS, gap: int = GAP_DAYS) -> pd.DataFrame:
    """One row per (cell, kpi, episode): start, end, duration, breach_days."""
    meta = panel.drop_duplicates("cell").set_index("cell")
    rows = []
    for k in kpis:
        B = _wide(labels, f"breach__{k}")
        if k in SITE_LEVEL_KPIS:  # same value on every cell of a site: keep one cell per site
            B = B[meta.reset_index().groupby("site")["cell"].first().to_numpy()]
        dates = B.index
        for cell in B.columns:
            hit = np.flatnonzero(B[cell].to_numpy() == 1)
            if len(hit) == 0:
                continue
            breaks = np.flatnonzero(np.diff(hit) > gap + 1)
            starts = np.r_[hit[0], hit[breaks + 1]]
            ends = np.r_[hit[breaks], hit[-1]]
            for s, e in zip(starts, ends):
                rows.append({"cell": cell, "kpi": k, "start": dates[s], "end": dates[e],
                             "duration": e - s + 1,
                             "breach_days": int(((hit >= s) & (hit <= e)).sum()),
                             "censored": e == len(dates) - 1})
    ep = pd.DataFrame(rows)
    ep = ep.join(meta[["site", "sector", "band"]], on="cell")
    return ep.sort_values(["start", "cell", "kpi"]).reset_index(drop=True)


def add_scope(ep: pd.DataFrame, panel: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Scope of each episode from breaches on its first day and the day before (causal)."""
    meta = panel.drop_duplicates("cell").set_index("cell")
    twin_of = {c: f"{r.site}_S{r.sector}_{'B3' if r.band == 'B1' else 'B1'}" for c, r in meta.iterrows()}
    down = _wide(panel, "is_down")
    partial = _wide(panel, "is_partial_outage")
    out = []
    for k, e in ep.groupby("kpi"):
        B = _wide(labels, f"breach__{k}").fillna(0)
        recent = (B + B.shift(1).fillna(0)) > 0  # breaching on d or d-1
        new = (B == 1) & (B.shift(1).fillna(0) == 0)
        site_of = meta["site"]
        new_sites = new.T.groupby(site_of).any().sum(axis=0)  # sites with a new breach on d
        e = e.copy()
        d, c = e["start"], e["cell"]
        rc = recent.loc[d.to_numpy()]
        rc.index = e.index
        e["n_sites_new"] = new_sites.reindex(d).to_numpy()
        site_cells = {s: meta.index[meta["site"] == s] for s in meta["site"].unique()}
        e["n_site_cells"] = [int(rc.loc[i, site_cells[s]].sum()) for i, s in zip(e.index, e["site"])]
        e["twin_breach"] = [bool(rc.loc[i, twin_of[x]]) for i, x in zip(e.index, c)]
        e["n_band_cells"] = [int(rc.loc[i, [x for x in site_cells[s] if meta.at[x, "band"] == b]].sum())
                             for i, s, b in zip(e.index, e["site"], e["band"])]
        e["down"] = [bool(down.at[t, x]) for t, x in zip(d, c)]
        e["partial"] = [bool(partial.at[t, x]) for t, x in zip(d, c)]
        out.append(e)
    ep = pd.concat(out).sort_index()
    site_level = ep["kpi"].isin(SITE_LEVEL_KPIS)
    ep["scope"] = np.select(
        [ep["n_sites_new"] >= NETWORK_MIN_SITES, site_level | (ep["n_site_cells"] >= SITE_MIN_CELLS),
         ep["twin_breach"], ep["n_band_cells"] >= 2],
        ["network", "site", "sector", "band"], "cell")
    return ep


def triage_rule(kpi: str, scope: str, outage: bool) -> tuple[str, str]:
    """(action, reason) for one episode. Order matters: first match wins."""
    if scope == "network":
        return "escalate", "same KPI degrades on many sites at once: core, transport or a software/parameter change"
    if kpi == "availability":
        return {
            "site": ("field", "site outage: power or transmission"),
            "sector": ("field", "both bands of one sector down: shared radio path, antenna or feeder"),
            "band": ("remote", "one carrier down across the site: baseband / licence / carrier config"),
            "cell": ("remote", "single-cell outage: remote reset or unlock first, field if it repeats"),
        }[scope]
    if kpi == "s1_sr" and scope in ("site", "sector", "band"):
        return "field", "S1 setup failures on several cells: transport / backhaul link"
    if kpi in SITE_LEVEL_KPIS:
        return "remote", "handover success (site level): neighbour relations and HO parameters"
    if kpi == "irat_ho_sr":
        return "remote", "IRAT handover: 2G/3G neighbour definitions and IRAT thresholds"
    if outage:
        return ("field", "quality loss during a partial outage on several cells: hardware") if scope in ("site", "sector") \
            else ("remote", "quality loss during a partial outage: restart / check alarms remotely")
    if scope in ("site", "sector"):
        return "field", "quality loss on both bands of a sector or the whole site: antenna path, VSWR or external interference"
    if scope == "band":
        return "remote", "quality loss on one carrier across the site: carrier parameters or load balancing"
    return "remote", "single-cell quality loss: parameter tuning (power, tilt, thresholds, neighbours)"


SCOPE_RANK = {"cell": 0, "band": 1, "sector": 2, "site": 3, "network": 4}


def incidents(ep: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Merge cell episodes that are one problem into incidents (what one ticket would cover).

    Episodes of the same KPI starting within a day of each other are merged if they share
    a network event, or the same site otherwise. The incident takes the widest scope seen
    by its members and is triaged once. Returns (incidents, incident id per episode).
    """
    ep = ep.copy()
    ep["scope_rank"] = ep["scope"].map(SCOPE_RANK)
    is_net = ep["scope"] == "network"
    ep["group"] = np.where(is_net, "NETWORK", ep["site"])
    ep = ep.sort_values(["kpi", "group", "start"])
    gap = ep.groupby(["kpi", "group"])["start"].diff().dt.days
    ep["incident"] = (gap.isna() | (gap > 1)).cumsum()
    inc = ep.groupby("incident").agg(
        kpi=("kpi", "first"), start=("start", "min"), end=("end", "max"), n_cells=("cell", "nunique"),
        n_sites=("site", "nunique"), scope_rank=("scope_rank", "max"), outage=("down", "any"),
        partial=("partial", "any"), censored=("censored", "any"),
        cells=("cell", lambda s: ",".join(sorted(set(s)))),
        site=("site", lambda s: s.iloc[0] if s.nunique() == 1 else "multiple"),
        band=("band", lambda s: s.iloc[0] if s.nunique() == 1 else "both"),
    )
    inc["scope"] = inc["scope_rank"].map({v: k for k, v in SCOPE_RANK.items()})
    # duration = until the last member cell stops breaching
    inc["duration"] = (inc["end"] - inc["start"]).dt.days + 1
    res = [triage_rule(k, s, o or p) for k, s, o, p in zip(inc["kpi"], inc["scope"], inc["outage"], inc["partial"])]
    inc["action"] = [a for a, _ in res]
    inc["reason"] = [r for _, r in res]
    return inc.drop(columns="scope_rank").sort_values("start").reset_index(), ep["incident"].sort_index()


# --- will this incident persist? -----------------------------------------------------
PERSIST_DAYS = 3  # "persistent" = still breaching (or back within a day) 2 days after the start


def incident_features(inc: pd.DataFrame, panel: pd.DataFrame, labels: pd.DataFrame, thresholds: dict,
                      ref_period: dict) -> pd.DataFrame:
    """Features known at the end of the incident's first day. Aligned with `inc`."""
    from lte.features import headroom
    from lte.holidays import calendar_features

    hr = headroom(panel, thresholds)
    in_ref = panel["date"].between(pd.Timestamp(ref_period["start"]), pd.Timestamp(ref_period["end"]))
    key = pd.MultiIndex.from_frame(panel[["cell", "date"]])
    f = pd.DataFrame(index=inc.index)
    depth, cnt28, cells_any, traffic = [], [], [], []
    hr_by_kpi = {}
    for k in KPIS:
        q75, q25 = np.nanpercentile(hr.loc[in_ref, k], [75, 25])
        hr_by_kpi[k] = pd.Series((hr[k] / max(q75 - q25, 1e-3)).to_numpy(), index=key)
    b_wide = {k: _wide(labels, f"breach__{k}") for k in KPIS}
    c28 = {k: b_wide[k].rolling(28, min_periods=1).sum() for k in KPIS}
    any_now = pd.Series(labels["breach__any"].to_numpy(), index=key)
    tr = _wide(panel, "dl_traffic").rolling(28, min_periods=7).median()
    for r in inc.itertuples():
        cells = r.cells.split(",")
        idx = pd.MultiIndex.from_arrays([cells, [r.start] * len(cells)])
        depth.append(np.nanmin(hr_by_kpi[r.kpi].reindex(idx).to_numpy()))
        # chronic history excluding today: breach days of this KPI in the 28 days before
        cnt28.append(float(np.nanmax(c28[r.kpi].loc[r.start, cells].to_numpy()) - 1))
        cells_any.append(float(np.nansum(any_now.reindex(idx).to_numpy())))
        traffic.append(float(np.nanmean(tr.loc[r.start, cells].to_numpy())))
    f["depth"] = np.clip(depth, -20, 5)
    f["cell_breach_days_28d"] = cnt28
    f["n_cells"] = inc["n_cells"]
    f["n_sites"] = inc["n_sites"]
    f["outage"] = inc["outage"].astype(float)
    f["partial"] = inc["partial"].astype(float)
    f["traffic_level"] = np.log1p(traffic)
    f["b3"] = (inc["band"] == "B3").astype(float)
    f["both_bands"] = (inc["band"] == "both").astype(float)
    for s in SCOPE_RANK:
        f[f"scope_{s}"] = (inc["scope"] == s).astype(float)
    for k in KPIS:
        f[f"kpi_{k}"] = (inc["kpi"] == k).astype(float)
    f["action_field"] = (inc["action"] == "field").astype(float)

    # history of the same site and KPI: only incidents whose outcome was known by `start`
    prior_n, prior_rate, since = [], [], []
    inc_sorted = inc.sort_values("start")
    for r in inc.itertuples():
        h = inc_sorted[(inc_sorted["kpi"] == r.kpi) & (inc_sorted["site"] == r.site)
                       & (inc_sorted["end"] < r.start - pd.Timedelta(days=1))
                       & (inc_sorted["start"] >= r.start - pd.Timedelta(days=180))]
        prior_n.append(len(h))
        prior_rate.append((h["duration"] >= PERSIST_DAYS).mean() if len(h) else np.nan)
        since.append((r.start - h["end"].max()).days if len(h) else 365)
    f["site_kpi_incidents_180d"] = prior_n
    f["site_kpi_persist_rate"] = prior_rate
    f["days_since_last"] = np.minimum(since, 365)

    cal = calendar_features(inc["start"]).set_index("date")
    f["weekend"] = inc["start"].map(cal["is_weekend"]).astype(float).to_numpy()
    f["holiday"] = inc["start"].map(cal["is_holiday"]).astype(float).to_numpy()
    return f.astype("float32")
