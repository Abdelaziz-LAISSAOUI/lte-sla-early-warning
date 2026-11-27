"""Algerian calendar features for the data period (Aug 2024 - Apr 2026).

Islamic dates depend on moon sighting; `verified` marks dates confirmed against
official Algerian announcements in the press. Unverified dates may be off by a day.
"""

import pandas as pd

# (name, first day, last day, verified)
RAMADAN = [
    ("ramadan_2025", "2025-03-01", "2025-03-29", False),
    ("ramadan_2026", "2026-02-19", "2026-03-19", True),   # Ministry of Religious Affairs
]

# Public holidays. Eids span 2 official days off in Algeria.
HOLIDAYS = [
    ("mawlid", "2024-09-15", "2024-09-15", False),
    ("revolution_day", "2024-11-01", "2024-11-01", True),
    ("new_year", "2025-01-01", "2025-01-01", True),
    ("yennayer", "2025-01-12", "2025-01-12", True),
    ("eid_al_fitr", "2025-03-30", "2025-03-31", False),
    ("labour_day", "2025-05-01", "2025-05-01", True),
    ("eid_al_adha", "2025-06-06", "2025-06-07", True),    # Ministry: 1st day Fri 6 Jun
    ("islamic_new_year", "2025-06-26", "2025-06-26", False),
    ("independence_day", "2025-07-05", "2025-07-05", True),
    ("ashura", "2025-07-05", "2025-07-05", False),
    ("mawlid", "2025-09-04", "2025-09-04", False),
    ("revolution_day", "2025-11-01", "2025-11-01", True),
    ("new_year", "2026-01-01", "2026-01-01", True),
    ("yennayer", "2026-01-12", "2026-01-12", True),
    ("eid_al_fitr", "2026-03-20", "2026-03-21", True),     # official: Fri 20 Mar
]


def _expand(spans):
    rows = []
    for name, start, end, verified in spans:
        for d in pd.date_range(start, end):
            rows.append({"date": d, "name": name, "verified": verified})
    return pd.DataFrame(rows)


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Per-date calendar features: weekend, holiday, Ramadan flag and progress."""
    d = pd.to_datetime(pd.Series(dates.unique())).sort_values().reset_index(drop=True)
    out = pd.DataFrame({"date": d})
    out["dow"] = d.dt.day_of_week
    out["is_weekend"] = out["dow"].isin([4, 5])  # Friday, Saturday
    hol = _expand(HOLIDAYS).drop_duplicates("date")
    out["is_holiday"] = d.isin(hol["date"])
    out["is_eid"] = d.isin(hol.loc[hol["name"].str.startswith("eid"), "date"])
    out["is_ramadan"] = False
    out["ramadan_day"] = 0  # 1..30 inside Ramadan, 0 outside
    for _, start, end, _ in RAMADAN:
        inside = d.between(pd.Timestamp(start), pd.Timestamp(end))
        out.loc[inside, "is_ramadan"] = True
        out.loc[inside, "ramadan_day"] = (d[inside] - pd.Timestamp(start)).dt.days + 1
    return out
