"""Replace operator site/cell names with neutral IDs.

SITE_07_S2_B3 = 7th site (sorted by original name), sector 2, LTE band 3.
The mapping is written to data/private/ (gitignored) so results can be traced back
locally but never leak the original naming.
"""

from pathlib import Path

import pandas as pd

from lte.config import EARFCN_BAND, PRIVATE, SUFFIX


def build_mapping(df: pd.DataFrame) -> pd.DataFrame:
    cells = df[["erbs_id", "cell_id", "earfcn_dl"]].drop_duplicates()
    sites = sorted(cells["erbs_id"].unique())
    width = max(2, len(str(len(sites))))
    site_map = {s: f"SITE_{i:0{width}d}" for i, s in enumerate(sites, 1)}

    rows = []
    for r in cells.itertuples(index=False):
        suffix = r.cell_id[-1]
        if suffix not in SUFFIX:
            raise ValueError(f"Unknown cell suffix in {r.cell_id!r}")
        sector, band = SUFFIX[suffix]
        if EARFCN_BAND.get(r.earfcn_dl) != band:
            raise ValueError(f"{r.cell_id}: suffix band {band} != EARFCN {r.earfcn_dl}")
        site = site_map[r.erbs_id]
        rows.append(
            {
                "erbs_id": r.erbs_id,
                "cell_id": r.cell_id,
                "site": site,
                "cell": f"{site}_S{sector}_{band}",
                "sector": sector,
                "band": band,
            }
        )
    mapping = pd.DataFrame(rows).sort_values("cell").reset_index(drop=True)
    if mapping["cell"].duplicated().any():
        raise ValueError("Anonymized cell IDs are not unique")
    return mapping


def apply_mapping(df: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(mapping, on=["erbs_id", "cell_id"], how="left", validate="many_to_one")
    if out["cell"].isna().any():
        raise ValueError("Some cells are missing from the mapping")
    return out.drop(columns=["erbs_id", "cell_id"])


def save_mapping(mapping: pd.DataFrame, path: Path = PRIVATE / "id_mapping.csv") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(path, index=False)
    return path
