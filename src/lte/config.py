"""Paths, column names and KPI metadata shared across the project."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_XLSX = DATA / "raw" / "data.xlsx"
PROCESSED = DATA / "processed"
PRIVATE = DATA / "private"  # anonymization mapping; never committed
FIGURES = ROOT / "reports" / "figures"
SLA_CONFIG = ROOT / "configs" / "sla.yaml"

# Raw Excel header -> project name
COLUMNS = {
    "Date": "date",
    "ERBS Id": "erbs_id",
    "earfcndl": "earfcn_dl",
    "EUtranCell Id": "cell_id",
    "cell_availability": "availability",
    "ERAB_drop_enb": "erab_drop",
    "ERAB Establishment SR%": "erab_estab_sr",
    "Intra Freq HO SR (%)": "intra_ho_sr",
    "irat ho success rate (%)": "irat_ho_sr",
    "RRC Connection Setup Succ(%)": "rrc_sr",
    "S1 Connection Setup Succ(%)": "s1_sr",
    "Ue Context Abnormal Release %": "ue_ctx_abn_rel",
    "Dl_traffic_vol(Gb)": "dl_traffic",
}

KPIS = [
    "availability",
    "erab_drop",
    "erab_estab_sr",
    "intra_ho_sr",
    "irat_ho_sr",
    "rrc_sr",
    "s1_sr",
    "ue_ctx_abn_rel",
]
QUALITY_KPIS = [k for k in KPIS if k != "availability"]
TRAFFIC = "dl_traffic"

# Reported once per site and copied to every cell of that site in the export.
SITE_LEVEL_KPIS = ["intra_ho_sr"]

# Cell-name suffix -> (sector, band). Sector pairing R-M, S-N, T-O was inferred
# from co-outages: 107 of 108 two-cell site outages hit exactly one of these pairs.
# EARFCN 126 = LTE Band 1 (2100 MHz), EARFCN 1680 = LTE Band 3 (1800 MHz).
SUFFIX = {
    "R": (1, "B1"), "S": (2, "B1"), "T": (3, "B1"),
    "M": (1, "B3"), "N": (2, "B3"), "O": (3, "B3"),
}
EARFCN_BAND = {126: "B1", 1680: "B3"}


def load_sla_config(path: Path = SLA_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
