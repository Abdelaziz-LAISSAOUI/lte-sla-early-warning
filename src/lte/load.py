"""Read the raw Excel export into a typed DataFrame with project column names."""

from pathlib import Path

import pandas as pd

from lte.config import COLUMNS, RAW_XLSX

ERROR_STRINGS = ["#DIV/0", "#DIV/0!", "#N/A", "#VALUE!"]


def read_raw(path: Path = RAW_XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, na_values=ERROR_STRINGS)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected export format, missing columns: {sorted(missing)}")
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ["erbs_id", "cell_id"]:
        df[col] = df[col].astype(str)
    df["earfcn_dl"] = df["earfcn_dl"].astype(int)
    return df.sort_values(["cell_id", "date"]).reset_index(drop=True)
