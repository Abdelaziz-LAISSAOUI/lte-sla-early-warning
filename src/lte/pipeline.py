"""Build the processed datasets: `uv run python -m lte.pipeline`.

Outputs (all under data/, gitignored):
  processed/panel.parquet   complete anonymized cell x day panel with outage flags
  processed/labels.parquet  breach flags and 7-day forward labels per KPI
  private/id_mapping.csv    original -> anonymized IDs
"""

from lte.anonymize import apply_mapping, build_mapping, save_mapping
from lte.clean import build_panel
from lte.config import PROCESSED, load_sla_config
from lte.labels import make_labels, thresholds_table
from lte.load import read_raw


def main() -> None:
    cfg = load_sla_config()
    raw = read_raw()
    mapping = build_mapping(raw)
    save_mapping(mapping)
    panel = build_panel(apply_mapping(raw, mapping), cfg["outage"])
    labels = make_labels(panel, cfg)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PROCESSED / "panel.parquet", index=False)
    labels.to_parquet(PROCESSED / "labels.parquet", index=False)
    thresholds_table(labels.attrs["thresholds"]).to_csv(PROCESSED / "thresholds.csv", index=False)

    print(f"panel: {panel.shape}, {panel['cell'].nunique()} cells, "
          f"{panel['date'].min().date()} .. {panel['date'].max().date()}")
    print(f"down days: {int(panel['is_down'].sum())}, partial outages: "
          f"{int(panel['is_partial_outage'].sum())}, missing rows: {int(panel['row_missing'].sum())}")
    print(thresholds_table(labels.attrs["thresholds"]).to_string(index=False))


if __name__ == "__main__":
    main()
