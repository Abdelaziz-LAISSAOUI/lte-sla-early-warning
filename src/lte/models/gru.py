"""Multi-task GRU over the last L days of a cell's KPIs.

One network predicts the 7-day breach probability for every SLA KPI at once (9 heads).
A single compact model is what Phase 5 will train with federated learning, so all
inputs are per-cell sequences that a site can compute from its own data.

Inputs per cell-day (no information from other sites):
  per KPI: headroom to threshold / reference IQR (clipped), breach flag, observed mask
  traffic: log traffic relative to the cell's own trailing 28-day median
  outage flags, sector-twin and same-site breach counts, calendar, band
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from lte.config import KPIS
from lte.features import TARGETS, headroom
from lte.holidays import calendar_features


@dataclass
class SeqData:
    X: np.ndarray          # [cells, days, features] float32
    Y: np.ndarray          # [cells, days, targets]  float32 with NaN = unknown
    cells: np.ndarray      # cell ids, axis 0
    dates: pd.DatetimeIndex  # axis 1
    feature_names: list[str]


def build_sequences(
    panel: pd.DataFrame, labels: pd.DataFrame, thresholds: dict, ref_period: dict, label_prefix: str = "y7"
) -> SeqData:
    cells = panel["cell"].unique()
    dates = pd.DatetimeIndex(panel["date"].unique()).sort_values()
    C, T = len(cells), len(dates)

    def cube(values: np.ndarray) -> np.ndarray:  # panel is sorted cell, date and complete
        return np.asarray(values, dtype=np.float32).reshape(C, T)

    in_ref = panel["date"].between(pd.Timestamp(ref_period["start"]), pd.Timestamp(ref_period["end"]))
    hr = headroom(panel, thresholds)
    cols, names = [], []
    for k in KPIS:
        q75, q25 = np.nanpercentile(hr.loc[in_ref, k], [75, 25])
        scale = max(q75 - q25, 1e-3)
        h = cube(hr[k].to_numpy())
        cols += [np.nan_to_num(np.clip(h / scale, -5, 5)), np.nan_to_num(cube(labels[f"breach__{k}"])),
                 (~np.isnan(h)).astype(np.float32)]
        names += [f"{k}__headroom", f"{k}__breach", f"{k}__observed"]

    tr = cube(np.log1p(panel["dl_traffic_target"].to_numpy()))
    med = pd.DataFrame(tr.T).rolling(28, min_periods=7).median().to_numpy().T
    cols += [np.nan_to_num(np.clip(tr - med, -3, 3)), cube(panel["is_down"]), cube(panel["is_partial_outage"])]
    names += ["traffic__rel", "is_down", "is_partial_outage"]

    any_b = np.nan_to_num(cube(labels["breach__any"]))
    meta = panel.drop_duplicates("cell").set_index("cell").loc[cells]
    twin_idx = [np.flatnonzero(cells == f"{r.site}_S{r.sector}_{'B3' if r.band == 'B1' else 'B1'}")[0]
                for r in meta.itertuples()]
    site_codes = pd.factorize(meta["site"])[0]
    site_sum = np.zeros_like(any_b)
    for s in np.unique(site_codes):
        m = site_codes == s
        site_sum[m] = any_b[m].sum(axis=0)
    cols += [any_b[twin_idx], (site_sum - any_b) / 5.0]
    names += ["twin__any_breach", "site__others_breaching"]

    cal = calendar_features(pd.Series(dates)).set_index("date").reindex(dates)
    dow = cal["dow"].to_numpy()
    for v, n in [(np.sin(2 * np.pi * dow / 7), "dow_sin"), (np.cos(2 * np.pi * dow / 7), "dow_cos"),
                 (cal["is_weekend"], "weekend"), (cal["is_holiday"], "holiday"), (cal["is_ramadan"], "ramadan")]:
        cols.append(np.broadcast_to(np.asarray(v, dtype=np.float32), (C, T)))
        names.append(n)
    cols.append(np.broadcast_to((meta["band"] == "B3").to_numpy(dtype=np.float32)[:, None], (C, T)))
    names.append("band_b3")

    X = np.stack(cols, axis=-1).astype(np.float32)
    Y = np.stack([cube(labels[f"{label_prefix}__{t}"]) for t in TARGETS], axis=-1)
    return SeqData(X, Y, cells, dates, names)


class GRUNet(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(torch.relu(self.inp(x)))
        return self.head(h[:, -1])


@dataclass
class GRUConfig:
    window: int = 28
    hidden: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-5
    batch_size: int = 512
    max_epochs: int = 15
    patience: int = 3
    seed: int = 7


def sample_index(data: SeqData, date_mask: np.ndarray, window: int) -> np.ndarray:
    """(cell, day) pairs whose day is selected and has a full input window."""
    t_ok = np.flatnonzero(date_mask & (np.arange(len(data.dates)) >= window - 1))
    c, t = np.meshgrid(np.arange(len(data.cells)), t_ok, indexing="ij")
    idx = np.stack([c.ravel(), t.ravel()], axis=1)
    has_label = ~np.isnan(data.Y[idx[:, 0], idx[:, 1]]).all(axis=1)
    return idx[has_label]


def _batch(data: SeqData, idx: np.ndarray, window: int):
    t = idx[:, 1:2] + np.arange(-window + 1, 1)
    x = torch.from_numpy(data.X[idx[:, :1], t])
    y = torch.from_numpy(data.Y[idx[:, 0], idx[:, 1]])
    return x, y


def masked_bce(logits: torch.Tensor, y: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(y)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, torch.nan_to_num(y), pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def pos_weights(data: SeqData, idx: np.ndarray) -> torch.Tensor:
    y = data.Y[idx[:, 0], idx[:, 1]]
    pos = np.nansum(y, axis=0)
    neg = np.sum(~np.isnan(y), axis=0) - pos
    return torch.tensor(np.sqrt(neg / np.maximum(pos, 1)), dtype=torch.float32)


def train_epochs(model, data, idx, cfg: GRUConfig, epochs: int, pw: torch.Tensor, rng) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(len(idx)), max(1, len(idx) // cfg.batch_size)):
            x, y = _batch(data, idx[b], cfg.window)
            opt.zero_grad()
            masked_bce(model(x), y, pw).backward()
            opt.step()


@torch.no_grad()
def predict(model: GRUNet, data: SeqData, idx: np.ndarray, window: int, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(_batch(data, idx[i:i + batch], window)[0])).numpy()
           for i in range(0, len(idx), batch)]
    return np.concatenate(out) if out else np.empty((0, data.Y.shape[-1]), dtype=np.float32)


def mean_ap(y: np.ndarray, p: np.ndarray) -> float:
    from lte.models.tabular import ap
    return float(np.nanmean([ap(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def fit_gru(data: SeqData, train_idx, val_idx, full_idx, cfg: GRUConfig = GRUConfig()) -> tuple[GRUNet, int]:
    """Early-stop on the inner validation window, then refit on all training samples."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    pw = pos_weights(data, train_idx)
    model = GRUNet(data.X.shape[-1], data.Y.shape[-1], cfg.hidden)
    y_val = data.Y[val_idx[:, 0], val_idx[:, 1]]
    best, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        train_epochs(model, data, train_idx, cfg, 1, pw, rng)
        score = mean_ap(y_val, predict(model, data, val_idx, cfg.window))
        if score > best:
            best, best_epoch, bad = score, epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    torch.manual_seed(cfg.seed)
    final = GRUNet(data.X.shape[-1], data.Y.shape[-1], cfg.hidden)
    train_epochs(final, data, full_idx, cfg, best_epoch, pos_weights(data, full_idx), rng)
    return final, best_epoch
