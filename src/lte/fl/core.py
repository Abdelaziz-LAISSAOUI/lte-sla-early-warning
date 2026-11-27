"""Federated training of the Phase 2 multi-task GRU, one client per site (cross-silo).

Each of the 19 sites keeps its own cells' sequences. Every round, all sites start from
the global weights, train locally, and send back weights only; the server averages
them, weighted by each site's number of training samples (FedAvg). FedProx adds a
proximal term mu/2 * ||w - w_global||^2 to the local loss, which keeps sites with very
different data (e.g. one chronic site) from pulling the model too far.

This module is the training engine used by the experiments (in-process, deterministic,
fast on one CPU). `lte.fl.flower_app` wraps the same `local_update` in a Flower
ClientApp/ServerApp for a real deployment.

What a site needs from outside its own data: the SLA thresholds and the headroom scale
(shared contract constants) and the positive-class weights, computed from per-site
label counts (a sum, safe to share as a federated statistic).
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from lte.models.gru import GRUNet, SeqData, _batch, masked_bce, predict


@dataclass
class FLConfig:
    local_epochs: int = 1
    local_steps: int | None = None  # if set: this many mini-batches per round instead of epochs
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-5
    mu: float = 0.0              # FedProx proximal weight (0 = FedAvg)
    dp_clip: float | None = None  # server-side DP: clip each site's update to this L2 norm
    dp_noise: float = 0.0         # Gaussian noise std = dp_noise * dp_clip / n_sites on the average
    optimizer: str = "adam"       # local optimizer: "adam" or "sgd"
    stateful: bool = False        # keep each site's optimizer state between rounds (cross-silo)
    sgd_momentum: float = 0.0
    server_opt: str = "avg"       # "avg" (FedAvg), "avgm" (FedAvgM, Hsu 2019), "adam" (FedAdam, Reddi 2021)
    server_lr: float = 1.0
    server_momentum: float = 0.9  # used by avgm
    server_betas: tuple = (0.9, 0.99)
    server_tau: float = 1e-3      # FedAdam adaptivity floor
    seed: int = 7


def site_partition(data: SeqData, site_of_cell: dict[str, str], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Split (cell, day) sample indices by the site that owns the cell."""
    sites = np.array([site_of_cell[c] for c in data.cells])[idx[:, 0]]
    return {s: idx[sites == s] for s in sorted(set(sites))}


def federated_pos_weights(data: SeqData, parts: dict[str, np.ndarray]) -> torch.Tensor:
    """sqrt(neg/pos) per target from per-site counts (only sums leave each site)."""
    pos = sum(np.nansum(data.Y[i[:, 0], i[:, 1]], axis=0) for i in parts.values())
    n = sum(np.sum(~np.isnan(data.Y[i[:, 0], i[:, 1]]), axis=0) for i in parts.values())
    return torch.tensor(np.sqrt((n - pos) / np.maximum(pos, 1)), dtype=torch.float32)


def get_state(model: torch.nn.Module) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]


def set_state(model: torch.nn.Module, state: list[np.ndarray]) -> None:
    model.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in zip(model.state_dict(), state)})


def make_optimizer(model, cfg: FLConfig):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.sgd_momentum,
                               weight_decay=cfg.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def local_update(model: GRUNet, data: SeqData, idx: np.ndarray, window: int, cfg: FLConfig, pw: torch.Tensor,
                 rng: np.random.Generator, epochs: int | None = None, opt_state: dict | None = None) -> dict:
    """Train `model` in place on one site's samples. FedProx term if cfg.mu > 0.
    Returns the optimizer state (kept by the site between rounds when cfg.stateful)."""
    epochs = cfg.local_epochs if epochs is None else epochs
    anchor = [p.detach().clone() for p in model.parameters()] if cfg.mu > 0 else None
    opt = make_optimizer(model, cfg)
    if opt_state:
        opt.load_state_dict(opt_state)
    model.train()
    n_batches = max(1, len(idx) // cfg.batch_size)
    if cfg.local_steps is not None and epochs == cfg.local_epochs:
        batches = [rng.choice(len(idx), size=min(cfg.batch_size, len(idx)), replace=False)
                   for _ in range(cfg.local_steps)]
    else:
        batches = [b for _ in range(epochs) for b in np.array_split(rng.permutation(len(idx)), n_batches)]
    for b in batches:
        x, y = _batch(data, idx[b], window)
        loss = masked_bce(model(x), y, pw)
        if anchor is not None:
            loss = loss + cfg.mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return opt.state_dict()


def aggregate(global_state, client_states, weights, cfg: FLConfig, rng: np.random.Generator,
              server_state: dict | None = None):
    """Weighted average of client updates; optional clipping + noise (DP-FedAvg), then the
    server step: plain (FedAvg), momentum (FedAvgM) or Adam (FedAdam) on the averaged update.
    `server_state` holds the server optimizer buffers, updated in place."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    deltas = [[c - g for c, g in zip(cs, global_state)] for cs in client_states]
    if cfg.dp_clip is not None:
        clipped = []
        for d in deltas:
            norm = np.sqrt(sum(float((x ** 2).sum()) for x in d))
            clipped.append([x * min(1.0, cfg.dp_clip / max(norm, 1e-12)) for x in d])
        deltas = clipped
        w = np.full(len(deltas), 1 / len(deltas))  # DP needs equal, data-independent weights
    avg = [sum(wi * d[j] for wi, d in zip(w, deltas)) for j in range(len(global_state))]
    if cfg.dp_clip is not None and cfg.dp_noise > 0:
        std = cfg.dp_noise * cfg.dp_clip / len(deltas)
        avg = [a + rng.normal(0, std, size=a.shape).astype(a.dtype) for a in avg]
    st = server_state if server_state is not None else {}
    if cfg.server_opt == "avgm":
        m = st.setdefault("m", [np.zeros_like(a) for a in avg])
        for j, a in enumerate(avg):
            m[j] = cfg.server_momentum * m[j] + a
        step = m
    elif cfg.server_opt == "adam":
        b1, b2 = cfg.server_betas
        m = st.setdefault("m", [np.zeros_like(a) for a in avg])
        v = st.setdefault("v", [np.full_like(a, cfg.server_tau ** 2) for a in avg])
        step = []
        for j, a in enumerate(avg):
            m[j] = b1 * m[j] + (1 - b1) * a
            v[j] = b2 * v[j] + (1 - b2) * a * a
            step.append(m[j] / (np.sqrt(v[j]) + cfg.server_tau))
    else:
        step = avg
    return [g + (cfg.server_lr * a).astype(g.dtype) for g, a in zip(global_state, step)]


@torch.no_grad()
def federated_val_loss(model, data, parts: dict[str, np.ndarray], window: int, pw) -> float:
    """Sum of per-site loss sums / total labels: computable from what sites report."""
    model.eval()
    tot, n = 0.0, 0
    for idx in parts.values():
        if len(idx) == 0:
            continue
        x, y = _batch(data, idx, window)
        m = ~torch.isnan(y)
        tot += float(masked_bce(model(x), y, pw) * m.sum())
        n += int(m.sum())
    return tot / max(n, 1)


def federated_train(data: SeqData, parts: dict[str, np.ndarray], rounds: int, window: int, cfg: FLConfig,
                    pw: torch.Tensor, hidden: int = 64, on_round=None) -> tuple[GRUNet, list[dict]]:
    """FedAvg / FedProx over all sites every round. Returns the global model and history.
    `on_round(r, model) -> dict` may add diagnostics to the history after each round."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GRUNet(data.X.shape[-1], data.Y.shape[-1], hidden)
    g = get_state(model)
    sites = [s for s in parts if len(parts[s])]
    hist, server_state, opt_states = [], {}, {}
    for r in range(1, rounds + 1):
        states, weights = [], []
        for s in sites:
            local = deepcopy(model)
            set_state(local, g)
            st = local_update(local, data, parts[s], window, cfg, pw, rng,
                              opt_state=opt_states.get(s) if cfg.stateful else None)
            if cfg.stateful:
                opt_states[s] = st
            states.append(get_state(local))
            weights.append(len(parts[s]))
        g = aggregate(g, states, weights, cfg, rng, server_state)
        set_state(model, g)
        h = {"round": r}
        if on_round is not None:
            h.update(on_round(r, model) or {})
        hist.append(h)
    return model, hist


def personalize(global_model: GRUNet, data: SeqData, parts: dict[str, np.ndarray], window: int, cfg: FLConfig,
                pw: torch.Tensor, epochs: int) -> dict[str, GRUNet]:
    """Each site fine-tunes the global model on its own data (no communication)."""
    rng = np.random.default_rng(cfg.seed)
    out = {}
    for s, idx in parts.items():
        m = deepcopy(global_model)
        if len(idx) and epochs > 0:
            local_update(m, data, idx, window, cfg, pw, rng, epochs=epochs)
        out[s] = m
    return out


def local_only(data: SeqData, parts: dict[str, np.ndarray], window: int, cfg: FLConfig, pw: torch.Tensor,
               epochs: int, hidden: int = 64) -> dict[str, GRUNet]:
    """Each site trains its own model from scratch on its own data only."""
    out = {}
    for s, idx in parts.items():
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        m = GRUNet(data.X.shape[-1], data.Y.shape[-1], hidden)
        if len(idx):
            local_update(m, data, idx, window, cfg, pw, rng, epochs=epochs)
        out[s] = m
    return out


def predict_by_site(models: dict[str, GRUNet] | GRUNet, data: SeqData, parts: dict[str, np.ndarray],
                    window: int) -> dict[str, np.ndarray]:
    return {s: predict(models[s] if isinstance(models, dict) else models, data, idx, window)
            for s, idx in parts.items()}


# --- federated evaluation -----------------------------------------------------------------
N_BINS = 1000


def score_histograms(scores: np.ndarray, y: np.ndarray, bins: int = N_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Per target: counts of positive / negative labels per score bin. This is all a site
    reports for evaluation; no individual labels or scores leave the site."""
    T = y.shape[1]
    pos, neg = np.zeros((T, bins)), np.zeros((T, bins))
    b = np.clip((scores * bins).astype(int), 0, bins - 1)
    for j in range(T):
        ok = ~np.isnan(y[:, j])
        pos[j] = np.bincount(b[ok & (y[:, j] == 1), j], minlength=bins)
        neg[j] = np.bincount(b[ok & (y[:, j] == 0), j], minlength=bins)
    return pos, neg


def ap_from_histograms(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Average precision per target from summed histograms (thresholds at bin edges)."""
    tp = np.cumsum(pos[:, ::-1], axis=1)
    fp = np.cumsum(neg[:, ::-1], axis=1)
    P = tp[:, -1:]
    prec = tp / np.maximum(tp + fp, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(P[:, 0] > 0, (prec * pos[:, ::-1]).sum(axis=1) / P[:, 0], np.nan)


def federated_mean_ap(models, data: SeqData, parts: dict[str, np.ndarray], window: int) -> float:
    pos, neg = 0, 0
    for s, idx in parts.items():
        if len(idx) == 0:
            continue
        m = models[s] if isinstance(models, dict) else models
        p, n = score_histograms(predict(m, data, idx, window), data.Y[idx[:, 0], idx[:, 1]])
        pos, neg = pos + p, neg + n
    return float(np.nanmean(ap_from_histograms(pos, neg)))


def model_bytes(model: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.state_dict().values())


def dp_epsilon(noise_multiplier: float, rounds: int, delta: float = 1e-3) -> float:
    """Site-level (epsilon, delta) for DP-FedAvg with every site in every round.

    Each round is a Gaussian mechanism on the sum of clipped updates (sensitivity C, noise
    std z*C). Renyi DP of order a: a / (2 z^2) per round, adding up over rounds; converted
    with eps = RDP + log(1/delta) / (a - 1), minimised over a. No subsampling amplification:
    all 19 sites take part every round, which is why epsilon stays large unless z is large.
    """
    if noise_multiplier <= 0:
        return float("inf")
    a = np.linspace(1.01, 500, 50_000)
    return float(np.min(rounds * a / (2 * noise_multiplier ** 2) + np.log(1 / delta) / (a - 1)))
