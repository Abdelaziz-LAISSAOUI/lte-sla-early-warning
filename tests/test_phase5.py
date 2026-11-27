import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from lte.fl import core as F
from lte.models.gru import GRUNet, SeqData


def _toy(n_cells=6, T=60, n_feat=4, n_out=2, seed=0) -> SeqData:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, T, n_feat)).astype(np.float32)
    Y = (rng.random((n_cells, T, n_out)) < 0.2).astype(np.float32)
    Y[0, :5] = np.nan
    cells = np.array([f"SITE_0{1 + i // 3}_S{i % 3 + 1}_B1" for i in range(n_cells)])
    return SeqData(X, Y, cells, pd.date_range("2024-01-01", periods=T), [f"f{i}" for i in range(n_feat)])


def test_site_partition_keeps_each_site_to_its_own_cells():
    d = _toy()
    site_of = {c: c[:7] for c in d.cells}
    idx = np.stack(np.meshgrid(np.arange(6), np.arange(10, 20), indexing="ij"), -1).reshape(-1, 2)
    parts = F.site_partition(d, site_of, idx)
    assert set(parts) == {"SITE_01", "SITE_02"}
    for s, i in parts.items():
        assert {d.cells[c][:7] for c in i[:, 0]} == {s}
    assert sum(len(i) for i in parts.values()) == len(idx)


def test_aggregate_is_weighted_average_and_momentum_accumulates():
    g = [np.zeros(3, dtype=np.float32)]
    clients = [[np.ones(3, dtype=np.float32)], [np.full(3, 4, dtype=np.float32)]]
    cfg = F.FLConfig()
    out = F.aggregate(g, clients, [3, 1], cfg, np.random.default_rng(0))
    np.testing.assert_allclose(out[0], 0.75 * 1 + 0.25 * 4)
    mcfg = F.FLConfig(server_opt="avgm", server_momentum=0.5)
    buf = {}
    out1 = F.aggregate(g, clients, [1, 1], mcfg, np.random.default_rng(0), buf)
    out2 = F.aggregate(out1, [[c[0] + out1[0]] for c in clients], [1, 1], mcfg, np.random.default_rng(0), buf)
    np.testing.assert_allclose(out2[0] - out1[0], 0.5 * 2.5 + 2.5)  # momentum adds half of last step


def test_dp_clipping_bounds_each_site_contribution():
    g = [np.zeros(4, dtype=np.float32)]
    clients = [[np.full(4, 100.0, dtype=np.float32)], [np.zeros(4, dtype=np.float32)]]
    out = F.aggregate(g, clients, [1000, 1], F.FLConfig(dp_clip=1.0), np.random.default_rng(0))
    # the big site's update is clipped to norm 1 and weights become equal
    np.testing.assert_allclose(np.linalg.norm(out[0]), 0.5, rtol=1e-5)


def test_histogram_ap_matches_exact_ap():
    rng = np.random.default_rng(3)
    y = (rng.random((5000, 2)) < 0.1).astype(float)
    s = np.clip(0.3 * y + rng.random((5000, 2)) * 0.7, 0, 1)
    pos, neg = F.score_histograms(s, y)
    ap = F.ap_from_histograms(pos, neg)
    for j in range(2):
        assert abs(ap[j] - average_precision_score(y[:, j], s[:, j])) < 0.01


def test_federated_training_runs_and_fedprox_stays_closer_to_global():
    d = _toy()
    site_of = {c: c[:7] for c in d.cells}
    idx = np.stack(np.meshgrid(np.arange(6), np.arange(10, 60), indexing="ij"), -1).reshape(-1, 2)
    parts = F.site_partition(d, site_of, idx)
    pw = F.federated_pos_weights(d, parts)
    model, hist = F.federated_train(d, parts, rounds=2, window=8, cfg=F.FLConfig(batch_size=16), pw=pw, hidden=8,
                                    on_round=lambda r, m: {"loss": F.federated_val_loss(m, d, parts, 8, pw)})
    assert [h["round"] for h in hist] == [1, 2] and np.isfinite(hist[-1]["loss"])

    def drift(mu):
        torch.manual_seed(0)
        m = GRUNet(4, 2, 8)
        g = [p.detach().clone() for p in m.parameters()]
        F.local_update(m, d, parts["SITE_01"], 8, F.FLConfig(batch_size=16, lr=1e-2, mu=mu), pw,
                       np.random.default_rng(0), epochs=3)
        return sum(float(((p - a) ** 2).sum()) for p, a in zip(m.parameters(), g))

    assert drift(10.0) < drift(0.0)
