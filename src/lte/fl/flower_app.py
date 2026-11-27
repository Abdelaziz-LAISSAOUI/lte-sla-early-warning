"""Flower deployment of the federated GRU: one SuperNode per site.

The ClientApp calls the same `local_update` as the experiments in `lte.fl.experiment`,
so what was measured is what would be deployed. The ServerApp runs Flower's FedProx
strategy (FedAvg when mu = 0) with all sites every round.

Smoke test in Flower's simulation runtime (19 virtual SuperNodes on this machine):

    uv run python -m lte.fl.flower_app --rounds 2

In a real deployment each SuperNode would run next to one site's OSS export and read
only that site's data; here, in simulation, every node loads the shared processed panel
and keeps only the sample indices of its own site (`partition-id` -> site).
"""

import argparse
import os
from functools import lru_cache

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedProx

from lte.fl import core as F
from lte.models.gru import GRUNet

N_SITES = 19
DEFAULT_FOLD = 5


@lru_cache(maxsize=1)
def _shared(fold: int):
    """Data loading, cached per process (a SuperNode would load only its own site)."""
    from lte.fl.experiment import fold_parts, setup_data

    _, _, seq, site_of, folds = setup_data()
    parts = fold_parts(seq, site_of, folds[fold])
    sites = sorted(parts["full"])
    pw = F.federated_pos_weights(seq, parts["full"])  # in deployment: summed site counts
    return seq, parts, sites, pw


def _site(context: Context, fold: int):
    seq, parts, sites, pw = _shared(fold)
    site = sites[int(context.node_config["partition-id"]) % len(sites)]
    return seq, parts, site, pw


def _model(seq, arrays: ArrayRecord) -> GRUNet:
    m = GRUNet(seq.X.shape[-1], seq.Y.shape[-1])
    m.load_state_dict(arrays.to_torch_state_dict())
    return m


client_app = ClientApp()


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    cfg_in = msg.content["config"]
    fold = int(cfg_in.get("fold", DEFAULT_FOLD))
    seq, parts, site, pw = _site(context, fold)
    model = _model(seq, msg.content["arrays"])
    cfg = F.FLConfig(lr=float(cfg_in.get("lr", 1e-3)), local_epochs=int(cfg_in.get("local-epochs", 1)),
                     mu=float(cfg_in.get("proximal-mu", 0.0)))
    idx = parts["full"][site]
    rng = np.random.default_rng(cfg.seed + int(cfg_in.get("server-round", 0)))
    F.local_update(model, seq, idx, 28, cfg, pw, rng)
    return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()),
                               "metrics": MetricRecord({"num-examples": len(idx)})}), reply_to=msg)


@client_app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    fold = int(msg.content["config"].get("fold", DEFAULT_FOLD))
    seq, parts, site, pw = _site(context, fold)
    model = _model(seq, msg.content["arrays"])
    idx = parts["val"][site]
    loss = F.federated_val_loss(model, seq, {site: idx}, 28, pw)
    return Message(RecordDict({"metrics": MetricRecord({"val-loss": loss, "num-examples": len(idx)})}),
                   reply_to=msg)


server_app = ServerApp()


@server_app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    torch.manual_seed(7)
    seq = _shared(int(rc.get("fold", DEFAULT_FOLD)))[0]
    init = GRUNet(seq.X.shape[-1], seq.Y.shape[-1])
    strategy = FedProx(fraction_train=1.0, fraction_evaluate=1.0, min_available_nodes=N_SITES,
                       min_train_nodes=N_SITES, min_evaluate_nodes=N_SITES,
                       proximal_mu=float(rc.get("proximal-mu", 0.0)))
    result = strategy.start(
        grid=grid, initial_arrays=ArrayRecord(init.state_dict()), num_rounds=int(rc.get("num-server-rounds", os.environ.get("LTE_FL_ROUNDS", 2))),
        train_config=ConfigRecord({"lr": float(rc.get("lr", 1e-3)), "local-epochs": int(rc.get("local-epochs", 1)),
                                   "fold": int(rc.get("fold", DEFAULT_FOLD))}),
        evaluate_config=ConfigRecord({"fold": int(rc.get("fold", DEFAULT_FOLD))}),
    )
    print("federated val loss per round:",
          {r: round(float(m["val-loss"]), 4) for r, m in result.evaluate_metrics_clientapp.items()})


def simulate(rounds: int) -> None:
    from flwr.simulation import run_simulation

    os.environ["LTE_FL_ROUNDS"] = str(rounds)  # run_simulation takes no run_config; read in main()
    run_simulation(server_app, client_app, num_supernodes=N_SITES,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0},
                                   "init_args": {"num_cpus": 2}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    # Ray pickles the apps by module path; objects defined in __main__ cannot be found by the
    # workers, so run the simulation through the importable module.
    from lte.fl import flower_app

    flower_app.simulate(ap.parse_args().rounds)
