"""Phase 5 experiments: centralized vs local-only vs federated (FedAvg, FedProx, personalized).

    uv run python -m lte.fl.experiment tune  <setup>      # fold 0 inner validation curves
    uv run python -m lte.fl.experiment fold  <k> [setups]  # train on fold k, predict its test window
    uv run python -m lte.fl.experiment report               # merge folds, metrics, per-site table

Protocol. Round / epoch counts are chosen once on fold 0's inner validation window (by
validation loss, which sites can compute and report), then fixed for every fold. Every
setup then trains on all data up to the fold's train_end and is scored on the same test
days as Phase 2, with the same metrics.
"""

import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from lte.backtest import make_folds
from lte.config import PROCESSED, ROOT, load_sla_config
from lte.features import TARGETS
from lte.fl import core as F
from lte.labels import make_labels
from lte.models import gru as G
from lte.models.tabular import inner_split

REPORTS = ROOT / "reports" / "phase5"
OUT = PROCESSED / "phase5"
WINDOW = G.GRUConfig().window
INNER_VAL_DAYS = 56
torch.set_num_threads(int(os.environ.get("LTE_THREADS", 2)))  # folds run in parallel

# chosen from the fold-0 tuning curves (see notebook 05); filled in after `tune`
CHOSEN = json.loads((REPORTS / "chosen.json").read_text()) if (REPORTS / "chosen.json").exists() else {}


def setup_data():
    cfg = load_sla_config()
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg)
    seq = G.build_sequences(panel, labels, labels.attrs["thresholds"], cfg["reference_period"])
    site_of = panel.drop_duplicates("cell").set_index("cell")["site"].to_dict()
    folds = make_folds(panel["date"].min(), panel["date"].max(), horizon=cfg["labels"]["horizon_days"])
    return cfg, labels, seq, site_of, folds


def fold_parts(seq, site_of, fold, H=7):
    sd = pd.Series(seq.dates)
    itr, ival = inner_split(sd, fold.train_end, INNER_VAL_DAYS, H)
    full = (sd <= fold.train_end).to_numpy()
    idx = {n: G.sample_index(seq, m.to_numpy() if hasattr(m, "to_numpy") else m, WINDOW)
           for n, m in [("inner", itr), ("val", ival), ("full", full)]}
    t_idx = np.flatnonzero(sd.between(fold.test_start, fold.test_end).to_numpy())
    c, tt = np.meshgrid(np.arange(len(seq.cells)), t_idx, indexing="ij")
    idx["test"] = np.stack([c.ravel(), tt.ravel()], axis=1)
    return {n: F.site_partition(seq, site_of, i) for n, i in idx.items()}


def val_metrics(models, seq, val_parts, pw):
    """Federated val loss + (diagnostic, centralized) mean AP over targets."""
    if isinstance(models, dict):
        loss_num, n = 0.0, 0
        for s, idx in val_parts.items():
            m = F.federated_val_loss(models[s], seq, {s: idx}, WINDOW, pw)
            k = int(np.sum(~np.isnan(seq.Y[idx[:, 0], idx[:, 1]])))
            loss_num, n = loss_num + m * k, n + k
        loss = loss_num / max(n, 1)
    else:
        loss = F.federated_val_loss(models, seq, val_parts, WINDOW, pw)
    preds = F.predict_by_site(models, seq, val_parts, WINDOW)
    y = np.concatenate([seq.Y[i[:, 0], i[:, 1]] for i in val_parts.values()])
    p = np.concatenate([preds[s] for s in val_parts])
    return {"val_loss": loss, "val_mean_ap": G.mean_ap(y, p),  # exact, for checking only
            "val_fed_ap": F.federated_mean_ap(models, seq, val_parts, WINDOW)}  # what selection uses


# --- setups ----------------------------------------------------------------------------
SETUPS = {
    "central": {},
    "local": {},
    "fedavg": {"mu": 0.0},
    "fedprox_0.01": {"mu": 0.01},
    "fedprox_0.1": {"mu": 0.1},
    "fedavg_lr2e-3_e2": {"lr": 2e-3, "local_epochs": 2},
    "fedavg_lr1e-3_e3": {"lr": 1e-3, "local_epochs": 3},
    "fedavgm_lr1e-3": {"lr": 1e-3, "server_opt": "avgm"},
    "fedavg_sgd": {"optimizer": "sgd", "lr": 0.05},
    "fedadam_sgd": {"optimizer": "sgd", "lr": 0.05, "server_opt": "adam", "server_lr": 3e-3},
    "fedavg_stateful": {"stateful": True},
    "fedavg_s10": {"local_steps": 10, "lr": 1e-3},
    "fedavg_s10_stateful": {"local_steps": 10, "stateful": True},
    "fedavg_stateful_lr1e-3": {"stateful": True, "lr": 1e-3},
    "fedavg_stateful_lr2e-3": {"stateful": True, "lr": 2e-3},
    "fedprox_stateful_0.01": {"stateful": True, "lr": 1e-3, "mu": 0.01},
    "fedprox_stateful_0.1": {"stateful": True, "lr": 1e-3, "mu": 0.1},
}


def tune(name: str, max_steps: int = 40) -> pd.DataFrame:
    if "local_steps" in SETUPS.get(name, {}):
        max_steps = 200
    if name.startswith("fedprox_stateful"):
        max_steps = 32
    cfg, labels, seq, site_of, folds = setup_data()
    parts = fold_parts(seq, site_of, folds[0])
    pw = F.federated_pos_weights(seq, parts["inner"])
    rows = []
    t0 = time.time()

    def log(r):
        r["sec"] = round(time.time() - t0)
        rows.append(r)
        print(name, r, flush=True)

    if name == "central":
        gc = G.GRUConfig()
        torch.manual_seed(gc.seed)
        rng = np.random.default_rng(gc.seed)
        all_idx = np.concatenate(list(parts["inner"].values()))
        model = G.GRUNet(seq.X.shape[-1], seq.Y.shape[-1], gc.hidden)
        for e in range(1, 26):
            G.train_epochs(model, seq, all_idx, gc, 1, pw, rng)
            log({"step": e, **val_metrics(model, seq, parts["val"], pw)})
    elif name == "local":
        fc = F.FLConfig()
        models = {}
        for s in parts["inner"]:
            torch.manual_seed(fc.seed)
            models[s] = G.GRUNet(seq.X.shape[-1], seq.Y.shape[-1])
        rng = np.random.default_rng(fc.seed)
        for e in range(1, 31):
            for s, idx in parts["inner"].items():
                F.local_update(models[s], seq, idx, WINDOW, fc, pw, rng, epochs=1)
            log({"step": e, **val_metrics(models, seq, parts["val"], pw)})
    elif name.startswith("personal"):
        # fine-tune the tuned FedAvg model on each site, lower learning rate
        fc = fed_config(CHOSEN["fed_setup"])
        g, _ = F.federated_train(seq, parts["inner"], CHOSEN["fed_rounds"], WINDOW, fc, pw)
        ft = replace(fc, lr=float(name.split("_")[1]) if "_" in name else 2e-4, stateful=False, local_steps=None)
        log({"step": 0, **val_metrics(g, seq, parts["val"], pw)})
        models = F.personalize(g, seq, parts["inner"], WINDOW, ft, pw, epochs=0)
        rng = np.random.default_rng(fc.seed)
        for e in range(1, 9):
            for s, idx in parts["inner"].items():
                F.local_update(models[s], seq, idx, WINDOW, ft, pw, rng, epochs=1)
            log({"step": e, **val_metrics(models, seq, parts["val"], pw)})
    elif name == "sanity_onesite":  # FedAvg with one client holding everything = central training
        fc = F.FLConfig()
        one = {"all": np.concatenate(list(parts["inner"].values()))}
        F.federated_train(seq, one, 15, WINDOW, fc, pw,
                          on_round=lambda r, m: log({"step": r, **val_metrics(m, seq, parts["val"], pw)}))
    else:
        fc = F.FLConfig(**SETUPS[name])
        every = 5 if fc.local_steps else 1  # evaluate every few rounds when rounds are short
        F.federated_train(seq, parts["inner"], max_steps, WINDOW, fc, pw,
                          on_round=lambda r, m: log({"step": r, **val_metrics(m, seq, parts["val"], pw)})
                          if r % every == 0 else None)
    df = pd.DataFrame(rows).assign(setup=name)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / f"tune_{name}.csv", index=False)
    return df


# --- per-fold training with the chosen settings -----------------------------------------
def _emit(out, seq, parts_test, preds, fold, model):
    for site, idx in parts_test.items():
        p = preds[site]
        key = pd.DataFrame({"cell": seq.cells[idx[:, 0]], "date": seq.dates[idx[:, 1]]})
        for j, t in enumerate(TARGETS):
            out.append(key.assign(fold=fold, target=t, model=model, score=p[:, j].astype(float)))


def fed_config(name: str, **over) -> F.FLConfig:
    return F.FLConfig(**{**SETUPS[name], **over})


def run_fold(k: int, setups: list[str]) -> None:
    cfg, labels, seq, site_of, folds = setup_data()
    fold = folds[k]
    parts = fold_parts(seq, site_of, fold)
    pw = F.federated_pos_weights(seq, parts["full"])
    OUT.mkdir(parents=True, exist_ok=True)
    out, info = [], []
    for name in setups:
        t0 = time.time()
        torch.manual_seed(7)
        if name == "central":
            gc = G.GRUConfig()
            rng = np.random.default_rng(gc.seed)
            m = G.GRUNet(seq.X.shape[-1], seq.Y.shape[-1], gc.hidden)
            G.train_epochs(m, seq, np.concatenate(list(parts["full"].values())), gc, CHOSEN["central"], pw, rng)
            preds, rounds = F.predict_by_site(m, seq, parts["test"], WINDOW), 0
        elif name == "local":
            ms = F.local_only(seq, parts["full"], WINDOW, F.FLConfig(), pw, CHOSEN["local"])
            preds, rounds = F.predict_by_site(ms, seq, parts["test"], WINDOW), 0
        elif name in ("fedavg", "fedprox"):
            over = {"mu": CHOSEN["fedprox_mu"]} if name == "fedprox" else {}
            fc = fed_config(CHOSEN["fed_setup"], **over)
            rounds = CHOSEN["fedprox_rounds"] if name == "fedprox" else CHOSEN["fed_rounds"]
            g, _ = F.federated_train(seq, parts["full"], rounds, WINDOW, fc, pw)
            preds = F.predict_by_site(g, seq, parts["test"], WINDOW)
            if name == "fedavg":
                torch.save(g.state_dict(), OUT / f"fedavg_fold{k}.pt")
                ft = replace(fc, lr=CHOSEN["personal_lr"], stateful=False, local_steps=None)
                pers = F.personalize(g, seq, parts["full"], WINDOW, ft, pw, CHOSEN["personal_epochs"])
                _emit(out, seq, parts["test"], F.predict_by_site(pers, seq, parts["test"], WINDOW), k, "fedavg+finetune")
        else:
            raise ValueError(name)
        _emit(out, seq, parts["test"], preds, k, name)
        n_params = sum(p.numel() for p in G.GRUNet(seq.X.shape[-1], seq.Y.shape[-1]).parameters())
        info.append({"fold": k, "setup": name, "rounds": rounds, "sec": round(time.time() - t0),
                     "params": n_params, "upload_MB_per_site": rounds * n_params * 4 / 1e6})
        print(info[-1], flush=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"preds_fold{k}_{'-'.join(setups)}.parquet", index=False)
    pd.DataFrame(info).to_csv(OUT / f"info_fold{k}_{'-'.join(setups)}.csv", index=False)


def dp_run(k: int, z: float, clip: float) -> None:
    """One DP-FedAvg run on fold k: clip each site's update to `clip`, noise multiplier z."""
    cfg, labels, seq, site_of, folds = setup_data()
    parts = fold_parts(seq, site_of, folds[k])
    pw = F.federated_pos_weights(seq, parts["full"])
    fc = fed_config(CHOSEN["fed_setup"], dp_clip=clip, dp_noise=z)
    g, _ = F.federated_train(seq, parts["full"], CHOSEN["fed_rounds"], WINDOW, fc, pw)
    out = []
    _emit(out, seq, parts["test"], F.predict_by_site(g, seq, parts["test"], WINDOW), k, f"dp z={z:g}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(OUT / f"dp_fold{k}_z{z:g}.parquet", index=False)
    print({"fold": k, "z": z, "clip": clip, "epsilon": F.dp_epsilon(z, CHOSEN["fed_rounds"])}, flush=True)


def update_norms(k: int, rounds: int = 3) -> list[float]:
    """Typical L2 norm of a site's update in the first rounds (to set the DP clip)."""
    cfg, labels, seq, site_of, folds = setup_data()
    parts = fold_parts(seq, site_of, folds[k])
    pw = F.federated_pos_weights(seq, parts["full"])
    fc = fed_config(CHOSEN["fed_setup"])
    norms = []
    orig = F.aggregate

    def spy(g, states, w, c, rng, st=None):
        norms.extend(float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(s_, g)))) for s_ in states)
        return orig(g, states, w, c, rng, st)

    F.aggregate = spy
    try:
        F.federated_train(seq, parts["full"], rounds, WINDOW, fc, pw)
    finally:
        F.aggregate = orig
    return norms


def dp_report(k: int = 5, clip: float | None = None) -> pd.DataFrame:
    """Mean PR-AUC (8 KPIs) on fold k for the DP runs vs the non-private FedAvg."""
    from lte.config import KPIS
    from lte.evaluate import evaluate

    cfg = load_sla_config()
    labels = make_labels(pd.read_parquet(PROCESSED / "panel.parquet"), cfg)
    base = pd.concat([pd.read_parquet(f) for f in OUT.glob(f"preds_fold{k}_*.parquet")])
    base = base[base["model"] == "fedavg"].assign(model="dp z=none (no clipping)")
    runs = [pd.read_parquet(f) for f in sorted(OUT.glob(f"dp_fold{k}_z*.parquet"))]
    mm = evaluate(pd.concat([base, *runs], ignore_index=True), labels)
    mm = mm[mm["target"].isin(KPIS)]
    out = mm.pivot_table(index="model", columns="task", values="pr_auc", aggfunc="mean")
    out.columns = [f"mean PR-AUC {c}" for c in out.columns]
    out["z"] = [np.nan if "none" in i else float(i.split("=")[1]) for i in out.index]
    out["epsilon"] = [np.inf if np.isnan(z) or z == 0 else F.dp_epsilon(z, CHOSEN["fed_rounds"]) for z in out["z"]]
    out["clip"] = clip
    out = out.sort_values("z", na_position="first").reset_index()
    out.to_csv(REPORTS / "dp.csv", index=False)
    return out


def report() -> pd.DataFrame:
    from lte.evaluate import evaluate

    cfg = load_sla_config()
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg)
    preds = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("preds_fold*.parquet"))], ignore_index=True)
    p2 = pd.read_parquet(PROCESSED / "phase2_preds_main.parquet")
    p2 = p2[p2["model"].isin(["gru[y7]", "lgbm[y7]"])].replace({"model": {"gru[y7]": "phase2 gru (central)",
                                                                           "lgbm[y7]": "phase2 lgbm (central)"}})
    allp = pd.concat([preds, p2], ignore_index=True)
    m = evaluate(allp, labels, horizon=cfg["labels"]["horizon_days"], clear_days=cfg["labels"]["onset_clear_days"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    m.to_csv(REPORTS / "metrics.csv", index=False)

    # per site: mean PR-AUC over the 8 KPI targets, all cells (y7)
    site = allp.merge(labels[["cell", "date", *[f"y7__{t}" for t in TARGETS]]], on=["cell", "date"])
    site["site"] = site["cell"].str[:7]
    rows = []
    from lte.config import KPIS
    for (s, mdl), g in site[site["target"].isin(KPIS)].groupby(["site", "model"]):
        aps = []
        for t, gt in g.groupby("target"):
            y = gt[f"y7__{t}"].to_numpy(dtype=float)
            ok = ~np.isnan(y)
            if 0 < y[ok].sum() < ok.sum():
                from sklearn.metrics import average_precision_score
                aps.append(average_precision_score(y[ok], gt["score"].to_numpy()[ok]))
        pos = int(np.nansum([g.loc[g["target"] == t, f"y7__{t}"].sum() for t in KPIS]))
        rows.append({"site": s, "model": mdl, "mean_pr_auc": np.mean(aps) if aps else np.nan,
                     "targets_scored": len(aps), "positives": pos})
    ps = pd.DataFrame(rows)
    ps.to_csv(REPORTS / "per_site.csv", index=False)
    info = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("info_fold*.csv"))], ignore_index=True)
    info.to_csv(REPORTS / "runs.csv", index=False)
    return m


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        tune(sys.argv[2])
    elif cmd == "fold":
        run_fold(int(sys.argv[2]), sys.argv[3:] or ["central", "local", "fedavg", "fedprox"])
    elif cmd == "norms":
        n = update_norms(int(sys.argv[2]))
        print("update norm median", np.median(n), "p90", np.percentile(n, 90))
    elif cmd == "dp":
        dp_run(int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "dp_report":
        print(dp_report(5, float(sys.argv[2]) if len(sys.argv) > 2 else None).round(3).to_string(index=False))
    elif cmd == "report":
        with pd.option_context("display.width", 220, "display.max_rows", 300):
            print(report().round(3).to_string(index=False))
