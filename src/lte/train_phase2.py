"""Phase 2: centralized breach prediction across rolling-origin folds.

    uv run python -m lte.train_phase2                       # full run, default thresholds
    uv run python -m lte.train_phase2 --percentile 5 --tag p5 --models baselines lgbm

Writes predictions to data/processed/ (gitignored) and metrics to reports/phase2/.
"""

import argparse
import time

import numpy as np
import pandas as pd

from lte.backtest import make_folds
from lte.config import PROCESSED, ROOT, load_sla_config
from lte.evaluate import evaluate
from lte.features import TARGETS, build_features
from lte.labels import make_labels
from lte.models import gru as G
from lte.models import tabular as T

REPORTS = ROOT / "reports" / "phase2"
MODELS_DIR = PROCESSED / "models"
INNER_VAL_DAYS = 56


def run(percentile=None, targets=TARGETS, models=("baselines", "logreg", "lgbm", "gru"),
        tag="main", fold_ids=None) -> pd.DataFrame:
    cfg = load_sla_config()
    H = cfg["labels"]["horizon_days"]
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    labels = make_labels(panel, cfg, percentile)
    thresholds = labels.attrs["thresholds"]
    t0 = time.time()
    X = build_features(panel, labels, thresholds)
    print(f"features: {X.shape} in {time.time() - t0:.0f}s")

    folds = make_folds(panel["date"].min(), panel["date"].max(), horizon=H)
    if fold_ids is not None:
        folds = [f for f in folds if f.k in fold_ids]
    dates = panel["date"]
    seq = G.build_sequences(panel, labels, thresholds, cfg["reference_period"]) if "gru" in models else None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    out = []
    for f in folds:
        t0 = time.time()
        tr, te = f.masks(dates)
        itr, ival = T.inner_split(dates, f.train_end, INNER_VAL_DAYS, H)
        key = panel.loc[te, ["cell", "date"]].reset_index(drop=True)
        Xte = X[te]

        def emit(target, model, score):
            out.append(key.assign(fold=f.k, target=target, model=model, score=np.asarray(score, dtype=float)))

        for t in targets:
            if "baselines" in models:
                emit(t, "persistence", T.persistence(Xte, t))
                emit(t, "history", T.history(Xte, t))
            for task, name in [("y7", "y7"), ("onset7", "onset")]:
                y = labels[f"{task}__{t}"]
                ok = y.notna()
                if ok[tr].sum() == 0 or y[tr & ok].nunique() < 2:
                    continue
                if "logreg" in models:
                    m = T.fit_logreg(X[tr & ok], y[tr & ok].to_numpy())
                    emit(t, f"logreg[{name}]", m.predict_proba(Xte)[:, 1])
                if "lgbm" in models:
                    b = T.fit_lgbm(X[itr & ok], y[itr & ok].to_numpy(), X[ival & ok], y[ival & ok].to_numpy(),
                                   X[tr & ok], y[tr & ok].to_numpy())
                    emit(t, f"lgbm[{name}]", b.predict(Xte))
                    if f.k == 5 and tag == "main":
                        b.save_model(MODELS_DIR / f"lgbm_{name}_{t}_fold{f.k}.txt")

        if seq is not None:
            sd = pd.Series(seq.dates)
            s_itr, s_ival = T.inner_split(sd, f.train_end, INNER_VAL_DAYS, H)
            w = G.GRUConfig().window
            idx_tr = G.sample_index(seq, s_itr.to_numpy(), w)
            idx_val = G.sample_index(seq, s_ival.to_numpy(), w)
            idx_full = G.sample_index(seq, (sd <= f.train_end).to_numpy(), w)
            model, epochs = G.fit_gru(seq, idx_tr, idx_val, idx_full)
            te_dates = sd.between(f.test_start, f.test_end).to_numpy()
            t_idx = np.flatnonzero(te_dates)
            c, tt = np.meshgrid(np.arange(len(seq.cells)), t_idx, indexing="ij")
            idx_te = np.stack([c.ravel(), tt.ravel()], axis=1)
            p = G.predict(model, seq, idx_te, w)
            gkey = pd.DataFrame({"cell": seq.cells[idx_te[:, 0]], "date": seq.dates[idx_te[:, 1]]})
            for j, t in enumerate(TARGETS):
                if t in targets:
                    out.append(gkey.assign(fold=f.k, target=t, model="gru[y7]", score=p[:, j].astype(float)))
            print(f"  gru: {epochs} epochs")
        print(f"fold {f.k} done in {time.time() - t0:.0f}s")

    preds = pd.concat(out, ignore_index=True)
    preds.to_parquet(PROCESSED / f"phase2_preds_{tag}.parquet", index=False)
    metrics = evaluate(preds, labels, horizon=H, clear_days=cfg["labels"]["onset_clear_days"])
    metrics.insert(0, "tail_pct", percentile if percentile is not None else 2)
    REPORTS.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORTS / f"metrics_{tag}.csv", index=False)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--percentile", type=float, default=None)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--models", nargs="+", default=["baselines", "logreg", "lgbm", "gru"])
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    m = run(a.percentile, a.targets, a.models, a.tag, a.folds)
    cols = ["target", "model", "task", "pos", "pr_auc", "roc_auc", "recall@10", "recall@5", "warned %", "median lead (d)"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(m[[c for c in cols if c in m.columns]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
