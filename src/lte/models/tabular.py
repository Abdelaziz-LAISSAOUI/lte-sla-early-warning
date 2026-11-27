"""Baselines, logistic regression and LightGBM on the tabular features."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LGBM_PARAMS = {
    "objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 100,
    "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "num_threads": 4, "seed": 7, "deterministic": True, "force_row_wise": True,
}


def persistence(X: pd.DataFrame, target: str) -> np.ndarray:
    """Breaching today -> will breach. Ties broken by the 28-day breach count."""
    return np.nan_to_num(X[f"{target}__breach"].to_numpy()) + 1e-3 * X[f"{target}__cnt28"].to_numpy()


def history(X: pd.DataFrame, target: str) -> np.ndarray:
    """Recent breach frequency, weighting the last week most."""
    return (X[f"{target}__cnt7"] / 7 + X[f"{target}__cnt28"] / 28 + X[f"{target}__cnt90"] / 90).to_numpy()


def fit_logreg(X: pd.DataFrame, y: np.ndarray):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )
    return model.fit(X, y)


def fit_lgbm(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray,
    X_full: pd.DataFrame, y_full: np.ndarray, max_rounds: int = 2000,
) -> lgb.Booster:
    """Early-stop on an inner validation window, then refit on all training rows
    with the chosen number of rounds (so the model sees the most recent weeks)."""
    dtr = lgb.Dataset(X_tr, y_tr)
    dval = lgb.Dataset(X_val, y_val, reference=dtr)
    params = {**LGBM_PARAMS, "metric": "average_precision"}
    probe = lgb.train(params, dtr, max_rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(50, int(probe.best_iteration * 1.1))
    return lgb.train(LGBM_PARAMS, lgb.Dataset(X_full, y_full), rounds)


def inner_split(dates: pd.Series, train_end: pd.Timestamp, val_days: int, horizon: int):
    """Inner validation = last `val_days` of the training period, with the same label gap."""
    val_start = train_end - pd.Timedelta(days=val_days - 1)
    inner_train = dates <= val_start - pd.Timedelta(days=horizon + 1)
    inner_val = dates.between(val_start, train_end)
    return inner_train, inner_val


def ap(y, s) -> float:
    ok = ~np.isnan(y)
    return average_precision_score(y[ok], s[ok]) if 0 < np.nansum(y) < ok.sum() else np.nan
