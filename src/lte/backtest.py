"""Rolling-origin backtest folds with a leakage gap.

A training row at day t carries a label built from days t+1 .. t+horizon. If those
days overlap the test window, the model has effectively seen test outcomes. So the
last training day is test_start - horizon - 1: every training label is fully
resolved before the first test day.

Test windows are consecutive and non-overlapping, ending at the last day whose
label is fully observable (last data day - horizon).
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    k: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def masks(self, dates: pd.Series) -> tuple[pd.Series, pd.Series]:
        train = dates <= self.train_end
        test = dates.between(self.test_start, self.test_end)
        return train, test


def make_folds(
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    *,
    n_folds: int = 6,
    test_days: int = 28,
    horizon: int = 7,
    min_train_days: int = 365,
) -> list[Fold]:
    first_date, last_date = pd.Timestamp(first_date), pd.Timestamp(last_date)
    last_labelled = last_date - pd.Timedelta(days=horizon)
    day = pd.Timedelta(days=1)
    folds = []
    for k in range(n_folds):
        test_end = last_labelled - (n_folds - 1 - k) * test_days * day
        test_start = test_end - (test_days - 1) * day
        train_end = test_start - (horizon + 1) * day
        train_days = (train_end - first_date).days + 1
        if train_days < min_train_days:
            raise ValueError(
                f"Fold {k} has only {train_days} training days (< {min_train_days}); "
                "use fewer folds or shorter test windows"
            )
        folds.append(Fold(k, train_end, test_start, test_end))
    return folds


def folds_table(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"fold": f.k, "train_end": f.train_end.date(), "test_start": f.test_start.date(),
          "test_end": f.test_end.date()} for f in folds]
    )
