"""Prepare split-specific reference values for reuse during evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import FOLDS, KEYS, load_data
from .references import weekly_naive


@dataclass(frozen=True)
class PreparedFold:
    """Evaluation rows and statistics calculated once from one training split."""

    fold: str
    target: str
    rows: pd.DataFrame
    denominator: float
    thresholds: tuple


def prepare_fold(train, validation, fold, *, history=None):
    """Prepare actuals and weekly references for one selected target and split.

    ``history`` may contain earlier rows, including December 2022. Training
    pairs alone determine the MASE denominator and diagnostic thresholds.
    """
    if fold not in FOLDS:
        raise ValueError("fold must be one of '1' through '5' or 'test'")
    train = load_data(train)
    validation = load_data(validation)
    targets = pd.concat([train.target, validation.target]).unique()
    if len(targets) != 1 or validation.empty:
        raise ValueError("Provide nonempty validation rows for exactly one target")
    if validation.actual.isna().any():
        raise ValueError("Validation actuals must be present")

    # Use the selected rows as authoritative if history overlaps them.
    parts = [train, validation]
    if history is not None:
        parts.insert(0, load_data(history))
    reference = pd.concat(parts, ignore_index=True).drop_duplicates(KEYS, keep="last")
    rows = validation[KEYS + ["actual", "borough"]].reset_index(drop=True).copy()
    rows["weekly"] = weekly_naive(rows, reference)

    # Lag pairs for the denominator must both come from the training split.
    lag = weekly_naive(train, train)
    errors = np.abs(train.actual.to_numpy() - lag)
    errors = errors[np.isfinite(errors)]
    denominator = errors.mean() if len(errors) else np.nan
    if not np.isfinite(denominator) or denominator <= 0:
        denominator = np.nan
    values = train.actual.dropna()
    thresholds = tuple(values.quantile([1 / 3, 2 / 3, .95])) if len(values) else (np.nan,) * 3
    return PreparedFold(fold, targets[0], rows, denominator, thresholds)
