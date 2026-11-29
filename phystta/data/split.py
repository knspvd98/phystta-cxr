from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd


def patient_keys(values: pd.Series) -> pd.Series:
    keys = values.astype("string").str.strip()
    missing = keys.isna() | keys.str.casefold().isin({"", "nan", "none", "null", "<na>", "unknown", "n/a"})
    if missing.any():
        raise ValueError("Missing patient identifier in group column")
    return keys


def _multilabel_stratified_split(y: np.ndarray, train_count: int, seed: int):
    if y.shape[1] == 1:
        from sklearn.model_selection import StratifiedShuffleSplit

        splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_count, random_state=seed)
        try:
            return next(splitter.split(y, y[:, 0]))
        except ValueError:
            warnings.warn(
                "Binary patient stratification is infeasible at the requested cohort size; "
                "using a seeded random allocation for this partition.",
                RuntimeWarning,
                stacklevel=3,
            )
            order = np.random.default_rng(seed).permutation(len(y))
            return order[:train_count], order[train_count:]

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    except ImportError as exc:
        raise RuntimeError("Multilabel patient stratification requires the full dependency set.") from exc
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, train_size=train_count, test_size=len(y) - train_count, random_state=seed,
    )
    return next(splitter.split(y, y))


def patient_level_split(
    df: pd.DataFrame,
    label_cols: List[str],
    seed: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    stratify: bool = True,
    group_col: str = "patient_id",
) -> Dict[str, List[str]]:
    return patient_level_split_custom(
        df, label_cols, seed, {"train": train_frac, "val": val_frac, "test": test_frac},
        stratify=stratify, group_col=group_col,
    )


def patient_level_split_custom(
    df: pd.DataFrame,
    label_cols: List[str],
    seed: int,
    fractions: Dict[str, float],
    stratify: bool = False,
    group_col: str = "patient_id",
) -> Dict[str, List[str]]:
    if group_col not in df.columns:
        raise RuntimeError(f"Patient split missing group column '{group_col}'. Available: {sorted(df.columns)}")
    weights = np.asarray(list(fractions.values()), dtype=float)
    if (not len(weights) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1))
            or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-6)):
        raise ValueError("Patient split fractions must be finite, nonnegative and sum to one")

    keys = patient_keys(df[group_col])
    groups = np.sort(keys.unique().to_numpy(dtype=str))
    active = [name for name, value in fractions.items() if value > 0]
    if len(groups) < len(active):
        raise ValueError("Fewer patient groups than nonempty requested splits")

    labels = None
    if stratify and label_cols:
        # Patient-level positive presence drives allocation. Missing labels in the index are untouched.
        labels = df[label_cols].eq(1).groupby(keys).any().loc[groups].to_numpy(dtype=int)

    remaining = np.arange(len(groups))
    splits = {name: [] for name in fractions}
    rng = np.random.default_rng(seed)
    for i, name in enumerate(active[:-1]):
        share = fractions[name] / sum(fractions[other] for other in active[i:])
        count = max(1, min(round(len(remaining) * share), len(remaining) - (len(active) - i - 1)))
        if labels is None:
            order = rng.permutation(len(remaining))
            take, rest = order[:count], order[count:]
        else:
            take, rest = _multilabel_stratified_split(labels[remaining], count, seed + i)
        splits[name] = groups[remaining[take]].tolist()
        remaining = remaining[rest]
    splits[active[-1]] = groups[remaining].tolist()
    return splits
