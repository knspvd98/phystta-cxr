"""Check view-composition effects at the same fixed review workload."""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from nih_expert_reference import BUNDLED_SHA, annotations
from nih_paired import sha
from nih_pneumothorax_stack import (
    QUOTA,
    cached,
    design,
    labels,
    measure,
    score,
    weighted_rank,
)
from paired_metrics import freeze


def proportional_quota(weights, views):
    sizes = np.bincount(views, weights=weights).astype(int)
    exact = sizes * QUOTA / sizes.sum()
    target = exact.astype(int)
    extra = QUOTA - target.sum()
    remainder = np.argsort(-(exact - target), kind="stable")
    target[remainder[:extra]] += 1
    return target


def stratified_queue(order, views, group, copies):
    ranks = order.copy()
    weights = copies[group]
    quota = proportional_quota(weights, views)
    first = np.zeros(len(order), dtype=int)
    for view in range(len(quota)):
        pos = np.flatnonzero(views[order] == view)
        mult = weights[order[pos]]
        chosen = np.clip(quota[view] - np.r_[0, mult.cumsum()[:-1]], 0, mult)
        first[pos] = chosen
    return ranks, first


def distinct_counts(order, chosen, y, groups, n):
    distinct = np.zeros(n, dtype=int)
    positives = y[order]
    np.maximum.at(distinct, groups[order][positives], chosen[positives])
    return np.array([chosen[positives].sum(), distinct.sum()])


def run(args):
    cfg = json.loads((args.work / "nih-expert-expansion/protocol.json").read_text())
    names = [Path(p).with_suffix(".npz").name for p in sorted(cfg["scans"])]
    scores = [cached(args.work / "nih-direct-pneumothorax" / p) for p in names]
    pooled = [cached(args.evaluation / p) for p in names]
    ids = np.concatenate([x["ids"] for x in scores])
    sort_order = np.argsort(ids, kind="stable")
    direct = {k: np.concatenate([p[k] for p in scores])[sort_order] for k in scores[0]}
    pooled_ids = np.concatenate([p["ids"] for p in pooled])
    pooled_order = np.argsort(pooled_ids, kind="stable")
    np.testing.assert_array_equal(direct["ids"], pooled_ids[pooled_order])
    layers = np.concatenate([p["local"] for p in pooled])[pooled_order]
    model = json.loads(args.fit.read_text())
    local = score(model["models"]["local"], layers)
    reader = args.work / "reliability-v2/cxr/lock.json"
    if sha(reader) != cfg["model_lock"]:
        raise ValueError("Direct reader changed")
    x = design(direct, json.loads(reader.read_text())["head"])
    reference = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(reference) != BUNDLED_SHA:
        raise ValueError("Unexpected source of image views")
    expert, _ = annotations(reference, "four")
    truth = labels(direct, expert)
    if not np.isfinite(truth).all() or int(truth.sum()) != 43 or len(truth) != 609:
        raise ValueError("Changed evaluation panel")
    view = (
        pd.read_csv(reference, usecols=["Image Index", "View Position"])
        .drop_duplicates("Image Index")
        .set_index("Image Index")["View Position"]
    )
    v = view.reindex(np.char.add(direct["ids"].astype(str), ".png"))
    if not v.isin(["AP", "PA"]).all():
        raise ValueError("Projection view missing in archived cohort")
    names, views = np.unique(v.to_numpy(), return_inverse=True)
    y = truth.astype(bool)
    _, groups = np.unique(direct["patient"], return_inverse=True)
    n = groups.max() + 1
    order = np.argsort(-local, kind="stable")

    def means(copies):
        ranks = weighted_rank(x[:, 0], copies[groups]) + weighted_rank(
            x[:, 3], copies[groups]
        )
        fusion = np.argsort(-ranks, kind="stable")
        result = {}
        for key, ranking in (("local", order), ("equal_rank", fusion)):
            result[key] = measure(ranking, y, groups, copies)
            rank, chosen = stratified_queue(ranking, views, groups, copies)
            result[f"{key}_proportional"] = distinct_counts(rank, chosen, y, groups, n)
        return result

    ones = np.ones(n, dtype=int)
    result = means(ones)
    original = json.loads(args.original.read_text())
    for name in ("local", "equal_rank"):
        if result[name].tolist() != original["counts"][name]:
            raise ValueError("Original view-unrestricted queue mismatch")
    rng = np.random.default_rng(2026)
    differences = {key: [] for key in ("local", "equal_rank")}
    for _ in range(4000):
        values = means(np.bincount(rng.integers(n, size=n), minlength=n))
        for key in differences:
            differences[key].append(values[f"{key}_proportional"] - values[key])
    freeze(
        args.output,
        dict(
            images=len(y),
            patients=int(n),
            slots=QUOTA,
            views={
                name: dict(
                    images=int((views == k).sum()), positives=int(y[views == k].sum())
                )
                for k, name in enumerate(names)
            },
            capacities=dict(
                zip(names, proportional_quota(ones[groups], views).tolist())
            ),
            counts={name: value.tolist() for name, value in result.items()},
            differences={
                name: np.quantile(delta, [0.025 / 4, 1 - 0.025 / 4], axis=0).T.tolist()
                for name, delta in differences.items()
            },
            protocol=dict(
                code=sha(Path(__file__)),
                labels=sha(reference),
                fit=sha(args.fit),
                prior=sha(args.original),
                mode="Exploratory fixed total review with quotas proportional "
                "to observed view frequency. Proportions use images without labels.",
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("work", "evaluation", "fit", "original", "output"):
        parser.add_argument(field, type=Path)
    run(parser.parse_args())
