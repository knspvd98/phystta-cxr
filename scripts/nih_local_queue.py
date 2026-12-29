"""Replay fixed spatial and patient-aware review policies on the previously exposed NIH panel."""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nih_expert_reference import BUNDLED_SHA, annotations
from nih_local_pneumothorax import extract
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


def diverse(order, group):
    _, first = np.unique(group[order], return_index=True)
    leader = np.zeros(len(order), dtype=bool)
    leader[first] = True
    return np.r_[order[leader], order[~leader]]


def queue_report(y, patient, arms, dense, res):
    _, group = np.unique(patient, return_inverse=True)
    n = len(set(group))
    fixed = {name: np.argsort(-values, kind="stable") for name, values in arms.items()}
    contrasts = [
        ("local", name)
        for name in ("global", "densenet", "resnet", "two_score", "equal_rank")
    ]
    contrasts.append(("patient_first", "equal_rank"))

    def outcomes(multiplicity):
        fused = weighted_rank(dense, multiplicity[group]) + weighted_rank(
            res, multiplicity[group]
        )
        order = np.argsort(-fused, kind="stable")
        orders = dict(fixed, equal_rank=order, patient_first=diverse(order, group))
        return {
            name: measure(value, y, group, multiplicity)
            for name, value in orders.items()
        }

    observed = outcomes(np.ones(n, dtype=int))
    rng = np.random.default_rng(42)
    draws = {pair: [] for pair in contrasts}
    for _ in range(4000):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        values = outcomes(counts)
        for a, b in contrasts:
            draws[a, b].append(values[a] - values[b])
    tail = 0.025 / (len(contrasts) * 2)
    paired = {
        f"{a}_vs_{b}": dict(
            delta=(observed[a] - observed[b]).tolist(),
            adjusted95=np.quantile(x, [tail, 1 - tail], axis=0).T.tolist(),
        )
        for (a, b), x in draws.items()
    }
    return {name: value.tolist() for name, value in observed.items()}, paired


def run(args):
    root = args.work
    devroot = root / "nih-expert-expansion"
    config_path = devroot / "protocol.json"
    config = json.loads(config_path.read_text())
    check = json.loads((args.development / "protocol.json").read_text())
    fit_path = args.development / "fit.json"
    model = json.loads(fit_path.read_text())
    if not model["advance"] or sha(config_path) != check["config"]:
        raise ValueError("Unmet development gate or frozen config mismatch")
    previous = json.loads(args.previous_lock.read_text())
    prior_result = json.loads(args.previous_result.read_text())
    reader_path = root / "reliability-v2/cxr/lock.json"
    annotation = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(annotation) != BUNDLED_SHA or sha(reader_path) != check["reader"]:
        raise ValueError("Adjudicated label source or reader differs")
    dev = cached(devroot / "heldout.npz")
    pieces = [
        cached(root / "nih-direct-pneumothorax" / Path(name).with_suffix(".npz").name)
        for name in sorted(config["scans"])
    ]
    ids = np.concatenate([p["ids"] for p in pieces])
    order = np.argsort(ids, kind="stable")
    data = {key: np.concatenate([p[key] for p in pieces])[order] for key in pieces[0]}
    reference, _ = annotations(annotation, "four")
    truth = labels(data, reference)
    if (
        not np.isfinite(truth).all()
        or set(dev["patient"]) & set(data["patient"])
        or (
            len(truth),
            len(set(data["patient"])),
            int(truth.sum()),
            len(set(data["patient"][truth == 1])),
        )
        != (609, 264, 43, 30)
    ):
        raise ValueError("Previously audited NIH population differs")
    args.cache.mkdir(parents=True, exist_ok=True)
    freeze(
        args.cache / "protocol.json",
        dict(
            development=sha(fit_path),
            panel=sha(annotation),
            config=sha(config_path),
            prior=sha(args.previous_result),
            previous_lock=sha(args.previous_lock),
            code=sha(Path(__file__)),
            slots=QUOTA,
            endpoint="Positive images and unique patients at fixed capacity",
            review="One highest-ranked exam per patient in first pass, then return to remaining exams.",
            population="Previously evaluated panel, exploratory reuse. No further fitting.",
        ),
    )
    pooled = extract(root, config, data, args.cache, args.deadline)
    x = design(data, json.loads(reader_path.read_text())["head"])
    dense, res = x[:, 0], x[:, 3]
    arms = {
        name: score(model["models"][name], pooled[name])
        for name in ("global", "local", "edge_inclusive")
    }
    arms.update(
        densenet=dense, resnet=res, two_score=score(previous["two_score"], x[:, [0, 3]])
    )
    observed, paired = queue_report(
        truth.astype(bool), data["patient"], arms, dense, res
    )
    for name in ("densenet", "resnet", "two_score", "equal_rank"):
        entry = prior_result["contrasts"][name]
        if [entry["positive_images"], entry["positive_patients"]] != observed[name]:
            raise ValueError("Published fixed-capacity controls did not replay")
    view = pd.read_csv(
        annotation, usecols=["Image Index", "View Position"]
    ).drop_duplicates("Image Index")
    view = view.set_index("Image Index")["View Position"].reindex(
        np.char.add(data["ids"].astype(str), ".png")
    )
    eval_view = {}
    for name, arm in arms.items():
        queue = np.argsort(-arm, kind="stable")[:QUOTA]
        eval_view[name] = {
            str(v): dict(
                reviewed=int((view.iloc[queue] == v).sum()),
                positives=int(
                    (
                        (view.iloc[queue] == v).to_numpy() & truth[queue].astype(bool)
                    ).sum()
                ),
            )
            for v in view.dropna().unique()
        }
    freeze(
        args.output,
        dict(
            quota=QUOTA,
            images=609,
            patients=264,
            positive_images=43,
            positive_patients=30,
            counts=observed,
            comparisons=paired,
            acquisition_views=eval_view,
            endpoint_order=["positive images", "positive patients"],
            status="exploratory panel reuse",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "work",
        "development",
        "previous_lock",
        "previous_result",
        "cache",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787405)
    torch.set_num_threads(1)
    run(parser.parse_args())
