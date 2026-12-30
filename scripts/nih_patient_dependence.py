"""Allocate fixed-budget CXR reviews using estimated within-patient dependence."""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from nih_adaptation_gate import arm_inputs, at_budget, base_model, repeat_rank
from nih_expert_reference import annotations
from nih_local_queue import diverse
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, weighted_rank
from paired_metrics import freeze

METHODS = (
    "equal_rank",
    "graded_repeats",
    "patient_first",
    "calibrated_image",
    "independent_gain",
    "dependent_gain",
)


def probability(model, x):
    return expit(
        ((x[:, 0] - model["center"]) / model["scale"]) @ model["w"] + model["bias"]
    )


def probabilities_oof(x, y, group, seed):
    p = np.empty(len(y))
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
    for train, val in cv.split(x, y, group):
        if set(group[train]) & set(group[val]):
            raise ValueError("Source probability fit intersects validation patients")
        p[val] = probability(base_model(x[train], y[train]), x[val])
    return p


def patient_pairs(p, y, group):
    indep, shared, observed, weight = [], [], [], []
    for patient in np.unique(group):
        ix = np.flatnonzero(group == patient)
        pairs = np.asarray(list(combinations(ix, 2)), dtype=int)
        if len(pairs):
            a, b = pairs.T
            indep.extend(p[a] * p[b])
            shared.extend(np.minimum(p[a], p[b]))
            observed.extend(y[a] & y[b])
            weight.extend([1.0 / len(pairs)] * len(pairs))
    return map(np.asarray, (indep, shared, observed, weight))


def correlation(p, y, group):
    # Convex mixture between independent positives and a shared patient-level latent risk.
    indep, shared, observed, wt = patient_pairs(p, y, group)
    gap = shared - indep
    ratio = np.dot(wt, (observed - indep) * gap) / (np.dot(wt, gap**2) + 0.25)
    return float(np.clip(ratio, 0.0, 1.0)), dict(
        pairs=len(observed),
        repeated_patients=int(round(wt.sum())),
        both_positive=int(observed.sum()),
    )


def marginal_scores(p, order, group, dependence, image_weight=0.5):
    risk_remaining = np.ones(group.max() + 1)
    seen = np.zeros(group.max() + 1, bool)
    result = np.empty(len(p))
    for ix in order:
        k = group[ix]
        share = dependence[ix]
        marginal = (1 - share) * risk_remaining[k] * p[ix] + share * p[ix] * (
            not seen[k]
        )
        result[ix] = image_weight * p[ix] + (1 - image_weight) * marginal
        risk_remaining[k] *= 1 - p[ix]
        seen[k] = True
    return result


def outcomes(y, group, orders, quota, copies):
    n = group.max() + 1
    metrics = {}
    for name, rank in orders.items():
        mult = copies[group[rank]]
        reviewed = np.clip(quota - (mult.cumsum() - mult), 0, mult)
        hit = y[rank]
        different = np.zeros(n, int)
        np.maximum.at(different, group[rank][hit], reviewed[hit])
        metrics[name] = (reviewed[hit].sum(), different.sum())
    return metrics


def policies(x, p, coefficient, group):
    by_prob = np.lexsort((np.arange(len(p)), -p))
    fixed = dict(
        calibrated_image=by_prob,
        dependent_gain=np.argsort(
            -marginal_scores(p, by_prob, group, coefficient), kind="stable"
        ),
        independent_gain=np.argsort(
            -marginal_scores(p, by_prob, group, np.zeros(len(p))), kind="stable"
        ),
    )
    dense, res = x[:, 0, 0], x[:, 0, 1]

    def orders(copies):
        mult = copies[group]
        rank = weighted_rank(dense, mult) + weighted_rank(res, mult)
        eq = np.argsort(-rank, kind="stable")
        adjustment = rank / (2 * mult.sum()) - 0.08 * repeat_rank(eq, group)
        return dict(
            fixed,
            equal_rank=eq,
            graded_repeats=np.argsort(-adjustment, kind="stable"),
            patient_first=diverse(eq, group),
        )

    return orders


def assess(x, y, patient, p, coefficient):
    _, group = np.unique(patient, return_inverse=True)
    n = int(group.max()) + 1
    copies = np.ones(n, int)
    policy = policies(x, p, coefficient, group)
    budget = len(y) // 10
    initial = {
        name: at_budget(order, y, group, budget)
        for name, order in policy(copies).items()
    }
    rng = np.random.default_rng(55)
    controls = METHODS[:-1]
    # Rank policies are recomputed on every paired patient resample.
    stats = np.empty((4000, len(controls), 2), int)
    for row in stats:
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        result = outcomes(y, group, policy(count), count[group].sum() // 10, count)
        row[:] = [np.subtract(result["dependent_gain"], result[k]) for k in controls]
    tail = 0.025 / (2 * len(controls))
    interval = dict(
        zip(
            controls,
            np.quantile(stats, [tail, 1 - tail], axis=0).transpose(1, 2, 0).tolist(),
        )
    )
    return dict(
        images=len(y),
        patients=n,
        budget=budget,
        results=initial,
        adjusted95=interval,
        interval_order=("positive images", "positive patients"),
    )


def run(args):
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    work = args.work
    dev_file = work / "nih-expert-expansion/heldout.npz"
    path = work / "reliability-v2/cxr/lock.json"
    config = json.loads((dev_file.parent / "protocol.json").read_text())
    if (sha(path), sha(args.consensus)) != (config["model_lock"], config["consensus"]):
        raise ValueError("Development cohort provenance changed")
    head = json.loads(path.read_text())["head"]
    data = cached(dev_file)
    expert, _ = annotations(args.consensus, "all")
    y = labels(data, expert)
    patient = data["patient"]
    if (len(y), y.sum(), len(set(patient))) != (655, 122, 434):
        raise ValueError("Development cohort changed")
    y = y.astype(bool)
    x = arm_inputs(data, head)
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            source=sha(dev_file),
            consensus=sha(args.consensus),
            background="https://www.ihe.net/uploadedFiles/Documents/Radiology/IHE_RAD_Suppl_POWR_Rev1-1_TI_2023-08-22.pdf",
            mechanism="Mix independent exam positives with comonotonic events from a shared latent patient. Fit mixing with patient-balanced OOF pairs.",
            policy="Greedy expected yield with equal weights for positive images and newly detected positive patients.",
            outcome="Distinct expert-positive patients and positive images at a fixed 10% image budget.",
            gate="At least two extra patients with at most one fewer image against both equal rank and calibrated image; must beat independent gain on patients.",
            tolerance="Patient bootstrap fixes fitted scores and recomputes rankings. Image times unavailable, so this is retrospective batch selection.",
        ),
    )
    fit = args.cache / "fit.json"
    if fit.exists():
        lock = json.loads(fit.read_text())
        if lock["protocol_sha256"] != sha(protocol):
            raise ValueError("Changed conditional rank fit")
    else:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=48)
        p, fold_coefficient = np.empty(len(y)), np.empty(len(y))
        info = []
        for a, b in cv.split(x, y, patient):
            if set(patient[a]) & set(patient[b]):
                raise ValueError("Nested patient leakage")
            oof = probabilities_oof(x[a], y[a], patient[a], 41)
            r, audit = correlation(oof, y[a], patient[a])
            p[b], fold_coefficient[b] = probability(base_model(x[a], y[a]), x[b]), r
            info.append(dict(coefficient=r, **audit))
        primary = assess(x, y, patient, p, fold_coefficient)
        candidate = primary["results"]["dependent_gain"]
        controls = primary["results"]

        def gains(name, add, loss):
            old = controls[name]
            return (
                candidate["positive_patients"] >= old["positive_patients"] + add
                and candidate["positive_images"] >= old["positive_images"] - loss
            )

        advance = (
            gains("calibrated_image", 2, 1)
            and gains("equal_rank", 2, 1)
            and gains("independent_gain", 1, 1)
        )
        r, audit = correlation(probabilities_oof(x, y, patient, 61), y, patient)
        lock = dict(
            protocol_sha256=sha(protocol),
            folds=info,
            assessment=primary,
            advance=advance,
            base=base_model(x, y),
            global_coefficient=r,
            source_pairs=audit,
        )
        freeze(fit, lock)
    if not lock["advance"]:
        freeze(
            args.output,
            dict(
                **lock,
                panel_status="Source gate failed. Previously exposed panel skipped.",
            ),
        )
        print("source", lock["assessment"]["results"], flush=True)
        return
    from importlib.util import find_spec
    from nih_expert_reference import BUNDLED_SHA

    ref = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(ref) != BUNDLED_SHA:
        raise ValueError("Comparison panel label source differs")
    four, _ = annotations(ref, "four")
    parts = [
        cached(work / "nih-direct-pneumothorax" / Path(name).with_suffix(".npz").name)
        for name in sorted(config["scans"])
    ]
    joined = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    order = np.argsort(joined["ids"], kind="stable")
    data2 = {k: v[order] for k, v in joined.items()}
    y2 = labels(data2, four)
    if set(patient) & set(data2["patient"]) or (len(y2), y2.sum()) != (609, 43):
        raise ValueError("Previously exposed panel provenance changed")
    x2 = arm_inputs(data2, head)
    p2 = probability(lock["base"], x2)
    evidence = assess(
        x2,
        y2.astype(bool),
        data2["patient"],
        p2,
        np.full(len(y2), lock["global_coefficient"]),
    )
    freeze(
        args.output,
        dict(**lock, panel=evidence, panel_status="Frozen exploratory evaluation."),
    )
    print("source", lock["assessment"]["results"], flush=True)
    print("panel", evidence["results"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "consensus", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
