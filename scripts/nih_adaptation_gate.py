"""Estimate whether marginal entropy adaptation helps individual NIH radiographs."""

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from detail_reliability import LABELS, heads_from_cache
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_local_queue import diverse
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, measure, score, weighted_rank
from nih_review_queue import REFERENCE
from paired_metrics import freeze
from phystta.cli.benchmark import memo_view_probabilities

COL = LABELS.index("Pneumothorax")
MEMO = "https://arxiv.org/abs/2110.09506"
REPEAT_DISCOUNT = 0.08
ARMS = ("direct", "adapt", "view_mean", "blend", "confidence", "learned")


def arm_inputs(data, head):
    project = heads_from_cache(head)
    return np.stack(
        [
            np.column_stack(
                [data[f"chex_{view}"][:, COL], project(data[f"resnet_{view}"])[:, COL]]
            )
            for view in ("H", "L", "S")
        ],
        axis=1,
    )


def base_model(x, y):
    scaler = StandardScaler().fit(x[:, 0])
    model = LogisticRegression(C=0.1, max_iter=1000).fit(scaler.transform(x[:, 0]), y)
    return dict(
        center=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        w=model.coef_[0].tolist(),
        bias=float(model.intercept_[0]),
    )


def candidates(x, model):
    views = np.clip((x - model["center"]) / model["scale"], -8, 8)
    weight = np.asarray(model["w"])
    p = expit(views @ weight + model["bias"])
    # All variants share these three cached encoder passes. Only the linear head changes.
    adapted = memo_view_probabilities(views, weight, model["bias"], lr=0.10)[:, 0]
    direct = p[:, 0]
    delta = adapted - direct
    features = np.column_stack(
        [
            logit(direct.clip(0.0001, 0.9999)),
            delta,
            p[:, 1] - direct,
            p[:, 2] - direct,
            np.std(p, axis=1),
            abs(views[:, 0, 0] - views[:, 0, 1]),
        ]
    )
    return features, dict(
        direct=direct,
        adapt=adapted,
        view_mean=p.mean(axis=1),
        blend=(direct + adapted) / 2,
        confidence=np.where(abs(direct - 0.5) <= 0.15, adapted, direct),
    )


def gain(y, scores):
    a, b = (scores[name].clip(1e-6, 1 - 1e-6) for name in ("direct", "adapt"))
    return np.where(y, np.log(b) - np.log(a), np.log1p(-b) - np.log1p(-a))


def fit_gate(inputs, target, disagreement):
    scaler = StandardScaler().fit(inputs)
    model = Ridge(alpha=24.0).fit(
        scaler.transform(inputs), target, sample_weight=np.where(disagreement, 0.6, 1.0)
    )
    return dict(
        center=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        w=model.coef_.tolist(),
        bias=float(model.intercept_),
    )


def gate_predict(model, x, arms):
    z = ((x - model["center"]) / model["scale"]) @ model["w"] + model["bias"]
    return np.where(z > 0.0, arms["adapt"], arms["direct"]), z > 0


def cv_fits(x, y, patient, split_vote, folds, seed):
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    variables, target = np.empty((len(x), 6)), np.empty(len(x))
    for train, val in cv.split(x, y, patient):
        if set(patient[train]) & set(patient[val]):
            raise ValueError("Gate base models share assessment patients")
        variables[val], scores = candidates(x[val], base_model(x[train], y[train]))
        target[val] = gain(y[val], scores)
    return fit_gate(variables, target, split_vote)


def nested(x, y, patient, split_vote):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=43)
    p = {name: np.empty(len(y)) for name in ARMS}
    adapt = np.empty(len(y), bool)
    for train, val in cv.split(x, y, patient):
        if set(patient[train]) & set(patient[val]):
            raise ValueError("Gate assessment patients overlap fitting")
        model = cv_fits(x[train], y[train], patient[train], split_vote[train], 4, 231)
        features, arms = candidates(x[val], base_model(x[train], y[train]))
        arms["learned"], adapt[val] = gate_predict(model, features, arms)
        for name, scores in arms.items():
            p[name][val] = scores
    return p, adapt


def reader_votes(path, dev, truth):
    raw = pd.read_csv(
        path, dtype=str, usecols=["Image ID", "Patient ID", "Reader ID", "Pneumothorax"]
    )
    raw["Image ID"] = raw["Image ID"].str.replace(r"(?i)\.png$", "", regex=True)
    raw["p"] = raw["Pneumothorax"].str.strip().str.upper().map({"YES": 1, "NO": 0})
    vote = raw.pivot(index="Image ID", columns="Reader ID", values="p").loc[
        dev["ids"], sorted(REFERENCE)
    ]
    if vote.isna().any().any() or not np.array_equal((vote.sum(axis=1) >= 2), truth):
        raise ValueError("Reader votes differ from the reference standard")
    return vote.nunique(axis=1).to_numpy() > 1


def at_budget(order, y, group, capacity):
    picked = order[:capacity]
    return dict(
        positive_images=int(y[picked].sum()),
        positive_patients=len(set(group[picked[y[picked]]])),
        missed_positive_images=int(y.sum() - y[picked].sum()),
        reviewed_patients=len(set(group[picked])),
    )


def development(prob, y, group, ids, decision):
    capacity = len(y) // 10
    results = {}
    for name, p in prob.items():
        order = np.lexsort((ids, -p))
        results[name] = dict(
            brier=float(np.mean((p - y) ** 2)),
            log_loss=float(log_loss(y, p)),
            **at_budget(order, y, group, capacity),
        )
    learned = results["learned"]
    controls = [results[k] for k in ("blend", "view_mean")]
    advance = all(
        learned["log_loss"] < k["log_loss"] - 0.002
        and learned["positive_images"] >= k["positive_images"] + 1
        and learned["positive_patients"] >= k["positive_patients"]
        for k in controls
    )
    return dict(
        n=len(y),
        patients=len(set(group)),
        positives=int(y.sum()),
        capacity=capacity,
        chosen_adapt=int(decision.sum()),
        outcomes=results,
        advance=advance,
    )


def repeat_rank(order, group):
    cumulative = np.zeros(group.max() + 1, int)
    repeats = np.empty(len(group), int)
    for row in order:
        repeats[row] = cumulative[group[row]]
        cumulative[group[row]] += 1
    return repeats


def panel_results(y, patient, scores, dense, res, views):
    _, group = np.unique(patient, return_inverse=True)
    n = group.max() + 1
    fixed = {name: np.argsort(-p, kind="stable") for name, p in scores.items()}
    comparisons = [
        ("learned", "view_mean"),
        ("learned", "blend"),
        ("learned", "direct"),
        ("graded_repeats", "equal_rank"),
        ("graded_repeats", "one_per_patient_first"),
        ("graded_repeats", "local"),
    ]

    def orders(counts):
        a = weighted_rank(dense, counts[group]) + weighted_rank(res, counts[group])
        base = np.argsort(-a, kind="stable")
        grade = a / (2 * counts[group].sum()) - REPEAT_DISCOUNT * repeat_rank(
            base, group
        )
        return dict(
            fixed,
            equal_rank=base,
            graded_repeats=np.argsort(-grade, kind="stable"),
            one_per_patient_first=diverse(base, group),
        )

    ones = np.ones(n, dtype=int)
    observed = {}
    for name, order in orders(ones).items():
        observed[name] = at_budget(order, y, group, 60)
        observed[name]["acquisition_views"] = {
            str(view): dict(
                reviews=int((views[order[:60]] == view).sum()),
                positives=int(((views[order[:60]] == view) & y[order[:60]]).sum()),
            )
            for view in np.unique(views)
        }
    rng = np.random.default_rng(53)
    paired = np.empty((4000, len(comparisons), 2), dtype=int)
    for row in paired:
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        metrics = {
            name: measure(ix, y, group, counts) for name, ix in orders(counts).items()
        }
        row[:] = [metrics[a] - metrics[b] for a, b in comparisons]
    tail = 0.025 / (len(comparisons) * 2)
    intervals = {
        f"{a}_minus_{b}": dict(
            zip(
                ("images", "patients"),
                np.quantile(paired[:, i], [tail, 1 - tail], axis=0).T.tolist(),
            )
        )
        for i, (a, b) in enumerate(comparisons)
    }
    return dict(
        review_slots=60,
        positive_images=int(y.sum()),
        positive_patients=len(set(group[y])),
        outcomes=observed,
        paired_adjusted95=intervals,
    )


def run(args):
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    work = args.work
    dev_path = work / "nih-expert-expansion/heldout.npz"
    reader = work / "reliability-v2/cxr/lock.json"
    config_path = dev_path.parent / "protocol.json"
    config = json.loads(config_path.read_text())
    if (sha(reader), sha(args.consensus), sha(args.votes)) != (
        config["model_lock"],
        config["consensus"],
        config["readers"],
    ):
        raise ValueError("Published training panel provenance changed")
    head = json.loads(reader.read_text())["head"]
    dev = cached(dev_path)
    expert, _ = annotations(args.consensus, "all")
    y = labels(dev, expert)
    if (len(y), y.sum(), len(set(dev["patient"]))) != (655, 122, 434):
        raise ValueError("Development cohort changed")
    y = y.astype(bool)
    split_vote = reader_votes(args.votes, dev, y)
    x = arm_inputs(dev, head)
    lock = args.cache / "protocol.json"
    freeze(
        lock,
        dict(
            code=sha(Path(__file__)),
            reference=MEMO,
            reader_sha256=sha(reader),
            train=sha(dev_path),
            votes_training_only=sha(args.votes),
            folds="Nested patient-grouped 5×4 CV, OOF base scores for loss reduction.",
            views="Native 224px, low-pass and detail enhancement from cached H/L/S. Same three cached passes for each policy.",
            method="One marginal entropy SGD step on the two-score logistic head, then a Ridge gate estimating expert log-loss reduction.",
            main="Expert positive images and unique patients at fixed 10% workload; log loss is the advance guard.",
            gate="Beat both blends by .002 log loss and at least one positive image without losing a positive patient in OOF assessment.",
            repeat="Independent queue hypothesis, one rank penalty .08 per earlier higher-scored exam for each patient, no chronology.",
            external_panel="609 previously exposed exams. Frozen exploratory evaluation only.",
        ),
    )
    fit_file = args.cache / "fit.json"
    if fit_file.exists():
        frozen = json.loads(fit_file.read_text())
        if frozen["protocol_sha256"] != sha(lock):
            raise ValueError("Gate fit protocol changed")
    else:
        p, decisions = nested(x, y, dev["patient"], split_vote)
        source = development(p, y, dev["patient"], dev["ids"], decisions)
        frozen = dict(
            protocol_sha256=sha(lock),
            development=source,
            split_reader_votes=int(split_vote.sum()),
            base=base_model(x, y),
            gate=cv_fits(x, y, dev["patient"], split_vote, 5, 42),
        )
        freeze(fit_file, frozen)
    print("nested source", frozen["development"]["outcomes"], flush=True)
    if time.time() >= args.deadline:
        raise TimeoutError(
            "Current usage window ended before source-only fit could be assessed"
        )
    ref = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(ref) != BUNDLED_SHA:
        raise ValueError("Changed second reader-panel reference")
    reference, _ = annotations(ref, "four")
    pieces = [
        cached(work / "nih-direct-pneumothorax" / Path(name).with_suffix(".npz").name)
        for name in sorted(config["scans"])
    ]
    ids = np.concatenate([piece["ids"] for piece in pieces])
    order = np.argsort(ids, kind="stable")
    panel = {
        key: np.concatenate([piece[key] for piece in pieces])[order]
        for key in pieces[0]
    }
    y2 = labels(panel, reference)
    if (
        not np.isfinite(y2).all()
        or set(dev["patient"]) & set(panel["patient"])
        or (
            len(y2),
            len(set(panel["patient"])),
            int(y2.sum()),
            len(set(panel["patient"][y2 == 1])),
        )
        != (609, 264, 43, 30)
    ):
        raise ValueError("Exploratory panel cohort changed")
    x2 = arm_inputs(panel, head)
    features, scores = candidates(x2, frozen["base"])
    scores["learned"], decision = gate_predict(frozen["gate"], features, scores)
    previous = json.loads(
        (work.parent / "outputs/bounded-campaign/cxr-lock.json").read_text()
    )
    scores.update(
        densenet=x2[:, 0, 0],
        resnet=x2[:, 0, 1],
        two_score=score(previous["two_score"], x2[:, 0]),
    )
    local_root = work / "sustained-campaign/cxr-evaluation"
    loc_fit = json.loads((work / "sustained-campaign/cxr/fit.json").read_text())[
        "models"
    ]["local"]
    blocks = [cached(path) for path in sorted(local_root.glob("test-*.npz"))]
    local_ids = np.concatenate([block["ids"] for block in blocks])
    local_order = np.argsort(local_ids, kind="stable")
    np.testing.assert_array_equal(local_ids[local_order], panel["ids"])
    scores["local"] = score(
        loc_fit, np.concatenate([block["local"] for block in blocks])[local_order]
    )
    view = pd.read_csv(ref, usecols=["Image Index", "View Position"]).drop_duplicates(
        "Image Index"
    )
    views = (
        view.set_index("Image Index")["View Position"]
        .reindex(np.char.add(panel["ids"], ".png"))
        .fillna("unknown")
    )
    panel_result = panel_results(
        y2.astype(bool),
        panel["patient"],
        scores,
        x2[:, 0, 0],
        x2[:, 0, 1],
        views.to_numpy(),
    )
    panel_result["chosen_adapt"] = int(decision.sum())
    print(
        "exploratory panel",
        {
            k: (v["positive_images"], v["positive_patients"])
            for k, v in panel_result["outcomes"].items()
        },
        flush=True,
    )
    freeze(
        args.output,
        dict(
            fit_sha256=sha(fit_file),
            development=frozen["development"],
            reader_vote_disagreement=frozen["split_reader_votes"],
            panel=panel_result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "consensus", "votes", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
