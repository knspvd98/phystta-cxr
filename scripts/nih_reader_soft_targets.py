"""Test whether expert vote uncertainty improves a fixed-capacity pneumothorax queue."""

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nih_adaptation_gate import at_budget
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_paired import sha
from nih_patient_dependence import outcomes
from nih_pneumothorax_stack import cached, labels, score
from nih_review_queue import REFERENCE
from paired_metrics import freeze

MODES = ("majority", "weighted_majority", "mean_vote", "latent_vote")
PAPER = "https://ideas.repec.org/a/bla/jorssc/v28y1979i1p20-28.html"


def votes_from_csv(path, data, truth):
    raw = pd.read_csv(
        path, dtype=str, usecols=["Image ID", "Patient ID", "Reader ID", "Pneumothorax"]
    )
    raw["Image ID"] = raw["Image ID"].str.replace(r"(?i)\.png$", "", regex=True)
    raw["vote"] = raw["Pneumothorax"].str.strip().str.upper().map({"YES": 1, "NO": 0})
    matrix = raw.pivot(index="Image ID", columns="Reader ID", values="vote").loc[
        data["ids"]
    ]
    majority_panel = matrix[sorted(REFERENCE)].sum(axis=1) >= 2
    if (
        matrix.shape[1] != 5
        or matrix.isna().any().any()
        or not np.array_equal(majority_panel, truth)
    ):
        raise ValueError("Reader labels do not agree with the frozen reference")
    return matrix.to_numpy(dtype=float)


def latent(vote):
    # Beta-smoothed Dawid-Skene with the positive orientation initialized by the vote.
    p = (vote.sum(axis=1) + 0.25) / (vote.shape[1] + 0.5)
    for _ in range(60):
        sensitivity = (p @ vote + 1.0) / (p.sum() + 2.0)
        false_positive = ((1.0 - p) @ vote + 1.0) / ((1.0 - p).sum() + 2.0)
        prevalence = (p.sum() + 1) / (len(p) + 2)
        margin = (
            logit(prevalence)
            + vote @ np.log(sensitivity / false_positive)
            + (1 - vote) @ np.log((1 - sensitivity) / (1 - false_positive))
        )
        updated = expit(margin)
        if np.abs(updated - p).max() < 1e-7:
            break
        p = updated
    return p


def fits(x, y, votes):
    scale = StandardScaler().fit(x)
    x = scale.transform(x)
    ambiguous = (votes.sum(1) > 0) & (votes.sum(1) < votes.shape[1])
    train_modes = {
        "majority": (y, np.ones(len(y))),
        "weighted_majority": (y, np.where(ambiguous, 0.6, 1.0)),
        "mean_vote": (votes.mean(1), np.ones(len(y))),
        "latent_vote": (latent(votes), np.ones(len(y))),
    }
    a = np.concatenate([x, x])
    b = np.repeat([0, 1], len(y))
    result = {}
    for name, (target, mass) in train_modes.items():
        w = np.r_[mass * (1 - target), mass * target]
        w *= len(y) / w.sum()
        m = LogisticRegression(C=0.1, max_iter=1000).fit(a, b, sample_weight=w)
        result[name] = dict(
            mean=scale.mean_.tolist(),
            scale=scale.scale_.tolist(),
            coef=m.coef_[0].tolist(),
            intercept=float(m.intercept_[0]),
        )
    return result


def feature_file(data, folder):
    runs = [cached(p) for p in sorted(folder.glob("test-*.npz"))]
    ids = np.concatenate([r["ids"] for r in runs])
    pos = {key: i for i, key in enumerate(ids)}
    if set(pos) != set(data["ids"]) or len(ids) != len(pos):
        raise ValueError("Spatial cache does not match the reader cohort")
    ix = [pos[x] for x in data["ids"]]
    return np.concatenate([r["local"] for r in runs])[ix]


def report(p, y, patient, budget):
    _, group = np.unique(patient, return_inverse=True)
    n = int(group.max()) + 1
    order = {k: np.argsort(-v, kind="stable") for k, v in p.items()}
    summaries = {
        k: dict(**at_budget(v, y, group, budget), log_loss=float(log_loss(y, p[k])))
        for k, v in order.items()
    }
    contrasts = ("majority", "weighted_majority", "mean_vote")
    rng = np.random.default_rng(825)
    samples = np.empty((4000, len(contrasts), 2), int)
    for row in samples:
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        hits = outcomes(y, group, order, budget, counts)
        row[:] = [np.subtract(hits["latent_vote"], hits[k]) for k in contrasts]
    alpha = 0.025 / (2 * len(contrasts))
    return dict(
        n=len(y),
        patients=n,
        positives=int(y.sum()),
        slots=budget,
        results=summaries,
        latent_minus_controls=dict(
            zip(
                contrasts,
                np.quantile(samples, [alpha, 1 - alpha], axis=0)
                .transpose(1, 2, 0)
                .tolist(),
            )
        ),
        interval_order=("images", "patients"),
    )


def run(args):
    work = args.work
    root = work / "nih-expert-expansion"
    config = json.loads((root / "protocol.json").read_text())
    if (sha(args.consensus), sha(args.votes)) != (
        config["consensus"],
        config["readers"],
    ):
        raise ValueError("Reader source files differ from prior release")
    dev = cached(root / "heldout.npz")
    reference, _ = annotations(args.consensus, "all")
    raw_truth = labels(dev, reference)
    if (len(raw_truth), raw_truth.sum(), len(set(dev["patient"]))) != (655, 122, 434):
        raise ValueError("Development cohort differs")
    y = raw_truth.astype(bool)
    all_votes = votes_from_csv(args.votes, dev, y)
    spatial = work / "sustained-campaign/cxr"
    x = feature_file(dev, spatial)
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            cohort=sha(root / "heldout.npz"),
            spatial=sha(spatial / "fit.json"),
            source=PAPER,
            labels=sha(args.consensus),
            reader_data=sha(args.votes),
            approach="Train the same regularized spatial classifier with each annotation rule. Five radiologist votes available at training only.",
            test="Patient-disjoint fivefold predictions with separate latent vote fit in every training fold.",
            primary="Majority-confirmed positive images and unique patients at equal workload. Retain one extra image and no patient loss vs hard majority and mean vote, plus smaller log loss.",
            caution="Observer agreement is not anatomical verification and the latent model assumes conditionally independent readers. Only known previously exposed panels.",
        ),
    )
    fit_path = args.cache / "fit.json"
    if not fit_path.exists():
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=26)
        group = dev["patient"]
        oof = {m: np.empty(len(y)) for m in MODES}
        for a, b in cv.split(x, y, group):
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            if set(group[a]) & set(group[b]):
                raise ValueError("Expert-vote folds share patients")
            weights = fits(x[a], y[a], all_votes[a])
            for k, m in weights.items():
                oof[k][b] = expit(score(m, x[b]))
        dev_report = report(oof, y, group, 65)
        metrics = dev_report["results"]
        latent_row = metrics["latent_vote"]
        good = all(
            latent_row["positive_images"] > metrics[k]["positive_images"]
            and latent_row["positive_patients"] >= metrics[k]["positive_patients"]
            and latent_row["log_loss"] < metrics[k]["log_loss"]
            for k in MODES[:-1]
        )
        fit = dict(
            protocol_sha256=sha(protocol),
            dev=dev_report,
            weights=fits(x, y, all_votes),
            advances=good,
        )
        freeze(fit_path, fit)
    else:
        fit = json.loads(fit_path.read_text())
        if fit["protocol_sha256"] != sha(protocol):
            raise ValueError("Fit provenance changed")
    panel = None
    if fit["advances"]:
        path = (
            Path(find_spec("torchxrayvision").origin).parent
            / "data/google2019_nih-chest-xray-labels.csv.gz"
        )
        if sha(path) != BUNDLED_SHA:
            raise ValueError("External reader reference differs")
        anno, _ = annotations(path, "four")
        parts = [
            cached(work / "nih-direct-pneumothorax" / Path(k).with_suffix(".npz").name)
            for k in sorted(config["scans"])
        ]
        second = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        order = np.argsort(second["ids"], kind="stable")
        second = {k: v[order] for k, v in second.items()}
        truth = labels(second, anno)
        if (len(truth), truth.sum()) != (609, 43) or set(second["patient"]) & set(
            dev["patient"]
        ):
            raise ValueError("Cohort differs from expected comparison panel")
        features = feature_file(second, work / "sustained-campaign/cxr-evaluation")
        p = {k: expit(score(model, features)) for k, model in fit["weights"].items()}
        panel = report(p, truth.astype(bool), second["patient"], 60)
    freeze(
        args.output,
        dict(
            fit_sha256=sha(fit_path),
            development=fit["dev"],
            advances=fit["advances"],
            exploratory_panel=panel,
        ),
    )
    print(fit["dev"]["results"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "consensus", "votes", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
