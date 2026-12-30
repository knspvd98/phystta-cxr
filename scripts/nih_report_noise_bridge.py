"""Test expert-trained correction of report labels on patient-disjoint CXR examples."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from detail_reliability import LABELS
from nih_expert_reference import annotations
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, score
from nih_reader_soft_targets import feature_file
from nih_spatial_alignment import performance
from paired_metrics import freeze

REFERENCE = "https://arxiv.org/abs/1609.03683"
ARMS = ("expert_only", "raw_reports", "constant_confusion", "aligned")


def weak_design(y, z):
    return np.column_stack([y, z, y * z])


def head(x, y, source_x=None, target=None):
    if source_x is None:
        combined = x
        targets = y
        weights = np.ones(len(x))
    else:
        combined = np.concatenate([x, source_x])
        targets = np.r_[y, target]
        weights = np.r_[
            np.ones(len(x)), np.full(len(source_x), 0.25 * len(x) / len(source_x))
        ]
    scaler = StandardScaler().fit(x)
    design = scaler.transform(combined)
    observations = np.concatenate([design, design])
    model = LogisticRegression(C=0.1, max_iter=1000).fit(
        observations,
        np.repeat([0, 1], len(combined)),
        sample_weight=np.r_[weights * (1 - targets), weights * targets],
    )
    return dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
    )


def models(train_x, truth, weak_expert, risk_expert, extra, report_risk):
    ext_y = extra["y"].astype(int)
    groups = np.bincount(weak_expert, minlength=2)
    positive = np.bincount(weak_expert, weights=truth, minlength=2)
    constant = (positive + 2) / (groups + 4)
    x = weak_design(weak_expert, risk_expert)
    correct = LogisticRegression(C=0.2, max_iter=1000).fit(x, truth)
    converted = correct.predict_proba(weak_design(ext_y, report_risk))[:, 1]
    return dict(
        expert_only=head(train_x, truth),
        raw_reports=head(train_x, truth, extra["x"], ext_y),
        constant_confusion=head(train_x, truth, extra["x"], constant[ext_y]),
        aligned=head(train_x, truth, extra["x"], converted),
    )


def run(args):
    prior = args.work / "nih-expert-expansion"
    source = prior / "heldout.npz"
    old = args.work.parent / "outputs/sustained-campaign/cxr-report.json"
    augment = args.work / "sustained-campaign/cxr-report/report-pooling.npz"
    ref = json.loads((prior / "protocol.json").read_text())
    if sha(args.expert) != ref["consensus"]:
        raise ValueError("Expert NIH reference changed")
    dev = cached(source)
    extra = cached(augment)
    exp = annotations(args.expert, "all")[0]
    y = labels(dev, exp).astype(bool)
    patient = dev["patient"]
    if set(extra["patient"]) & set(patient) or (
        len(y),
        int(y.sum()),
        len(extra["y"]),
        int(extra["y"].sum()),
    ) != (655, 122, 2704, 68):
        raise ValueError("Weak and expert reference cohorts changed or overlap")
    old_report = json.loads(old.read_text())["report_model"]
    x = feature_file(dev, args.work / "sustained-campaign/cxr")
    weak = dev["y"][:, LABELS.index("Pneumothorax")].astype(int)
    if not np.isin(weak, [0, 1]).all():
        raise ValueError("Unexpected report labels")
    z = score(old_report, x)
    report_risk = score(old_report, extra["x"])
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            literature=REFERENCE,
            expert_sha256=sha(args.expert),
            cached_sources=[sha(source), sha(augment), sha(old)],
            method="On expert training patients, estimate expert class probability conditional on report label and fixed report score. Relabel disjoint weak examples with this probability at 25% total expert weight.",
            controls="Expert-only, unchanged report labels, and label-only confusion correction. Identical spatial feature input and regularization.",
            primary="At 65 image reviews, gain at least one expert-positive image without losing a positive patient and improve log loss over all controls.",
            scope="Nested patient grouping for expert labels. Source-only, no new test cohort revealed.",
        ),
    )
    fit_file = args.cache / "fit.json"
    if fit_file.exists():
        fit = json.loads(fit_file.read_text())
    else:
        outputs = {k: np.empty(len(y)) for k in ARMS}
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=105)
        for tr, va in cv.split(x, y, patient):
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            if set(patient[tr]) & set(patient[va]):
                raise ValueError("Patient overlap in report noise bridge")
            m = models(x[tr], y[tr], weak[tr], z[tr], extra, report_risk)
            for k, mx in m.items():
                outputs[k][va] = expit(score(mx, x[va]))
        result = performance(outputs, y, patient, 65)
        c = result["observed"]["aligned"]
        advance = all(
            c["positive_images"] > q["positive_images"]
            and c["positive_patients"] >= q["positive_patients"]
            and c["log_loss"] < q["log_loss"]
            for k, q in result["observed"].items()
            if k != "aligned"
        )
        fit = dict(
            protocol_sha256=sha(protocol),
            assessment=result,
            advance=advance,
            fitted=models(x, y, weak, z, extra, report_risk),
        )
        freeze(fit_file, fit)
    freeze(
        args.output,
        dict(
            fit_sha256=sha(fit_file),
            development=fit["assessment"],
            advance=fit["advance"],
        ),
    )
    print(
        {
            k: (v["positive_images"], v["positive_patients"], v["log_loss"])
            for k, v in fit["assessment"]["observed"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "expert", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    with threadpool_limits(limits=1):
        run(p.parse_args())
