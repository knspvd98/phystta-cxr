"""Test co-finding-dependent weighting of frozen pneumothorax readers."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from nih_expert_reference import annotations
from nih_paired import sha
from nih_pneumothorax_stack import cached, design, labels, score
from nih_spatial_alignment import performance, train
from paired_metrics import freeze

REFERENCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10546359/"
TASKS = ("Effusion", "Atelectasis")


def design_context(raw, risk):
    main = raw[:, [0, 3]]
    disagree = np.clip(raw[:, 0] - raw[:, 3], -12, 12)
    additive = np.column_stack([main, risk])
    return dict(
        two_readers=main,
        additive=additive,
        raw_six=raw,
        aligned=np.column_stack([additive, (risk - 0.5) * disagree[:, None]]),
    )


def covariate_folds(raw, target, patient, seed):
    output = np.empty(target.shape)
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
    strat = (target.sum(1) > 0).astype(int)
    for tr, va in cv.split(raw, strat, patient):
        if set(patient[tr]) & set(patient[va]):
            raise ValueError("Co-finding training overlaps its prediction set")
        for k in range(len(TASKS)):
            x = raw[:, [k + 1, k + 4]]
            output[va, k] = expit(score(train(x[tr], target[tr, k]), x[va]))
    models = [train(raw[:, [k + 1, k + 4]], target[:, k]) for k in range(len(TASKS))]
    return output, models


def risk_prediction(raw, pack):
    return np.column_stack(
        [expit(score(model, raw[:, [j + 1, j + 4]])) for j, model in enumerate(pack)]
    )


def run(args):
    root = args.work / "nih-expert-expansion"
    data = cached(root / "heldout.npz")
    contract = json.loads((root / "protocol.json").read_text())
    reader = args.work / "reliability-v2/cxr/lock.json"
    if (sha(reader), sha(args.expert)) != (
        contract["model_lock"],
        contract["consensus"],
    ):
        raise ValueError("Frozen encoder or expert labels changed")
    annotation = annotations(args.expert, "all")[0]
    truth = labels(data, annotation)
    patient = data["patient"]
    concomitant = annotation.reindex(data["ids"])[list(TASKS)].to_numpy()
    if (len(truth), truth.sum(), len(set(patient))) != (655, 122, 434) or not np.isin(
        concomitant, [0, 1]
    ).all():
        raise ValueError("Missing expert co-finding labels or cohort mismatch")
    truth = truth.astype(bool)
    x = design(data, json.loads(reader.read_text())["head"])
    lock = args.cache / "protocol.json"
    freeze(
        lock,
        dict(
            code=sha(Path(__file__)),
            citation=REFERENCE,
            expert_sha256=sha(args.expert),
            source_sha256=sha(root / "heldout.npz"),
            base_sha256=sha(reader),
            mechanism="Fit detector disagreement interactions with expert-supervised estimates of concurrent effusion and atelectasis.",
            control="Two frozen readers, all six raw logits, and a condition-aware additive model with no interactions.",
            primary="65 image reviews with equal features. Improve image and patient yield and log loss against additive and two-reader controls.",
            scope="Nested patient-level OOF predictions. Real co-finding labels available in training only. NIH exploratory development.",
        ),
    )
    fit_path = args.cache / "fit.json"
    if fit_path.exists():
        pack = json.loads(fit_path.read_text())
    else:
        good = {}
        cv = list(
            StratifiedGroupKFold(5, shuffle=True, random_state=741).split(
                x, truth, patient
            )
        )
        for tr, va in [*cv, (np.arange(len(truth)), np.array([], int))]:
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            if set(patient[tr]) & set(patient[va]):
                raise ValueError("Pneumothorax prediction crossed patient groups")
            context, aux = covariate_folds(x[tr], concomitant[tr], patient[tr], 55)
            models = {
                k: train(z, truth[tr])
                for k, z in design_context(x[tr], context).items()
            }
            if len(va):
                for k, z in design_context(x[va], risk_prediction(x[va], aux)).items():
                    good.setdefault(k, np.empty(len(truth)))[va] = expit(
                        score(models[k], z)
                    )
        result = performance(good, truth, patient, 65)
        slices = {}
        for k, z in good.items():
            q = np.argsort(-z, kind="stable")[:65]
            together = concomitant[q].any(1)
            slices[k] = dict(
                only_target_positive=int((truth[q] & ~together).sum()),
                cofinding_and_target_positive=int((truth[q] & together).sum()),
            )
        c = result["observed"]["aligned"]
        controls = [
            result["observed"][m] for m in ("additive", "two_readers", "raw_six")
        ]
        advance = all(
            c["positive_images"] > m["positive_images"]
            and c["positive_patients"] >= m["positive_patients"]
            and c["log_loss"] < m["log_loss"]
            for m in controls
        )
        pack = dict(
            development=result,
            advance=advance,
            heads=models,
            cofactors=aux,
            case_mix=slices,
        )
        freeze(fit_path, pack)
    freeze(
        args.output,
        dict(
            advance=pack["advance"],
            development=pack["development"],
            case_mix=pack["case_mix"],
            fit_sha256=sha(fit_path),
        ),
    )
    print(
        {
            k: (v["positive_images"], v["positive_patients"], v["log_loss"])
            for k, v in pack["development"]["observed"].items()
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
