"""Test whether a report-trained pneumothorax score helps an expert-label spatial head."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from detail_reliability import CHEX_SHA, batches, metadata, save, transform
from nih_expert_reference import annotations
from nih_local_pneumothorax import Encoder, extract, source_result
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, learn, score
from paired_metrics import freeze


def report_features(path, source, cache, weight_path, deadline):
    target = cache / "report-pooling.npz"
    if target.exists():
        return cached(target)
    encoder = Encoder(weight_path)
    parts = []
    for rows, images in batches(path, {r["image_id"] for r in source}, 16):
        if time.time() >= deadline:
            raise TimeoutError("Campaign report encoding cutoff")
        x, _ = transform(images, head=True)
        parts.append(
            dict(
                patient=np.array([r["patient_id"] for r in rows]),
                y=np.array(["Pneumothorax" in r["label_names"] for r in rows]),
                x=encoder.pool(x["H"])["local"],
            )
        )
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    if len(data["y"]) != len(source):
        raise ValueError("Missing report-labeled training images")
    save(target, **data)
    freeze(target.with_suffix(".json"), dict(sha256=sha(target)))
    return data


def run(args):
    exp = args.work / "nih-expert-expansion"
    source_path = args.work / "train-00000-of-00032.parquet"
    config_path = exp / "protocol.json"
    config = json.loads(config_path.read_text())
    if (
        sha(source_path) != config["previous"][source_path.name]
        or sha(args.expert) != config["consensus"]
    ):
        raise ValueError("Changed NIH source shard or expert labels")
    expected = cached(exp / "heldout.npz")
    external = [
        cached(
            args.work / "nih-direct-pneumothorax" / Path(name).with_suffix(".npz").name
        )
        for name in sorted(config["scans"])
    ]
    rows = metadata(source_path)
    groups = {r["patient_id"] for r in rows}
    if groups & set(expected["patient"]) or any(
        groups & set(piece["patient"]) for piece in external
    ):
        raise ValueError("Report pretraining and expert patients overlap")
    src_config = args.spatial / "protocol.json"
    if json.loads(src_config.read_text())["config"] != sha(config_path):
        raise ValueError("Spatial representation contract differs")
    freeze(
        args.cache / "protocol.json",
        dict(
            source=sha(source_path),
            expert=sha(args.expert),
            config=sha(config_path),
            encoder=CHEX_SHA,
            spatial=sha(src_config),
            code=sha(Path(__file__)),
            source_n=len(rows),
            source_patients=len(groups),
            gate="Require better grouped 10%-budget image yield and log loss than expert-only spatial head. "
            "No target-panel scoring when development gate fails.",
        ),
    )
    data = report_features(
        source_path,
        rows,
        args.cache,
        args.work / "reliability-v2/inputs/chex.pt",
        args.deadline,
    )
    # Report classifier is trained entirely on disjoint patients. Its score supplies a single direction
    # with a distinct penalty in the otherwise identical regularized expert head.
    report = learn(data["x"], data["y"], data["patient"])
    image = extract(args.work, config, expected, args.spatial, args.deadline)
    expert, _ = annotations(args.expert, "all")
    truth = labels(expected, expert)
    keep = np.isfinite(truth)
    x, y, patient, ids = (
        image["local"][keep],
        truth[keep].astype(bool),
        (expected["patient"][keep]),
        expected["ids"][keep],
    )
    report_logit = score(report, x)
    augmented = np.column_stack([x, report_logit])
    control = source_result(x, y, patient, ids)
    candidate = source_result(augmented, y, patient, ids)
    queue = np.lexsort((ids, -report_logit))[: control["slots"]]
    row = dict(
        expert_only=control,
        transfer=candidate,
        report_only=dict(
            positive_images=int(y[queue].sum()),
            positive_patients=len(set(patient[queue][y[queue]])),
            slots=len(queue),
        ),
    )
    gate = (
        candidate["positive_images"] > control["positive_images"]
        and candidate["log_loss"] < control["log_loss"]
    )
    freeze(
        args.output,
        dict(
            source_records=len(data["y"]),
            source_positives=int(data["y"].sum()),
            expert_n=len(y),
            expert_positives=int(y.sum()),
            development=row,
            advances=gate,
            report_model=report,
            expert_only=learn(x, y, patient),
            transfer_model=learn(augmented, y, patient),
        ),
    )
    print(json.dumps(dict(development=row, advances=gate)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "expert", "spatial", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
