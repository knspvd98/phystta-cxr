"""Evaluate frozen direct predictions on a second, patient-disjoint NIH expert cohort."""

import argparse
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from detail_reliability import batches, encode_split, load_readers, metadata, old_pixels
from detail_reliability import CHEX_SHA, LABELS, heads_from_cache
from nih_expert_reference import BUNDLED_SHA, annotations, compare_references
from nih_paired import WEIGHTS, sha
from nih_review_queue import review
from paired_metrics import freeze


def run(root, panel, output, replay):
    exp = root / "nih-expert-expansion"
    previous = json.loads((exp / "protocol.json").read_text())
    initial = [root / name for name in previous["previous"]]
    shards = [exp / "shards" / name for name in sorted(previous["scans"])]
    lock = root / "reliability-v2/cxr/lock.json"
    label_path = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(label_path) != BUNDLED_SHA or sha(lock) != previous["model_lock"]:
        raise ValueError("Changed adjudication labels or model lock")
    if (
        sha(panel) != previous["consensus"]
        or sha(root / WEIGHTS["resnet18"]) != previous["models"]["resnet"]
    ):
        raise ValueError("Changed previous panel or ResNet checkpoint")

    freeze(
        output / "protocol.json",
        dict(
            expert_sha256=BUNDLED_SHA,
            panel_sha256=sha(panel),
            lock_sha256=sha(lock),
            models={"chex": CHEX_SHA, "resnet": previous["models"]["resnet"]},
            revision=previous["revision"],
            cohort="Google four-finding test; exclude all patients in the previous 810-exam expert panel "
            "and original train and first two test shards; require binary adjudication and exclude decoded duplicates",
            primary="H versus L at original arm-specific cuts; paired differences in false negatives and false positives",
            inference="patient bootstrap with Bonferroni over 2 models by 2 error rates, 4000 draws",
            queue="secondary all-exam queue at 10%; H versus H plus signed detail ranks, stable ties by NIH image ID",
            comparison="same hospital as earlier NIH experiments",
        ),
    )

    original, _ = annotations(panel, "all")
    adjudicated, findings = annotations(label_path, "four")
    prior_patients = set(original.patient)
    for path in initial:
        prior_patients.update(row["patient_id"] for row in metadata(path))
    eligible = adjudicated.loc[~adjudicated.patient.isin(prior_patients)].dropna()
    observed = pd.read_csv(label_path).set_index("Image Index")["View Position"]
    seen = set()
    readers = None
    if not replay:
        for path, digest in zip(initial, previous["previous"].values(), strict=True):
            if sha(path) != digest:
                raise ValueError("Changed previous NIH input")
        seen = old_pixels(initial)
        for path in shards:
            if sha(path) != previous["scans"][path.name]["sha256"]:
                raise ValueError("Changed NIH test shard")
            for _, decoded in batches(path, set(original.index), 16):
                seen.update(hashlib.sha256(image).digest() for image in decoded)
        readers = load_readers(root, "mps")

    pieces, matched = [], set()
    for path in shards:
        available = {row["image_id"]: row["patient_id"] for row in metadata(path)}
        ids = set(eligible.index) & available.keys()
        if not ids:
            continue
        if matched & ids or any(available[i] != eligible.at[i, "patient"] for i in ids):
            raise ValueError("Unexpected image ID or patient mapping")
        matched.update(ids)
        cache = output / (path.stem + ".npz")
        if replay:
            if (
                sha(cache)
                != json.loads(cache.with_suffix(".json").read_text())["sha256"]
            ):
                raise ValueError("Changed prediction cache")
            with np.load(cache, allow_pickle=False) as archive:
                data = dict(archive)
        else:
            data = encode_split(path, ids, readers, cache, 16, seen=seen)
        if not set(data["ids"]) <= ids:
            raise ValueError("Prediction cache has unexpected images")
        pieces.append(data)

    if matched != set(eligible.index):
        raise ValueError("Incomplete eligible cohort")
    ids = np.concatenate([p["ids"] for p in pieces])
    order = np.argsort(ids, kind="stable")
    data = {
        name: np.concatenate([p[name] for p in pieces])[order] for name in pieces[0]
    }
    ids = data["ids"]
    if len(set(ids)) != len(ids) or set(data["patient"]) & prior_patients:
        raise ValueError("Cohort overlap")
    audit = compare_references(
        data, json.loads(lock.read_text()), adjudicated, findings
    )
    truth = eligible.loc[ids, findings[0]].to_numpy(dtype=int)
    col = LABELS.index(findings[0])
    projection = observed.loc[np.char.add(ids.astype(str), ".png")]
    fit = heads_from_cache(json.loads(lock.read_text())["head"])
    queues = {}
    for model, score in [("chex", lambda z: z), ("resnet", fit)]:
        h, low = (score(data[f"{model}_{arm}"])[:, col] for arm in ("H", "L"))
        queues[model] = review(
            truth,
            data["patient"],
            {"H": h, "L": low, "H_plus_signed": rankdata(h) + rankdata(h - low)},
        )
    freeze(
        output / "results.json",
        dict(
            protocol_sha256=sha(output / "protocol.json"),
            expert_panel_n=len(adjudicated),
            eligible_n=len(eligible),
            duplicates_removed=len(eligible) - len(ids),
            n=len(ids),
            patients=len(set(data["patient"])),
            positive=int(truth.sum()),
            views=projection.value_counts().to_dict(),
            audit=audit,
            all_exam_queues=queues,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous_panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.root, args.previous_panel, args.output, args.replay)
