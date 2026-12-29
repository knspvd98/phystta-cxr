"""Test matched left–right spatial contrasts for fixed-workload pneumothorax triage."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold

from detail_reliability import batches, save, transform
from nih_expert_reference import annotations
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, score
from nih_spatial_alignment import SpatialEncoder, performance, train
from paired_metrics import freeze

PAPER = "https://www.nature.com/articles/s41598-021-89194-4"


def features(z, previous):
    a, b = z[:, :, :2], z[:, :, -2:][:, :, ::-1]
    marginal = np.column_stack(
        [
            previous,
            np.maximum(a.max((1, 2)), b.max((1, 2))),
            np.abs(a.mean((1, 2)) - b.mean((1, 2))),
            (a + b).mean((1, 2)),
        ]
    )

    def contrast(x, y):
        delta = np.abs(x - y)
        return np.column_stack(
            [
                delta.max((1, 2)),
                delta.mean((1, 2)),
                delta[:, :2].mean((1, 2)),
                delta[:, -2:].mean((1, 2)),
            ]
        )

    return dict(
        local=previous,
        marginal=marginal,
        aligned=np.column_stack([marginal, contrast(a, b)]),
        shifted=np.column_stack([marginal, contrast(a, np.roll(b, 2, axis=1))]),
    )


def stream(args, config, source):
    root = args.work / "nih-expert-expansion/shards"
    previous = args.work / "sustained-campaign/cxr"
    net = None
    pieces = []
    for name, contract in sorted(config["scans"].items()):
        path = root / name
        key = path.with_suffix(".npz").name
        cache = args.cache / key
        if cache.exists():
            pieces.append(cached(cache))
            continue
        old = cached(previous / key)
        wanted = set(old["ids"]) & set(source["ids"])
        if not wanted:
            continue
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        if sha(path) != contract["sha256"]:
            raise ValueError("NIH image shard changed")
        lookup = {image: j for j, image in enumerate(old["ids"])}
        rows = []
        if net is None:
            net = SpatialEncoder(args.work / "reliability-v2/inputs/chex.pt")
        for info, images in batches(path, wanted, 16):
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            ids = np.array([item["image_id"] for item in info])
            high = transform(images, head=True)[0]["H"]
            maps = net.local_logits(high)
            rows.append(
                dict(ids=ids, **features(maps, old["local"][[lookup[i] for i in ids]]))
            )
        result = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        if set(result["ids"]) != wanted:
            raise ValueError("NIH shard cohort changed")
        save(cache, **result)
        freeze(cache.with_suffix(".json"), {"sha256": sha(cache)})
        pieces.append(result)
        print(path.stem, len(wanted), flush=True)
    compiled = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    lookup = {key: j for j, key in enumerate(compiled.pop("ids"))}
    if set(lookup) != set(source["ids"]):
        raise ValueError("Development identifiers changed")
    order = [lookup[k] for k in source["ids"]]
    return {k: z[order] for k, z in compiled.items()}


def run(args):
    root = args.work / "nih-expert-expansion"
    protocol = json.loads((root / "protocol.json").read_text())
    data = cached(root / "heldout.npz")
    if sha(args.expert) != protocol["consensus"]:
        raise ValueError("Consensus file changed")
    y = labels(data, annotations(args.expert, "all")[0])
    patient = data["patient"]
    if (len(y), int(y.sum()), len(set(patient))) != (655, 122, 434):
        raise ValueError("NIH source is not the reference cohort")
    prior = args.work / "sustained-campaign/cxr/fit.json"
    lock = args.cache / "protocol.json"
    freeze(
        lock,
        dict(
            code=sha(Path(__file__)),
            sources=(sha(root / "heldout.npz"), sha(prior)),
            literature=PAPER,
            mechanism="Same-image contralateral contrast on the frozen interior map, alongside the original local features.",
            placebo="Vertically roll the contralateral map, preserving its magnitude distribution and all global features.",
            endpoint="65 reviews, distinct expert-positive patients and positive images; balanced log-loss guard.",
            gate="Add one image over every matched control with no patient loss and lower log loss than local and shifted arms. Cohort previously exposed.",
        ),
    )
    fitfile = args.cache / "fit.json"
    if fitfile.exists():
        fit = json.loads(fitfile.read_text())
    else:
        x = stream(args, protocol, data)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=314)
        p, models = {}, {}
        for mode, z in x.items():
            oof = np.empty(len(y))
            for train_idx, val_idx in cv.split(z, y, patient):
                if set(patient[train_idx]) & set(patient[val_idx]):
                    raise ValueError("Review comparisons must be patient disjoint")
                oof[val_idx] = expit(
                    score(train(z[train_idx], y[train_idx]), z[val_idx])
                )
            p[mode] = oof
            models[mode] = train(z, y)
        result = performance(p, y.astype(bool), patient, 65)
        aligned = result["observed"]["aligned"]
        advance = all(
            aligned["positive_images"] > m["positive_images"]
            and aligned["positive_patients"] >= m["positive_patients"]
            and aligned["log_loss"] < m["log_loss"]
            for k, m in result["observed"].items()
            if k != "aligned"
        )
        fit = dict(
            protocol_sha256=sha(lock), models=models, assessment=result, advance=advance
        )
        freeze(fitfile, fit)
    freeze(
        args.output,
        dict(
            assessment=fit["assessment"],
            advance=fit["advance"],
            fit_sha256=sha(fitfile),
        ),
    )
    print(
        {
            k: (m["positive_images"], m["positive_patients"])
            for k, m in fit["assessment"]["observed"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "expert", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    torch.set_num_threads(1)
    run(p.parse_args())
