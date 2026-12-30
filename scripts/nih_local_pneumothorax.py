"""Test spatial pooling from the frozen CheXpert-only DenseNet at 224 pixels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from detail_reliability import CHEX_SHA, LABELS, batches, save, transform
from nih_expert_reference import annotations
from nih_paired import sha
from nih_pneumothorax_stack import C_GRID, cached, design, labels, learn
from paired_metrics import freeze

FINDING = LABELS.index("Pneumothorax")


class Encoder:
    def __init__(self, weights):
        import torchxrayvision as xrv

        if sha(weights) != CHEX_SHA:
            raise ValueError("Unexpected CheXpert-only checkpoint")
        spec = xrv.models.model_urls["chex"]
        self.names = spec["labels"]
        original = torch.load(weights, map_location="cpu", weights_only=False)
        self.model = xrv.models.DenseNet(num_classes=len(self.names))
        self.model.load_state_dict(original.state_dict())
        self.model.input_resolution = 224
        self.model.eval().to("mps")
        self.finding = self.names.index("Pneumothorax")
        self.trained = np.flatnonzero(np.isfinite(spec["op_threshs"])).tolist()

    @torch.inference_mode()
    def pool(self, image):
        x = image[:, None].to("mps") * 2048 - 1024
        features = self.model.features(x).relu()
        cells = self.model.classifier(features.permute(0, 2, 3, 1))
        if cells.shape[1:3] != (7, 7):
            raise ValueError("Expected DenseNet 7x7 feature grid")
        global_logits = cells.mean(dim=(1, 2))
        torch.testing.assert_close(
            global_logits,
            self.model.classifier(features.mean((2, 3))),
            atol=1e-5,
            rtol=1e-5,
        )
        pooled = {"global": global_logits[:, self.trained]}
        for name, regions in (
            ("local", cells[:, 1:-1, 1:-1]),
            ("edge_inclusive", cells),
        ):
            regions = regions.flatten(1, 2)
            top = torch.topk(regions[:, :, self.finding], 4, dim=1, sorted=True).indices
            local = regions.gather(1, top[:, :, None].expand(-1, -1, regions.shape[-1]))
            pooled[name] = torch.cat(
                (pooled["global"], local.mean(dim=1)[:, self.trained]), dim=1
            )
        pooled["raw"] = global_logits[:, [self.names.index(label) for label in LABELS]]
        return {key: value.cpu().numpy() for key, value in pooled.items()}


def extract(root, config, expected, dest, deadline):
    shards = root / "nih-expert-expansion/shards"
    arrays = []
    model = None
    for name, contract in sorted(config["scans"].items()):
        source = shards / name
        cache = dest / f"{source.stem}.npz"
        if cache.exists():
            arrays.append(cached(cache))
            continue
        if time.time() >= deadline:
            raise TimeoutError("Campaign extraction cutoff")
        if sha(source) != contract["sha256"]:
            raise ValueError("NIH shard checksum differs")
        pieces = []
        for rows, images in batches(source, set(expected["ids"]), 16):
            if time.time() >= deadline:
                raise TimeoutError("Campaign extraction cutoff")
            if model is None:
                model = Encoder(root / "reliability-v2/inputs/chex.pt")
            pixels, _ = transform(images, head=True)
            pieces.append(
                dict(
                    ids=np.array([r["image_id"] for r in rows]),
                    patient=np.array([r["patient_id"] for r in rows]),
                    **model.pool(pixels["H"]),
                )
            )
        if pieces:
            shard = {
                key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]
            }
            save(cache, **shard)
            freeze(cache.with_suffix(".json"), {"sha256": sha(cache)})
            arrays.append(shard)
            print(source.stem, len(shard["ids"]), flush=True)
    data = {key: np.concatenate([part[key] for part in arrays]) for key in arrays[0]}
    ids = data["ids"]
    if len(set(ids)) != len(ids) or set(ids) != set(expected["ids"]):
        raise ValueError("Spatial sample differs from prior pixel audit")
    lookup = {key: idx for idx, key in enumerate(ids)}
    order = [lookup[key] for key in expected["ids"]]
    aligned = {key: value[order] for key, value in data.items()}
    np.testing.assert_array_equal(aligned["patient"], expected["patient"])
    np.testing.assert_allclose(
        aligned["raw"], expected["chex_H"], atol=0.003, rtol=0.001
    )
    return aligned


def source_result(x, y, patient, ids):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    oof = np.empty((len(C_GRID), len(y)))
    for train, valid in cv.split(x, y, patient):
        scaler = StandardScaler().fit(x[train])
        for i, c in enumerate(C_GRID):
            model = LogisticRegression(C=c, max_iter=1000).fit(
                scaler.transform(x[train]), y[train]
            )
            oof[i, valid] = model.predict_proba(scaler.transform(x[valid]))[:, 1]
    losses = np.array([log_loss(y, row) for row in oof])
    best = oof[losses.argmin()]
    queue = np.lexsort((ids, -best))[: int(0.1 * len(y))]
    return dict(
        log_loss=float(losses.min()),
        positive_images=int(y[queue].sum()),
        positive_patients=len(set(patient[queue][y[queue]])),
        slots=len(queue),
    )


def develop(args):
    root = args.work
    dev_root = root / "nih-expert-expansion"
    config_path = dev_root / "protocol.json"
    config = json.loads(config_path.read_text())
    reader = root / "reliability-v2/cxr/lock.json"
    if sha(args.expert) != config["consensus"] or sha(reader) != config["model_lock"]:
        raise ValueError("Changed development labels or reader weights")
    dev = cached(dev_root / "heldout.npz")
    expert, _ = annotations(args.expert, "all")
    yd = labels(dev, expert)
    if (len(yd), np.nansum(yd), len(set(dev["patient"]))) != (655, 122, 434):
        raise ValueError("Development cohort differs")
    freeze(
        args.cache / "protocol.json",
        dict(
            config=sha(config_path),
            dev=sha(dev_root / "heldout.npz"),
            expert=sha(args.expert),
            reader=sha(reader),
            encoder=CHEX_SHA,
            code=sha(Path(__file__)),
            rule="Keep spatial head if interior spatial pooling improves both grouped log loss and image yield "
            "over the matched global head and two-score head at 10% queue capacity.",
        ),
    )
    data = extract(root, config, dev, args.cache, args.deadline)
    valid = np.isfinite(yd)
    y = yd[valid].astype(bool)
    patient, ids = (dev[key][valid] for key in ("patient", "ids"))
    global_readers = design(dev, json.loads(reader.read_text())["head"])[:, [0, 3]]
    model_input = {name: data[name] for name in ("global", "local", "edge_inclusive")}
    model_input["two_score"] = global_readers
    rows = {
        name: source_result(x[valid], y, patient, ids)
        for name, x in model_input.items()
    }
    local = rows["local"]
    advance = all(
        local["log_loss"] < rows[control]["log_loss"]
        and local["positive_images"] > rows[control]["positive_images"]
        for control in ("global", "two_score")
    )
    fits = {name: learn(x[valid], y, patient) for name, x in model_input.items()}
    freeze(
        args.cache / "fit.json",
        dict(
            development=rows,
            advance=advance,
            models=fits,
            known=int(valid.sum()),
            positives=int(y.sum()),
        ),
    )
    print(json.dumps(dict(development=rows, advance=advance)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--deadline", type=int, default=1797787405)
    options = parser.parse_args()
    options.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    develop(options)
