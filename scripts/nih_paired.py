"""Bounded NIH ChestX-ray14 pilot. Cache features separately from labels and policies."""

import argparse
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from torchvision import models

LABELS = ["Effusion", "Atelectasis", "Infiltration", "Pneumothorax"]
WEIGHTS = {
    "resnet18": "resnet18-f37072fd.pth",
    "densenet121": "densenet121-a639ec97.pth",
}
SHARDS = {
    "train": "5590243a9fa5bc705e387aea9a92d1f7f56642211b73a5a72b6fb75315bfcc48",
    "test": "3858703cdbd0a4bb781818046b144388c18cce39827a36cd46b6c6f7f906f89d",
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def variants(x, seed):
    # Fixed horizontal motion and reduced photon budget, simulated after resizing.
    rng = np.random.default_rng(seed)
    blurred = uniform_filter1d(x, 9, axis=-1)
    for name, image in [
        ("clean", x),
        ("motion", blurred),
        ("exposure", x),
        ("joint", blurred),
    ]:
        if name in ("exposure", "joint"):
            image = np.clip(rng.poisson(64 * 0.65 * image) / 64, 0, 1).astype("f")
        yield name, image
        yield name + "_flip", image[:, :, ::-1].copy()
        # A single image-only restoration for all conditions, including clean.
        smooth = gaussian_filter(image, (0, 0.7, 0.7))
        detail = smooth - gaussian_filter(smooth, (0, 2, 2))
        yield name + "_soft", np.clip((smooth + 0.65 * detail) * 1.12, 0, 1)


def load_encoder(root, name, device):
    path = root / WEIGHTS[name]
    if not sha(path).startswith(path.stem.split("-")[1]):
        raise ValueError("Unexpected model weights")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = getattr(models, name)(weights=None)
    state = {
        re.sub(r"(norm|relu|conv)\.([12])\.", r"\1\2.", k): v for k, v in state.items()
    }
    model.load_state_dict(state)
    if name == "resnet18":
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    return model.eval().to(device)


@torch.inference_mode()
def encode(model, images, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    return np.concatenate(
        [
            model((torch.from_numpy(x[:, None]).to(device) - mean) / std).cpu().numpy()
            for x in np.array_split(images, (len(images) + 31) // 32)
        ]
    )


def read(root, split):
    (path,) = root.glob(split + "-*.parquet")
    if sha(path) != SHARDS[split]:
        raise ValueError("Unexpected NIH shard")
    rows, images = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row.pop("image")["bytes"])) as im:
                images.append(
                    np.asarray(
                        im.convert("L").resize((160, 160), Image.Resampling.BILINEAR)
                    )
                )
            rows.append(row)
    return rows, np.stack(images)


def run(root, out, device, name):
    start = time.monotonic()
    model = load_encoder(root, name, device)
    seen = set()
    out.mkdir(exist_ok=True, parents=True)
    contract = out / f"{name}_inputs.json"
    spec = {
        "shards": SHARDS,
        "weights": sha(root / WEIGHTS[name]),
        "device": device,
        "resize": 160,
        "seeds": [2026, 2027],
        "transform_version": 1,
    }
    if contract.exists() and json.loads(contract.read_text()) != spec:
        raise ValueError("Use a new directory for incompatible feature inputs")
    contract.write_text(json.dumps(spec, indent=2))
    for split in ("train", "test"):
        rows, x = read(root, split)
        groups = np.array([r["patient_id"] for r in rows])
        ids = np.array([r["image_id"] for r in rows])
        if seen.intersection(groups) or len(set(ids)) != len(rows):
            raise ValueError("Patient overlap or duplicate image")
        seen.update(groups)
        y = np.array([[int(k in r["label_names"]) for k in LABELS] for r in rows])
        train = np.array([r["fold"] is not None and r["fold"] < 6 for r in rows])
        if set(groups[train]).intersection(groups[~train]):
            raise ValueError("Head and development overlap")

        def features(key, inputs, split=split):
            target = out / f"{name}_{split}_{key}.npy"
            if not target.exists():
                np.save(target, encode(model, inputs, device))
            values = np.load(target)
            if values.shape[0] != len(inputs) or not np.isfinite(values).all():
                raise ValueError(f"Invalid cached features in {target}")
            return values

        if split == "train":
            z = features("head", x[train].astype("f") / 255)
            heads = [
                LogisticRegression(C=0.01, max_iter=500).fit(z, col)
                for col in y[train].T
            ]
        a = x[~train].astype("f") / 255
        data = {
            "y": y[~train],
            "patient": groups[~train],
            "ids": ids[~train],
            "labels": LABELS,
            "ap_view": np.array([r["view_position"] == "AP" for r in rows])[~train],
        }
        for key, inputs in variants(a, 2026 if split == "train" else 2027):
            if split == "train" and key.startswith("joint"):
                continue
            h = features(key, inputs)
            data[key] = np.stack([clf.predict_proba(h)[:, 1] for clf in heads], axis=1)
            if "_" not in key:
                data[key + "_energy"] = np.mean(
                    np.diff(inputs, axis=-1) ** 2, axis=(1, 2)
                )
            print(name, split, key, round(time.monotonic() - start, 1), flush=True)
        np.savez(out / f"{name}_{split}.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for encoder in WEIGHTS:
        run(args.root, args.out, args.device, encoder)
