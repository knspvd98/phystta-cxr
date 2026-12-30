"""Matched JPEG control for the frozen NIH motion-blur experiment."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from nih_paired import encode, load_encoder, read
from PIL import Image
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def jpeg(images):
    output = []
    for image in images:
        with io.BytesIO() as stream:
            Image.fromarray(image).save(
                stream, format="JPEG", quality=95, optimize=False
            )
            stream.seek(0)
            with Image.open(stream) as decoded:
                output.append(np.asarray(decoded))
    return np.stack(output).astype("f") / 255


def run(inputs, cache, device):
    plan = json.loads((cache / "lock.json").read_text())
    train_rows, _ = read(inputs, "train")
    rows, pixels = read(inputs, "test")
    test_ids = np.array([r["image_id"] for r in rows])
    idx = [r for r in train_rows if r["fold"] is not None and r["fold"] < 6]
    control = jpeg(pixels)
    a = uniform_filter1d(pixels.astype("f"), 9, axis=-1).round().astype("uint8")
    blurred = jpeg(a)
    output, changes = {}, []
    for name in ("resnet18", "densenet121"):
        saved = np.load(cache / f"{name}_test.npz")
        np.testing.assert_array_equal(saved["ids"], test_ids)
        label = saved["labels"].tolist()
        y = saved["y"].astype(bool)
        thresholds = np.asarray(plan[name]["cuts"]["raw"])
        model = load_encoder(inputs, name, device)
        z = np.load(cache / f"{name}_train_head.npy")
        heads = [
            LogisticRegression(C=0.01, max_iter=500).fit(
                z, [int(k in r["label_names"]) for r in idx]
            )
            for k in label
        ]
        pairs = []
        # Match the prior replay before attributing effects to the transform.
        for image in (pixels.astype("f") / 255, control, blurred):
            rep = encode(model, image, device)
            pairs.append(np.stack([m.predict_proba(rep)[:, 1] for m in heads], axis=1))
        orig, recode, motion = pairs
        np.testing.assert_allclose(saved["clean"], orig, atol=2e-4, rtol=2e-4)

        def table(pre, post):
            pre_pos, post_pos = pre >= thresholds, post >= thresholds
            return {
                k: dict(
                    positives=int(y[:, j].sum()),
                    negatives=int((~y[:, j]).sum()),
                    new_misses=int((y[:, j] & pre_pos[:, j] & ~post_pos[:, j]).sum()),
                    recovered=int((y[:, j] & ~pre_pos[:, j] & post_pos[:, j]).sum()),
                    delta_fp=int(
                        (~y[:, j] & post_pos[:, j]).sum()
                        - (~y[:, j] & pre_pos[:, j]).sum()
                    ),
                    auc=[roc_auc_score(y[:, j], q[:, j]) for q in (pre, post)],
                    ap=[average_precision_score(y[:, j], q[:, j]) for q in (pre, post)],
                )
                for j, k in enumerate(label)
            }

        output[name] = dict(
            reencode_vs_original=table(orig, recode),
            blur_vs_reencode=table(recode, motion),
            energy_median=[
                float(np.median(np.mean(np.diff(im, axis=-1) ** 2, axis=(1, 2))))
                for im in (pixels.astype("f") / 255, control, blurred)
            ],
        )
        changes.append((saved["clean"] >= thresholds) & (saved["motion"] < thresholds))
    output["overlap_original_motion"] = {}
    for j, k in enumerate(label):
        a, b = [q[:, j] & y[:, j] for q in changes]
        expected = sum(
            a[m].sum() * b[m].mean()
            for view in (True, False)
            if (m := (saved["ap_view"] == view) & y[:, j]).any()
        )
        output["overlap_original_motion"][k] = dict(
            positives=int(y[:, j].sum()),
            resnet=int(a.sum()),
            densenet=int(b.sum()),
            both=int((a & b).sum()),
            expected_given_view=float(expected),
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(run(args.inputs, args.cache, args.device), indent=2, allow_nan=False)
    )
