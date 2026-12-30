"""Check whether the frozen spatial head benefits from a 320-pixel input grid."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from detail_reliability import CHEX_SHA, batches, resize, save
from nih_expert_reference import annotations
from nih_local_pneumothorax import Encoder, extract, source_result
from nih_paired import sha
from nih_pneumothorax_stack import cached, labels, learn
from paired_metrics import freeze


class ResolutionEncoder(Encoder):
    @torch.inference_mode()
    def pool320(self, images):
        self.model.input_resolution = 320
        x = (
            resize(np.stack(images).astype("f") / 255, 320)[:, None].to("mps") * 2048
            - 1024
        )
        hidden = self.model.features(x).relu()
        # Put the same number of position bins on the input at both resolutions.
        pooled = torch.nn.functional.adaptive_avg_pool2d(hidden.cpu(), (7, 7)).to("mps")
        cells = self.model.classifier(pooled.permute(0, 2, 3, 1))
        mean = self.model.classifier(hidden.mean((2, 3)))
        native = self.model(x)
        torch.testing.assert_close(mean, native, atol=1e-5, rtol=1e-5)
        regions = cells[:, 1:-1, 1:-1].flatten(1, 2)
        top = torch.topk(regions[:, :, self.finding], 4, dim=1).indices
        selected = regions.gather(1, top[:, :, None].expand(-1, -1, regions.shape[-1]))
        global_value = mean[:, self.trained].cpu().numpy()
        local = selected.mean(dim=1)[:, self.trained].cpu().numpy()
        return global_value, np.column_stack([global_value, local])


def high_features(args, config, expected):
    path = args.cache / "spatial-320.npz"
    if path.exists():
        return cached(path)
    encoder = ResolutionEncoder(args.work / "reliability-v2/inputs/chex.pt")
    images = set(expected["ids"])
    features = {}
    for name, fingerprint in sorted(config["scans"].items()):
        shard = args.work / "nih-expert-expansion/shards" / name
        if sha(shard) != fingerprint["sha256"]:
            raise ValueError("Original NIH shard changed")
        for rows, decoded in batches(shard, images, 16):
            if time.time() >= args.deadline:
                raise TimeoutError("Campaign resolution fit cutoff")
            g, local = encoder.pool320(decoded)
            for row, a, b in zip(rows, g, local, strict=True):
                key = row["image_id"]
                if key in features:
                    raise ValueError("Duplicate development exam")
                features[key] = (a, b, row["patient_id"])
        print(name, len(features), flush=True)
    if set(features) != images:
        raise ValueError("Missing development image")
    rows = [features[key] for key in expected["ids"]]
    global_matrix, local_matrix, patient = zip(*rows)
    np.testing.assert_array_equal(patient, expected["patient"])
    data = dict(global_320=np.stack(global_matrix), local_320=np.stack(local_matrix))
    save(path, **data)
    freeze(path.with_suffix(".json"), dict(sha256=sha(path)))
    return data


def run(args):
    exp = args.work / "nih-expert-expansion"
    config_path = exp / "protocol.json"
    config = json.loads(config_path.read_text())
    fit_path = args.spatial / "fit.json"
    dev = json.loads(fit_path.read_text())
    if not dev["advance"] or sha(args.expert) != config["consensus"]:
        raise ValueError(
            "Spatial development did not advance or original expert labels changed"
        )
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            encoder=CHEX_SHA,
            pixel_scale=[224, 320],
            bins=7,
            original=sha(fit_path),
            config=sha(config_path),
            rule="Advance if larger spatial model beats native 224 spatial and 320 global head "
            "on both grouped development image yield and log loss.",
        ),
    )
    expected = cached(exp / "heldout.npz")
    reference, _ = annotations(args.expert, "all")
    truth = labels(expected, reference)
    valid = np.isfinite(truth)
    y = truth[valid].astype(bool)
    high = high_features(args, config, expected)
    low = extract(args.work, config, expected, args.spatial, args.deadline)
    design = dict(global_224=low["global"], local_224=low["local"], **high)
    patient, ids = (expected[key][valid] for key in ("patient", "ids"))
    values = {
        name: source_result(x[valid], y, patient, ids) for name, x in design.items()
    }
    target = values["local_320"]
    advance = all(
        target["positive_images"] > values[name]["positive_images"]
        and target["log_loss"] < values[name]["log_loss"]
        for name in ("local_224", "global_320")
    )
    fits = {name: learn(x[valid], y, patient) for name, x in design.items()}
    freeze(
        args.output,
        dict(
            development=values,
            advances=advance,
            models=fits,
            expert_positives=int(y.sum()),
            expert_images=len(y),
            protocol=sha(args.cache / "protocol.json"),
        ),
    )
    print(json.dumps(dict(development=values, advances=advance)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "expert", "spatial", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
