"""Audit image-edge dependence of frozen pneumothorax scores."""

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from detail_reliability import CHEX_SHA, batches, transform
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_local_pneumothorax import Encoder
from nih_paired import sha
from nih_pneumothorax_stack import QUOTA, cached, labels, measure, score
from paired_metrics import freeze

BORDER = 12


def audit(args):
    root = args.work
    config_path = root / "nih-expert-expansion/protocol.json"
    config = json.loads(config_path.read_text())
    fit = json.loads((args.spatial / "fit.json").read_text())
    result = json.loads(args.original.read_text())
    reference = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(reference) != BUNDLED_SHA:
        raise ValueError("Expected the pinned expert labels")
    expert, _ = annotations(reference, "four")
    args.cache.mkdir(parents=True, exist_ok=True)
    freeze(
        args.cache / "protocol.json",
        dict(
            original=sha(args.original),
            model=sha(args.spatial / "fit.json"),
            encoder=CHEX_SHA,
            images=sha(config_path),
            labels=BUNDLED_SHA,
            border=BORDER,
            code=sha(Path(__file__)),
            perturbation="Replace the outer 12 pixels on each edge with the nearest preserved interior pixel. "
            "All preserved interior pixels remain identical.",
        ),
    )
    model = Encoder(root / "reliability-v2/inputs/chex.pt")
    pieces = []
    for name, stamp in sorted(config["scans"].items()):
        path = root / "nih-expert-expansion/shards" / name
        if sha(path) != stamp["sha256"]:
            raise ValueError("Original NIH test shard changed")
        expected = cached(
            root / "nih-direct-pneumothorax" / Path(name).with_suffix(".npz").name
        )
        cache = args.cache / Path(name).with_suffix(".json").name
        found = {}
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved["shard"] != stamp["sha256"]:
                raise ValueError("Image perturbation source changed")
            found = saved["scores"]
        else:
            for rows, images in batches(path, set(expected["ids"]), 16):
                if time.time() >= args.deadline:
                    raise TimeoutError("Campaign border audit cutoff")
                views, _ = transform(images, head=True)
                image = views["H"]
                interior = image[:, BORDER:-BORDER, BORDER:-BORDER]
                shaded = pad(interior[:, None], [BORDER] * 4, mode="replicate")[:, 0]
                np.testing.assert_array_equal(
                    shaded[:, BORDER:-BORDER, BORDER:-BORDER], interior
                )
                clean = model.pool(image)
                modified = model.pool(shaded)
                p = {
                    f"{key}_{mode}": score(fit["models"][key], data[key])
                    for key in ("local", "global")
                    for mode, data in (("clean", clean), ("masked", modified))
                }
                for i, row in enumerate(rows):
                    key = row["image_id"]
                    if key in found:
                        raise ValueError("Duplicate radiograph in border audit")
                    found[key] = {arm: float(s[i]) for arm, s in p.items()}
            freeze(cache, dict(shard=stamp["sha256"], scores=found))
        if set(found) != set(expected["ids"]):
            raise ValueError(
                "Border audit did not replay previously audited radiographs"
            )
        y = labels(expected, expert)
        for i, key in enumerate(expected["ids"]):
            pieces.append((key, expected["patient"][i], y[i], found[key]))
    pieces.sort(key=lambda x: x[0])
    y = np.asarray([r[2] for r in pieces])
    if len(y) != 609 or not np.isfinite(y).all() or int(y.sum()) != 43:
        raise ValueError("Border audit evaluation sample differs")
    y = y.astype(bool)
    groups = np.unique([r[1] for r in pieces], return_inverse=True)[1]
    n = groups.max() + 1
    keys = ("global_clean", "global_masked", "local_clean", "local_masked")
    scores = {name: np.array([r[3][name] for r in pieces]) for name in keys}
    order = {key: np.argsort(-values, kind="stable") for key, values in scores.items()}
    observed = {
        key: measure(ix, y, groups, np.ones(n, dtype=int)).tolist()
        for key, ix in order.items()
    }
    if (
        observed["global_clean"] != result["counts"]["global"]
        or observed["local_clean"] != result["counts"]["local"]
    ):
        raise ValueError("Original frozen CXR queue did not replay")
    summaries = {}
    rng = np.random.default_rng(2026)
    counts = [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(4000)]
    for name in ("global", "local"):
        clean, masked = order[f"{name}_clean"], order[f"{name}_masked"]
        delta = [
            measure(masked, y, groups, ncopy) - measure(clean, y, groups, ncopy)
            for ncopy in counts
        ]
        summaries[name] = dict(
            replaced_queue_exams=QUOTA - len(set(masked[:QUOTA]) & set(clean[:QUOTA])),
            adjusted_ci=np.quantile(
                delta, [0.025 / 4, 1 - 0.025 / 4], axis=0
            ).T.tolist(),
        )
    freeze(
        args.output,
        dict(
            slots=QUOTA,
            images=len(y),
            patients=int(n),
            counts=observed,
            mask_sensitivity=summaries,
            protocol=sha(args.cache / "protocol.json"),
            hypothesis="Frozen predictions under an artificial edge replacement on the reused NIH panel.",
        ),
    )
    print(observed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "spatial", "original", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    torch.set_num_threads(1)
    audit(parser.parse_args())
