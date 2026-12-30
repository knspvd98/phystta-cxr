"""Test whether aligned local evidence survives a low-pass view on expert NIH exams."""

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from detail_reliability import batches, save, transform
from nih_adaptation_gate import at_budget
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_local_pneumothorax import Encoder
from nih_paired import sha
from nih_patient_dependence import outcomes
from nih_pneumothorax_stack import cached, labels, score
from paired_metrics import freeze

REFERENCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10831523/"
MODES = ("local", "marginals", "reflected", "aligned")


def interaction(high, low):
    nr = high.shape[0]
    a, b = high.reshape(nr, -1), low.reshape(nr, -1)
    ra = rankdata(a, axis=1) / a.shape[1]
    rb = rankdata(b, axis=1) / b.shape[1]
    centered_a, centered_b = (
        ra - ra.mean(1, keepdims=True),
        rb - rb.mean(1, keepdims=True),
    )
    joint = (centered_a * centered_b).sum(1)
    covariance = joint / (
        np.linalg.norm(centered_a, axis=1) * np.linalg.norm(centered_b, axis=1)
    ).clip(1e-6)
    high_ix, low_ix = (
        np.argsort(ra, axis=1, kind="stable")[:, -4:],
        np.argsort(rb, axis=1, kind="stable")[:, -4:],
    )
    overlap = (high_ix[:, :, None] == low_ix[:, None, :]).sum((1, 2))
    joint_max = np.minimum(ra, rb).max(axis=1)
    stable_cell = np.minimum(
        np.maximum(a - a.mean(1, keepdims=True), 0.0),
        np.maximum(b - b.mean(1, keepdims=True), 0.0),
    ).max(axis=1)
    return np.column_stack((covariance, overlap, joint_max, stable_cell))


class SpatialEncoder(Encoder):
    @torch.inference_mode()
    def local_logits(self, image):
        x = image[:, None].to("mps") * 2048 - 1024
        f = self.model.features(x).relu()
        weight = self.model.classifier.weight[self.finding]
        bias = self.model.classifier.bias[self.finding]
        local = torch.einsum("ncij,c->nij", f, weight) + bias
        if local.shape[1:] != (7, 7):
            raise ValueError("Expected CheXpert encoder map at 224px")
        return local[:, 1:-1, 1:-1].cpu().numpy()


def grouped_features(local, high, low):
    marginal_values = np.column_stack(
        (
            high.mean((1, 2)),
            high.max((1, 2)),
            high.std((1, 2)),
            low.mean((1, 2)),
            low.max((1, 2)),
            low.std((1, 2)),
        )
    )
    marginal = np.column_stack((local, marginal_values))
    return dict(
        local=local,
        marginals=marginal,
        reflected=np.column_stack((marginal, interaction(high, low[:, :, ::-1]))),
        aligned=np.column_stack((marginal, interaction(high, low))),
    )


def gather(args, config, images, source, target, scope):
    models = None
    values = []
    keep = set(images["ids"])
    for key, reference in sorted(config["scans"].items()):
        shard = Path(key)
        block = source / shard.with_suffix(".npz").name
        target_cache = target / shard.with_suffix(".npz").name
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        former = cached(block)
        relevant = set(former["ids"]) & keep
        if not relevant:
            continue
        if target_cache.exists():
            values.append(cached(target_cache))
            continue
        path = args.work / "nih-expert-expansion/shards" / shard
        if sha(path) != reference["sha256"]:
            raise ValueError("Changed original image shard")
        if models is None:
            models = SpatialEncoder(args.work / "reliability-v2/inputs/chex.pt")
        stats = []
        for rows, imgs in batches(path, relevant, 16):
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            pixels, _ = transform(imgs)
            keys = np.array([row["image_id"] for row in rows])
            predicted = {view: models.local_logits(pixels[view]) for view in ("H", "L")}
            location = {key: j for j, key in enumerate(former["ids"])}
            baseline = former["local"][[location[key] for key in keys]]
            stats.append(
                dict(
                    ids=keys,
                    **grouped_features(baseline, predicted["H"], predicted["L"]),
                )
            )
        arrays = {k: np.concatenate([part[k] for part in stats]) for k in stats[0]}
        if set(arrays["ids"]) != relevant:
            raise ValueError("Missing development image in original shard")
        save(target_cache, **arrays)
        freeze(target_cache.with_suffix(".json"), {"sha256": sha(target_cache)})
        values.append(arrays)
        print(scope, shard.stem, len(arrays["ids"]), "compact rows", flush=True)
    data = {k: np.concatenate([a[k] for a in values]) for k in values[0]}
    if len(set(data["ids"])) != len(images["ids"]) or set(data["ids"]) != keep:
        raise ValueError("Spatial alignment cohort differs")
    index = {key: i for i, key in enumerate(data["ids"])}
    order = [index[i] for i in images["ids"]]
    return {name: data[name][order] for name in MODES}


def train(x, y):
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=0.1, max_iter=1000).fit(scaler.transform(x), y)
    return dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=lr.coef_[0].tolist(),
        intercept=float(lr.intercept_[0]),
    )


def grouped_fit(x, y, patient):
    p, fit = {}, {}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for name in MODES:
        prob = np.empty(len(y))
        for a, b in cv.split(x[name], y, patient):
            if set(patient[a]) & set(patient[b]):
                raise ValueError("Train and assessment patients overlap")
            m = train(x[name][a], y[a])
            prob[b] = expit(score(m, x[name][b]))
        p[name] = prob
        fit[name] = train(x[name], y)
    return p, fit


def performance(p, y, patient, k):
    _, g = np.unique(patient, return_inverse=True)
    n = int(g.max()) + 1
    ranks = {name: np.argsort(-prob, kind="stable") for name, prob in p.items()}
    obs = {
        name: dict(**at_budget(order, y, g, k), log_loss=float(log_loss(y, p[name])))
        for name, order in ranks.items()
    }
    rng = np.random.default_rng(843)
    controls = tuple(name for name in p if name != "aligned")
    draws = np.empty((4000, len(controls), 2), dtype=int)
    for row in draws:
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        values = outcomes(y, g, ranks, k, counts)
        row[:] = [np.subtract(values["aligned"], values[name]) for name in controls]
    a = 0.025 / (2 * len(controls))
    return dict(
        observed=obs,
        patients=n,
        positive=int(y.sum()),
        slots=k,
        adjusted95=dict(
            zip(
                controls,
                np.quantile(draws, [a, 1 - a], axis=0).transpose(1, 2, 0).tolist(),
            )
        ),
        intervals=("positive images", "positive patients"),
    )


def panel(args, config, train_data, model):
    root = args.work / "nih-direct-pneumothorax"
    parts = [
        cached(root / Path(key).with_suffix(".npz").name)
        for key in sorted(config["scans"])
    ]
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    order = np.argsort(data["ids"], kind="stable")
    data = {key: value[order] for key, value in data.items()}
    reference = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(reference) != BUNDLED_SHA:
        raise ValueError("Changed expert panel labels")
    expert, _ = annotations(reference, "four")
    y = labels(data, expert)
    if set(data["patient"]) & set(train_data["patient"]) or (len(y), y.sum()) != (
        609,
        43,
    ):
        raise ValueError("Comparison cohort provenance changed")
    target = args.cache / "panel"
    target.mkdir(exist_ok=True)
    x = gather(
        args,
        config,
        data,
        args.work / "sustained-campaign/cxr-evaluation",
        target,
        "panel",
    )
    p = {name: expit(score(model[name], x[name])) for name in MODES}
    return performance(p, y.astype(bool), data["patient"], 60)


def run(args):
    root = args.work / "nih-expert-expansion"
    config = json.loads((root / "protocol.json").read_text())
    if sha(args.consensus) != config["consensus"]:
        raise ValueError("Expert development labels changed")
    path = root / "heldout.npz"
    data = cached(path)
    expert, _ = annotations(args.consensus, "all")
    y = labels(data, expert)
    if (len(y), y.sum(), len(set(data["patient"]))) != (655, 122, 434):
        raise ValueError("The development cohort changed")
    baseline = args.work / "sustained-campaign/cxr"
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            development=sha(path),
            expert=config["consensus"],
            source_config=sha(root / "protocol.json"),
            spatial_control=sha(baseline / "fit.json"),
            source=REFERENCE,
            mechanism="Within-image alignment of the same frozen Pneumothorax classifier map at native and low-pass views.",
            negative_control="Horizontal reflection only of the second interior map. Per-view statistics are identical.",
            threshold="Workload top 10%, grouped source scores. Require at least one additional positive image against local, marginals and reflection, without losing a positive patient; log loss lower against all.",
            regime="No segmentation labels. Compact features only. The second panel is previously exposed and runs only after the source gate.",
        ),
    )
    fit_path = args.cache / "fit.json"
    if fit_path.exists():
        lock = json.loads(fit_path.read_text())
    else:
        target = args.cache / "source"
        target.mkdir(exist_ok=True)
        x = gather(args, config, data, baseline, target, "development")
        p, fitted = grouped_fit(x, y, data["patient"])
        dev = performance(p, y.astype(bool), data["patient"], 65)
        aligned = dev["observed"]["aligned"]
        advance = all(
            aligned["positive_images"] > row["positive_images"]
            and aligned["positive_patients"] >= row["positive_patients"]
            and aligned["log_loss"] < row["log_loss"]
            for name, row in dev["observed"].items()
            if name != "aligned"
        )
        lock = dict(
            protocol_sha256=sha(args.cache / "protocol.json"),
            models=fitted,
            development=dev,
            advance=advance,
        )
        freeze(fit_path, lock)
    evidence = panel(args, config, data, lock["models"]) if lock["advance"] else None
    freeze(
        args.output,
        dict(
            fit_sha256=sha(fit_path),
            development=lock["development"],
            advance=lock["advance"],
            exploratory_panel=evidence,
        ),
    )
    print(lock["development"]["observed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "consensus", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
