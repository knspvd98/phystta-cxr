"""Patient-grouped expert-label stack with a frozen second-panel comparison."""

import argparse
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from detail_reliability import LABELS, batches, heads_from_cache, metadata, old_pixels
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_paired import sha
from paired_metrics import freeze

FINDINGS = ("Pneumothorax", "Effusion", "Atelectasis")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
QUOTA = 60


def cached(path):
    stamp = json.loads(path.with_suffix(".json").read_text())
    if sha(path) != stamp["sha256"]:
        raise ValueError(f"Changed NIH cache: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def labels(data, table):
    match = table.reindex(data["ids"])
    np.testing.assert_array_equal(match.patient.to_numpy(), data["patient"])
    return match[FINDINGS[0]].to_numpy()


def design(data, head):
    col = [LABELS.index(k) for k in FINDINGS]
    project = heads_from_cache(head)
    return np.column_stack([data["chex_H"][:, col], project(data["resnet_H"])[:, col]])


def learn(x, y, patient):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    scores = np.empty((len(C_GRID), len(y)))
    for train, valid in cv.split(x, y, patient):
        scaler = StandardScaler().fit(x[train])
        xt, xv = scaler.transform(x[train]), scaler.transform(x[valid])
        for i, c in enumerate(C_GRID):
            model = LogisticRegression(C=c, max_iter=1000).fit(xt, y[train])
            scores[i, valid] = model.predict_proba(xv)[:, 1]
    losses = [log_loss(y, p) for p in scores]
    c = C_GRID[np.argmin(losses)]
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=c, max_iter=1000).fit(scale.transform(x), y)
    return dict(
        c=c,
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        grouped_log_loss=dict(zip(map(str, C_GRID), losses)),
    )


def score(model, x):
    return ((x - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]


def weighted_rank(x, mult):
    _, group = np.unique(x, return_inverse=True)
    counts = np.bincount(group, weights=mult)
    return (np.cumsum(counts) - (counts - 1) / 2)[group]


def measure(order, y, group, mult):
    weights = mult[group[order]]
    chosen = np.clip(QUOTA - np.r_[0, weights.cumsum()[:-1]], 0, weights)
    positive = y[order]
    distinct = np.zeros(len(mult), dtype=int)
    # Within an image tie, patient bootstrap copies share a stable copy order.
    np.maximum.at(distinct, group[order][positive], chosen[positive])
    return np.array([chosen[positive].sum(), distinct.sum()])


def queues(y, patient, x, data, head, model):
    _, group = np.unique(patient, return_inverse=True)
    p, r = x[:, 0], x[:, 3]
    col = LABELS.index(FINDINGS[0])
    res_low = heads_from_cache(head)(data["resnet_L"])[:, col]
    fused = {
        "equal_rank": (p, r),
        "densenet_detail": (p, p - data["chex_L"][:, col]),
        "resnet_detail": (r, r - res_low),
    }
    fixed = {
        "densenet": p,
        "resnet": r,
        "two_score": score(model["two_score"], x[:, [0, 3]]),
        "six_score": score(model["six_score"], x),
    }
    orders = {key: np.argsort(-value, kind="stable") for key, value in fixed.items()}

    def measures(mult):
        dynamic = {
            key: np.argsort(
                -(weighted_rank(a, mult[group]) + weighted_rank(b, mult[group])),
                kind="stable",
            )
            for key, (a, b) in fused.items()
        }
        return {
            key: measure(order, y, group, mult)
            for key, order in (orders | dynamic).items()
        }

    n = group.max() + 1
    counts = measures(np.ones(n, dtype=int))
    mini = {name: [] for name in counts if name != "six_score"}
    rng = np.random.default_rng(42)
    for _ in range(4000):
        mult = np.bincount(rng.integers(n, size=n), minlength=n)
        values = measures(mult)
        for name in mini:
            mini[name].append(values["six_score"] - values[name])
    return {
        name: dict(
            positive_images=int(count[0]),
            positive_patients=int(count[1]),
            **(
                dict(
                    six_minus_control=(counts["six_score"] - count).tolist(),
                    ci95=np.quantile(mini[name], [0.025, 0.975], axis=0).T.tolist(),
                    campaign_ci=np.quantile(
                        mini[name], [0.025 / 3, 1 - 0.025 / 3], axis=0
                    ).T.tolist(),
                )
                if name in mini
                else {}
            ),
        )
        for name, count in counts.items()
    }


def audit_cohort(root, config, expert, adjudicated, development_ids):
    initial = [root / name for name in config["previous"]]
    for path, expected in zip(initial, config["previous"].values(), strict=True):
        if sha(path) != expected:
            raise ValueError("Changed original NIH source")
    excluded = set(expert.patient)
    for path in initial:
        excluded.update(row["patient_id"] for row in metadata(path))
    eligible = adjudicated.loc[~adjudicated.patient.isin(excluded)].dropna()
    seen = old_pixels(initial)
    paths = [
        root / "nih-expert-expansion/shards" / name for name in sorted(config["scans"])
    ]
    present_dev = set()
    for path in paths:
        if sha(path) != config["scans"][path.name]["sha256"]:
            raise ValueError("Changed NIH shard")
        for rows, images in batches(path, set(expert.index), 16):
            for row, image in zip(rows, images, strict=True):
                key = hashlib.sha256(image).digest()
                if row["image_id"] in development_ids:
                    if key in seen:
                        raise ValueError("Development duplicate")
                    present_dev.add(row["image_id"])
                seen.add(key)
    if present_dev != development_ids:
        raise ValueError("Missing development images in pinned shards")
    pieces, present_eval = [], set()
    for path in paths:
        expected_ids = set()
        matches = {
            r["image_id"]: r["patient_id"]
            for r in metadata(path)
            if r["image_id"] in eligible.index
        }
        for rows, _ in batches(path, set(matches), 16, seen=seen):
            for row in rows:
                image = row["image_id"]
                if row["patient_id"] != eligible.at[image, "patient"]:
                    raise ValueError("Evaluation patient ID mismatch")
                expected_ids.add(image)
        p = cached(root / "nih-direct-pneumothorax" / path.with_suffix(".npz").name)
        if expected_ids != set(p["ids"]) or present_eval.intersection(matches):
            raise ValueError("Duplicate or cohort exclusions do not replay")
        present_eval.update(matches)
        pieces.append(p)
    if present_eval != set(eligible.index):
        raise ValueError("Incomplete NIH comparison eligibility")
    ids = np.concatenate([p["ids"] for p in pieces])
    order = np.argsort(ids, kind="stable")
    combined = {
        name: np.concatenate([p[name] for p in pieces])[order] for name in pieces[0]
    }
    return combined, len(eligible) - len(ids)


def run(root, panel, lock, output):
    dev_root = root / "nih-expert-expansion"
    config = json.loads((dev_root / "protocol.json").read_text())
    head_path = root / "reliability-v2/cxr/lock.json"
    if sha(head_path) != config["model_lock"] or sha(panel) != config["consensus"]:
        raise ValueError("Changed reader head or development reference")
    head = json.loads(head_path.read_text())["head"]
    expert, _ = annotations(panel, "all")
    dev = cached(dev_root / "heldout.npz")
    yd = labels(dev, expert)
    keep = np.isfinite(yd)
    x = design(dev, head)[keep]
    if (len(yd), int(np.nansum(yd)), len(set(dev["patient"]))) != (655, 122, 434):
        raise ValueError("Development cohort does not match")
    stamp = dict(
        dev_cache=sha(dev_root / "heldout.npz"),
        expert=sha(panel),
        head=sha(head_path),
        code=sha(Path(__file__)),
    )
    if output is None:
        freeze(
            lock,
            dict(
                stamp,
                known=int(keep.sum()),
                expert_report_disagreements=int(
                    (yd[keep] != dev["y"][keep, LABELS.index(FINDINGS[0])]).sum()
                ),
                primary="six-score vs equal-rank fusion, positive images at 60 slots",
                six_score=learn(x, yd[keep], dev["patient"][keep]),
                two_score=learn(x[:, [0, 3]], yd[keep], dev["patient"][keep]),
            ),
        )
        return
    model = json.loads(lock.read_text())
    if any(model[k] != v for k, v in stamp.items()):
        raise ValueError("Frozen CXR input contract changed")
    annotation = (
        Path(find_spec("torchxrayvision").origin).parent
        / "data/google2019_nih-chest-xray-labels.csv.gz"
    )
    if sha(annotation) != BUNDLED_SHA:
        raise ValueError("Changed comparison adjudication labels")
    adjudicated, _ = annotations(annotation, "four")
    data, duplicates = audit_cohort(root, config, expert, adjudicated, set(dev["ids"]))
    yt = labels(data, adjudicated)
    groups = data["patient"]
    if (
        not np.isfinite(yt).all()
        or set(dev["patient"]) & set(groups)
        or (len(yt), len(set(groups[yt == 1]))) != (609, 30)
    ):
        raise ValueError("Unexpected NIH evaluation panel")
    results = queues(yt.astype(bool), groups, design(data, head), data, head, model)
    if [results[name]["positive_images"] for name in ("densenet", "resnet")] != [4, 7]:
        raise ValueError("Direct NIH counts did not replay")
    freeze(
        output,
        dict(
            images=len(yt),
            positive_images=int(yt.sum()),
            patients=len(set(groups)),
            positive_patients=len(set(groups[yt == 1])),
            duplicate_exclusions=duplicates,
            quota=QUOTA,
            contrasts=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("expert", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    run(args.work, args.expert, args.lock, args.output)
