"""Match paired PAXRay++ projections using frontal annotation geometry only."""

import argparse
import hashlib
import io
import tarfile
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge


def image_features(archive, ids):
    wanted = {f"{key}_frontal": key for key in ids}
    features = {}
    # Read complete members only. A public byte-range prefix ends mid-member.
    with tarfile.open(archive, "r|gz") as stream:
        while True:
            try:
                member = stream.next()
                if member is None:
                    break
                key = wanted.get(Path(member.name).stem)
                if not member.isfile() or key is None:
                    continue
                raw = stream.extractfile(member).read()
            except (tarfile.ReadError, EOFError):
                break
            with Image.open(io.BytesIO(raw)) as image:
                a = (
                    np.asarray(
                        image.convert("L").resize((160, 160), Image.Resampling.BILINEAR)
                    )
                    / 255.0
                )
            blur = uniform_filter1d(a, 9, axis=1)
            smooth = gaussian_filter(blur, 0.7)
            corrected = np.clip(
                (smooth + 0.65 * (smooth - gaussian_filter(smooth, 2))) * 1.12, 0, 1
            )
            features[key] = np.stack(
                [
                    b.reshape(8, 20, 8, 20).mean((1, 3)).ravel()
                    for b in (a, blur, corrected)
                ]
            )
    return features


def image_check(archive, table):
    features = image_features(archive, table.id)
    eligible = table[table.id.isin(features)].reset_index(drop=True)
    dev = eligible.train.to_numpy()
    if min(dev.sum(), (~dev).sum()) < 20:
        raise ValueError(
            f"Need more frontal images: {dev.sum()} development, {(~dev).sum()} held out"
        )
    x = np.stack([features[k] for k in eligible.id])
    y = eligible.lateral_depth.to_numpy()
    thorax = eligible[["lung_width", "lung_height"]].to_numpy() / 512
    scale = np.maximum(x[dev, 0].std(0), 1e-6)
    mean = x[dev, 0].mean(0)
    model = Ridge(alpha=10).fit((x[dev, 0] - mean) / scale, y[dev])
    control = Ridge(alpha=0.01).fit(thorax[dev], y[dev])
    scores = {"thorax_size": control.predict(thorax[~dev])}
    for j, name in enumerate(("original", "blur", "corrected")):
        scores[name] = model.predict((x[~dev, j] - mean) / scale)
    errors = {
        k: float(
            pd.Series(abs(v - y[~dev]), index=eligible.subject[~dev])
            .groupby(level=0)
            .mean()
            .mean()
        )
        for k, v in scores.items()
    }
    return dict(
        development_cts=int(dev.sum()),
        test_cts=int((~dev).sum()),
        test_patients=int(eligible.subject[~dev].nunique()),
        mae=errors,
    )


def run(root, images=None):
    meta = pd.read_csv(root / "metadata.csv", dtype={"volume_id": str})
    data = json.loads((root / "paxray_test.json").read_text())
    category = {c["name"].lower(): c["id"] for c in data["categories"]}
    names = {category["heart"]: "heart", category["lung"]: "lung"}
    ids = {i["id"]: Path(i["file_name"]).stem for i in data["images"]}
    boxes = {}
    for a in data["annotations"]:
        if a["category_id"] in names:
            key = ids[a["image_id"]], names[a["category_id"]]
            if key in boxes:
                raise ValueError("Duplicate anatomy mask")
            boxes[key] = a["bbox"]
    rows = []
    for m in meta[meta.split == "test"].itertuples():
        a, b = (str(m.volume_id) + "_" + v for v in ("frontal", "lateral"))
        if not all((k, s) in boxes for k in (a, b) for s in ("heart", "lung")):
            continue
        hf, lf, hl, ll = (boxes[k, s] for k in (a, b) for s in ("heart", "lung"))
        if min(hf[2], hf[3], lf[2], lf[3], hl[2], ll[2]) <= 0 or pd.isna(m.patient_key):
            continue
        key = str(m.patient_key)
        # Both projections and any repeat CTs of a patient stay together.
        train = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2 == 0
        rows.append(
            dict(
                id=m.volume_id,
                subject=key,
                source=m.source,
                train=train,
                frontal_width=hf[2] / lf[2],
                frontal_height=hf[3] / lf[3],
                frontal_aspect=hf[2] / hf[3],
                lung_aspect=lf[2] / lf[3],
                lung_width=lf[2],
                lung_height=lf[3],
                lateral_depth=hl[2] / ll[2],
            )
        )
    table = pd.DataFrame(rows)
    train, test = (
        table[table.train == v].reset_index(drop=True) for v in (True, False)
    )
    if set(train.subject) & set(test.subject):
        raise ValueError("Subject leakage")
    cols = ["frontal_width", "frontal_height", "frontal_aspect", "lung_aspect"]
    mean, sd = train[cols].mean(), train[cols].std()

    def feature(d):
        return ((d[cols] - mean) / sd).to_numpy()

    def distances(d):
        x = feature(d)
        r = cdist(x, x)
        r[d.subject.values[:, None] == d.subject.values[None, :]] = np.inf
        r[d.source.values[:, None] != d.source.values[None, :]] = np.inf
        return r

    d = distances(train).min(1)
    tolerance = float(np.quantile(d[np.isfinite(d)], 0.25))
    ranges = distances(test)
    pairs = sorted(
        zip(*np.nonzero(np.triu(ranges <= tolerance, k=1))), key=lambda ij: ranges[ij]
    )
    used, matches = set(), []
    for i, j in pairs:
        keys = (test.subject[i], test.subject[j])
        if any(k in used for k in keys):
            continue
        used.update(keys)
        matches.append((i, j))
    differences = np.array(
        [abs(test.lateral_depth[i] - test.lateral_depth[j]) for i, j in matches]
    )
    predictions = {}
    for name, selected in [
        ("lung_shape", [-1]),
        ("frontal_heart_and_lung", list(range(4))),
    ]:
        model = Ridge(alpha=10).fit(feature(train)[:, selected], train.lateral_depth)
        errors = abs(model.predict(feature(test)[:, selected]) - test.lateral_depth)
        predictions[name] = float(errors.groupby(test.subject).mean().mean())
    result = dict(
        n=len(table),
        development_cts=len(train),
        test_cts=len(test),
        test_patients=test.subject.nunique(),
        test_source_counts=test.source.value_counts().to_dict(),
        threshold=tolerance,
        disjoint_pairs=len(matches),
        median_gap=float(np.median(differences)),
        p90_gap=float(np.quantile(differences, 0.9)),
        max_gap=float(differences.max()),
        mae=predictions,
        versioned_example=dict(
            cts=[test.id[i] for i in matches[int(np.argmax(differences))]],
            lateral_ratio_gap=float(differences.max()),
        ),
    )
    if images is not None:
        result["frontal_image_check"] = image_check(images, table)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--images", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.images), indent=2, allow_nan=False))
