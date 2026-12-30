"""Fixed-grid paired radiograph detail experiment with a reserved patient check."""

import argparse
import hashlib
import io
import json
import resource
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from nih_paired import SHARDS, load_encoder, sha
from paired_metrics import (
    freeze,
    interval,
    metrics,
    paired_decisions,
    stable_keys,
    threshold,
)

LABELS = ["Atelectasis", "Effusion", "Pneumothorax"]
ARMS = "HLS"
CHEX_SHA = "1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4"
SECOND_SHA = "c1463f281b5fefc4007dabebeec8e604b07ed13588ebffd0794c17c023ac80ea"


def save(path, **values):
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **values)
    temp.replace(path)


def resize(x, size):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return F.interpolate(
        x[:, None], (size, size), mode="bilinear", align_corners=False, antialias=True
    )[:, 0]


def soft(x, strength=1.0):
    a = gaussian_filter(x, (0, 0.7, 0.7))
    b = np.clip((a + 0.65 * (a - gaussian_filter(a, (0, 2, 2)))) * 1.12, 0, 1)
    return x + strength * (b - x)


def transform(decoded, head=False):
    x = np.stack(decoded).astype("f") / 255
    h = resize(x, 224)
    if head:
        return {"H": h}, None
    low = resize(x, 160)
    energy = torch.diff(low, dim=-1).square().mean(dim=(1, 2)).numpy()
    return {"H": h, "L": resize(low, 224), "S": resize(soft(low.numpy()), 224)}, energy


def decode(blob):
    with Image.open(io.BytesIO(blob)) as img:
        if img.size != (1024, 1024):
            raise ValueError("Unrecognized NIH pixel grid")
        return np.asarray(img.convert("L"))


def metadata(path):
    f = pq.ParquetFile(path)
    rows = f.read(columns=["image_id", "patient_id", "fold"]).to_pylist()
    if len({r["image_id"] for r in rows}) != len(rows) or any(
        r["patient_id"] is None for r in rows
    ):
        raise ValueError("Duplicate image ID or missing patient")
    return rows


def batches(path, keep, size, seen=None, boxes=False):
    f = pq.ParquetFile(path)
    columns = ["image", "image_id", "patient_id", "label_names"]
    if boxes:
        columns.append("bboxes")
    for block in f.iter_batches(batch_size=size, columns=columns):
        rows, decoded = [], []
        for row in block.to_pylist():
            if row["image_id"] not in keep:
                continue
            blob = row.pop("image")["bytes"]
            img = decode(blob)
            if seen is not None:
                key = hashlib.sha256(img).digest()
                if key in seen:
                    continue
                seen.add(key)
            row["source_bytes"] = len(blob)
            rows.append(row)
            decoded.append(img)
        if rows:
            yield rows, decoded


def old_pixels(paths):
    seen = set()
    for path in paths:
        for page in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
            for row in page.to_pylist():
                seen.add(hashlib.sha256(decode(row["image"]["bytes"])).digest())
    return seen


def load_readers(root, device):
    path = root / "reliability-v2/inputs/chex.pt"
    import torchxrayvision as xrv

    if not path.exists() or path.stat().st_size != 28381998 or sha(path) != CHEX_SHA:
        raise ValueError("Official CheXpert-only release asset absent or changed")
    spec = xrv.models.model_urls["chex"]
    names = spec["labels"]
    assert spec["input_resolution"] == 224
    assert all(np.isfinite(spec["op_threshs"][names.index(name)]) for name in LABELS)
    # The upstream release contains a legacy serialized model, as used by XRV's loader.
    original = torch.load(path, map_location="cpu", weights_only=False)
    chex = xrv.models.DenseNet(num_classes=len(names))
    chex.load_state_dict(original.state_dict())
    chex.input_resolution = 224
    chex.eval().to(device)
    ix = [names.index(n) for n in LABELS]
    resnet = load_encoder(root, "resnet18", device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def score_chex(images):
        x = images[:, None].to(device) * 2048 - 1024
        return chex(x)[:, ix].cpu().numpy()

    @torch.inference_mode()
    def features(images):
        return resnet((images[:, None].to(device) - mean) / std).cpu().numpy()

    x = torch.linspace(-1024, 1024, 224**2, device=device).reshape(1, 1, 224, 224)
    with torch.inference_mode():
        torch.testing.assert_close(chex(x), chex.classifier(chex.features2(x)))
    return score_chex, features


def heads_from_cache(fits):
    def score(x):
        return np.asarray(x, dtype=float) @ np.array(fits["coef"]).T + fits["intercept"]

    return score


def encode_split(path, keep, readers, output, size, seen=None, head=False):
    started = time.monotonic()
    reader_seconds = {"chex": 0.0, "resnet": 0.0}
    xrv, features = readers
    payload = {}
    transformed = hashlib.sha256()
    for rows, decoded in batches(path, keep, size, seen):
        views, energy = transform(decoded, head)
        chunk = dict(
            ids=[r["image_id"] for r in rows],
            patient=[r["patient_id"] for r in rows],
            y=[[label in r["label_names"] for label in LABELS] for r in rows],
        )
        if not head:
            chunk["energy"] = energy
            chunk["bytes"] = [r["source_bytes"] for r in rows]
        for key, values in views.items():
            transformed.update(values.numpy().tobytes())
            begin = time.monotonic()
            chunk[f"resnet_{key}"] = features(values)
            reader_seconds["resnet"] += time.monotonic() - begin
            if not head:
                begin = time.monotonic()
                chunk[f"chex_{key}"] = xrv(values)
                reader_seconds["chex"] += time.monotonic() - begin
        for k, v in chunk.items():
            payload.setdefault(k, []).append(v)
    if not payload:
        raise ValueError("No eligible radiographs")
    data = {k: np.concatenate(v) for k, v in payload.items()}
    assert len(set(data["ids"])) == len(data["ids"])
    assert all(np.isfinite(v).all() for k, v in data.items() if k != "ids")
    save(output, **data)
    cost = dict(
        seconds=time.monotonic() - started,
        reader_seconds=reader_seconds,
        images=len(data["ids"]),
        patient_count=len(set(data["patient"])),
        passes=len(data["ids"]) * (1 if head else 6),
        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        transformed_sha256=transformed.hexdigest(),
        sha256=sha(output),
    )
    freeze(output.with_suffix(".json"), cost)
    print(output.stem, cost, flush=True)
    return data


def cached(cache, name, run):
    path = cache / (name + ".npz")
    lock = path.with_suffix(".json")
    if not lock.exists():
        return run(path)
    if sha(path) != json.loads(lock.read_text())["sha256"]:
        raise ValueError(f"Changed feature cache {path}")
    return dict(np.load(path))


def calibrate(z, y, patient):
    oof = np.empty_like(z, dtype=float)
    for a, b in GroupKFold(4).split(z, groups=patient):
        for j in range(z.shape[1]):
            clf = LogisticRegression(max_iter=1000).fit(z[a, j : j + 1], y[a, j])
            oof[b, j] = clf.predict_proba(z[b, j : j + 1])[:, 1]
    full = [
        LogisticRegression(max_iter=1000).fit(x[:, None], t)
        for x, t in zip(z.T, y.T, strict=True)
    ]
    lock = dict(
        slope=[float(m.coef_[0, 0]) for m in full],
        offset=[float(m.intercept_[0]) for m in full],
        cut=threshold(y, oof).tolist(),
        oof_brier=((oof - y) ** 2).mean(axis=0).tolist(),
    )
    return lock, oof


def probability(cal, z):
    return expit(z * cal["slope"] + cal["offset"])


def route_input(p, margin_cut, energy):
    return np.c_[
        logit(np.clip(p, 1e-6, 1 - 1e-6)), abs(p - margin_cut), np.log(energy + 1e-8)
    ]


def ranking(p, energy, ids, cut, rule):
    keys = stable_keys(ids)
    x = route_input(p, cut, energy)
    return {
        key: np.lexsort((keys, -score))[: len(p) // 10]
        for key, score in dict(
            ridge=((x - rule["mean"]) / rule["scale"]) @ rule["coef"]
            + rule.get("intercept", 0),
            margin=-x[:, 1],
            energy=-energy,
            random=np.zeros(len(p)),
        ).items()
    }


def development(head, dev):
    heads = [
        LogisticRegression(C=0.01, max_iter=500).fit(head["resnet_H"], t)
        for t in head["y"].T
    ]
    fit = dict(
        coef=[m.coef_[0].tolist() for m in heads],
        intercept=[float(m.intercept_[0]) for m in heads],
    )
    score = heads_from_cache(fit)
    config = dict(head=fit, calibrations={}, selector=None, development={})
    for model in ("chex", "resnet"):
        configs, oof = {}, {}
        for arm in ARMS:
            raw = dev[f"{model}_{arm}"]
            configs[arm], oof[arm] = calibrate(
                raw if model == "chex" else score(raw), dev["y"], dev["patient"]
            )
        config["calibrations"][model] = configs
        y = dev["y"][:, 0]
        h, l = oof["H"][:, 0], oof["L"][:, 0]
        hhat, lhat = h >= configs["H"]["cut"][0], l >= configs["L"]["cut"][0]
        hb, lb = [configs[a]["oof_brier"][0] for a in "HL"]
        hfn, lfn = int((y & ~hhat).sum()), int((y & ~lhat).sum())
        config["development"][model] = dict(
            fn_H=hfn,
            fn_L=lfn,
            brier_H=hb,
            brier_L=lb,
            fp_H=int((~y & hhat).sum()),
            fp_L=int((~y & lhat).sum()),
        )
        if model == "chex" and hfn < lfn and hb <= lb:
            cut = configs["L"]["cut"][0]
            x = route_input(l, cut, dev["energy"])
            clf = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(
                x, (y - l) ** 2 - (y - h) ** 2
            )
            sc, reg = clf.steps[0][1], clf.steps[1][1]
            rule = dict(
                mean=sc.mean_.tolist(),
                scale=sc.scale_.tolist(),
                coef=reg.coef_.tolist(),
                intercept=float(reg.intercept_),
            )
            routes = ranking(l, dev["energy"], dev["ids"], cut, rule)

            def priority(key):
                d = lhat.copy()
                d[routes[key]] = hhat[routes[key]]
                return int((y & ~d).sum()), int((~y & d).sum()), key

            rule["strongest_simple"] = min(("margin", "energy", "random"), key=priority)
            config["selector"] = rule
    return config


def summarize(config, data):
    y, patient, ids = data["y"], data["patient"], data["ids"]
    score = heads_from_cache(config["head"])
    output, changes = {}, {}
    for model, cal in config["calibrations"].items():
        raw = {a: data[f"{model}_{a}"] for a in ARMS}
        if model == "resnet":
            raw = {a: score(v) for a, v in raw.items()}
        p = {a: probability(cal[a], raw[a]) for a in ARMS}
        fixed = {a: probability(cal["H"], raw[a]) for a in ARMS}
        row = dict(
            metrics={a: metrics(p=p[a], y=y, labels=LABELS) for a in ARMS},
            contrasts={},
            fixed_H={},
        )
        thresholds = {a: np.array(cal[a]["cut"]) for a in ARMS}
        for current, cuts, key in [
            (p, thresholds, "contrasts"),
            (fixed, {a: thresholds["H"] for a in ARMS}, "fixed_H"),
        ]:
            for new, ref in ("HL", "HS", "SL"):
                row[key][new + "_vs_" + ref] = {}
                for j, label in enumerate(LABELS):
                    a, b = current[ref][:, j], current[new][:, j]
                    ca, cb = cuts[ref][j], cuts[new][j]
                    row[key][new + "_vs_" + ref][label] = paired_decisions(
                        ids, patient, y[:, j], a >= ca, b >= cb, a, b, (ca, cb)
                    )
                    if key == "contrasts" and new + ref == "HL" and j == 0:
                        changes[model] = (
                            y[:, j] & (a < ca) & (b >= cb),
                            y[:, j] & (a >= ca) & (b < cb),
                        )
        if config["selector"] is not None:
            l, h = p["L"][:, 0], p["H"][:, 0]
            cut = thresholds["L"][0]
            ref, new = l >= cut, h >= thresholds["H"][0]
            routes = ranking(l, data["energy"], ids, cut, config["selector"])
            routes.update(never=np.array([], int), always=np.arange(len(y)))
            row["retrieval"] = {}
            decisions = {}
            for key, ix in routes.items():
                pred = ref.copy()
                pred[ix] = new[ix]
                decisions[key] = pred
                row["retrieval"][key] = paired_decisions(
                    ids, patient, y[:, 0], ref, pred
                ) | {
                    "retrieved": len(ix),
                    "retrieved_positive": int(y[ix, 0].sum()),
                    "modeled_passes": len(y) + len(ix),
                    "source_bytes": int(data["bytes"][ix].sum())
                    if "bytes" in data and key != "never"
                    else 0,
                }
            row["retrieval"]["direct_H"] = row["retrieval"]["always"] | {
                "modeled_passes": len(y)
            }
            simple = config["selector"]["strongest_simple"]
            row["ridge_vs_simple"] = paired_decisions(
                ids, patient, y[:, 0], decisions[simple], decisions["ridge"]
            )
        output[model] = row
    (a, b), (c, d) = changes.values()
    output["reader_overlap"] = dict(
        recovered_both=int((a & c).sum()),
        newly_missed_both=int((b & d).sum()),
        recovered_both_patients=len(set(patient[a & c])),
        newly_missed_both_patients=len(set(patient[b & d])),
    )
    return output


def box_mask(boxes):
    mask = np.zeros((224, 224), bool)
    for x, y, w, h in boxes:
        x0, y0 = np.floor(np.array([x, y]) * 224 / 1024).astype(int).clip(0, 224)
        x1, y1 = np.ceil(np.array([x + w, y + h]) * 224 / 1024).astype(int).clip(0, 224)
        mask[y0:y1, x0:x1] = True
    return mask


def translated_match(mask, excluded, residual):
    weight = np.minimum(
        distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] / 2, 1
    ).astype("f")
    y, x = np.nonzero(mask)
    if not len(y):
        return weight, None
    original = (weight * residual) ** 2
    target = np.sqrt(original.mean())
    options = []
    for dy in range(-208, 209, 16):
        for dx in range(-208, 209, 16):
            if (
                y.min() + dy < 0
                or y.max() + dy >= 224
                or x.min() + dx < 0
                or x.max() + dx >= 224
            ):
                continue
            if excluded[y + dy, x + dx].any():
                continue
            value = np.linalg.norm(weight[y, x] * residual[y + dy, x + dx]) / 224
            options.append((abs(value - target), dy, dx))
    if not options:
        return weight, None
    _, dy, dx = min(options)
    control = np.zeros_like(weight)
    control[y + dy, x + dx] = weight[y, x]
    return weight, control


def spatial(path, readers, config, out, size):
    file = pq.ParquetFile(path)
    attrs = json.loads(file.schema_arrow.metadata[b"huggingface"])
    names = attrs["info"]["features"]["bboxes"]["feature"]["label"]["names"]
    code = names.index("Atelectasis")
    keep = {
        r["image_id"]
        for r in file.read(columns=["image_id", "bboxes"]).to_pylist()
        if any(box["label"] == code for box in r["bboxes"] or [])
    }
    score = heads_from_cache(config["head"])
    xrv, resnet = readers
    records, unmatched = [], 0
    overlay = []
    started = time.monotonic()
    for rows, decoded in batches(path, keep, size, boxes=True):
        views, _ = transform(decoded)
        h, l = (views[a].numpy() for a in "HL")
        for row, hi, lo in zip(rows, h, l, strict=True):
            diff = hi - lo
            boxes = row["bboxes"]
            box = box_mask([b["bbox"] for b in boxes if b["label"] == code])
            forbidden = box_mask([b["bbox"] for b in boxes])
            a, b = translated_match(box, forbidden, diff)
            if b is None:
                unmatched += 1
                continue
            if len(overlay) < 4:
                # Keep the local quality-control image free of identifiers.
                panels = []
                for mask in (a, b):
                    rgb = np.repeat((hi * 255).astype("uint8")[..., None], 3, axis=-1)
                    rgb[..., 0] = np.maximum(rgb[..., 0], (mask * 220).astype("uint8"))
                    rgb[..., 1:] = (rgb[..., 1:] * (1 - 0.45 * mask[..., None])).astype(
                        "uint8"
                    )
                    panels.append(rgb)
                overlay.append(np.concatenate(panels, axis=1))
            patch = torch.from_numpy(np.stack([lo, lo + a * diff, lo + b * diff]))
            z = np.stack([xrv(patch)[:, 0], score(resnet(patch))[:, 0]], axis=1)
            records.append(
                (
                    row["patient_id"],
                    z[1] - z[0],
                    z[2] - z[0],
                    np.sqrt(np.mean((a * diff) ** 2)),
                    np.sqrt(np.mean((b * diff) ** 2)),
                )
            )
    group, near, elsewhere, energy_a, energy_b = zip(*records)
    save(
        out,
        patient=group,
        box=near,
        control=elsewhere,
        energy_box=energy_a,
        energy_control=energy_b,
        unmatched=unmatched,
    )
    Image.fromarray(np.concatenate(overlay)).save(out.with_suffix(".png"))
    freeze(
        out.with_suffix(".json"),
        dict(
            seconds=time.monotonic() - started,
            passes=6 * len(records),
            sha256=sha(out),
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("spatial", len(records), unmatched, flush=True)


def replay(cache, output):
    config = json.loads((cache / "lock.json").read_text())
    result = {
        "development": config["development"],
        "selector": config["selector"] is not None,
    }
    for key in ("reserved", "historical"):
        path = cache / (key + ".npz")
        if path.exists():
            if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Changed evaluation cache")
            result[key] = summarize(config, dict(np.load(path)))
    if (cache / "spatial.npz").exists():
        if (
            sha(cache / "spatial.npz")
            != json.loads((cache / "spatial.json").read_text())["sha256"]
        ):
            raise ValueError("Changed spatial audit cache")
        d = dict(np.load(cache / "spatial.npz"))
        dif = d["box"] - d["control"]
        mismatch = abs(d["energy_box"] - d["energy_control"])
        result["spatial"] = dict(
            n=len(dif),
            patients=len(set(d["patient"])),
            unmatched=int(d["unmatched"]),
            median_rms_mismatch=float(np.median(mismatch)),
            median_relative_mismatch=float(
                np.median(mismatch / np.maximum(d["energy_box"], 1e-12))
            ),
            models={
                m: dict(
                    box=float(d["box"][:, j].mean()),
                    control=float(d["control"][:, j].mean()),
                    delta=float(dif[:, j].mean()),
                    ci=interval(d["patient"], dif[:, j], np.ones(len(dif))),
                )
                for j, m in enumerate(("chex", "resnet"))
            },
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial")
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "stage", choices=["develop", "evaluate", "spatial", "historical", "replay"]
    )
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    cache = args.cache
    if args.stage == "replay":
        replay(cache, args.output)
        return
    cache.mkdir(parents=True, exist_ok=True)
    train, old, new = [
        args.root / n
        for n in (
            "train-00000-of-00032.parquet",
            "test-00000-of-00010.parquet",
            "reliability-v2/inputs/test-00001.parquet",
        )
    ]
    freeze(
        cache / "protocol.json",
        dict(
            train=SHARDS["train"],
            historical=SHARDS["test"],
            reserved=SECOND_SHA,
            chex=CHEX_SHA,
            head="ImageNet ResNet18, C=.01, fold <6",
            calibration="train fold >=6 GroupKFold4",
            primary="atelectasis H versus L, CheXpert only reader",
            grid=224,
            low=160,
            interpolation="bilinear antialias, align_corners=False",
            specificity=0.9,
            space="within NIH, exclude any previous patient and exact decoded duplicates",
            routing_gate="H fewer OOF misses and no higher OOF Brier",
            version=1,
        ),
    )
    if sha(train) != SHARDS["train"] or sha(old) != SHARDS["test"]:
        raise ValueError("Unexpected NIH parent shard")
    freeze(
        cache / "environment.json",
        dict(
            torch=torch.__version__,
            xrv=version("torchxrayvision"),
            reader_weight_sha256=sha(args.root / "resnet18-f37072fd.pth"),
            device="mps",
        ),
    )
    readers = load_readers(args.root, "mps")
    size = args.batch
    if args.stage == "develop":
        rows = metadata(train)
        fit, dev = [
            [r for r in rows if (r["fold"] < 6) == is_fit] for is_fit in (True, False)
        ]
        assert (len(fit), len(dev)) == (1696, 1008)
        assert not ({r["patient_id"] for r in fit} & {r["patient_id"] for r in dev})
        pilot, energy = transform(
            [np.arange(1024**2, dtype=np.uint8).reshape(1024, 1024)]
        )
        assert energy.shape == (1,) and pilot["H"].shape == (1, 224, 224)
        assert np.array_equal(
            soft(np.ones((1, 160, 160), dtype="f"), 0),
            np.ones((1, 160, 160), dtype="f"),
        )
        head = cached(
            cache,
            "head",
            lambda p: encode_split(
                train, {r["image_id"] for r in fit}, readers, p, size, head=True
            ),
        )
        dev = cached(
            cache,
            "dev",
            lambda p: encode_split(
                train, {r["image_id"] for r in dev}, readers, p, size
            ),
        )
        config = development(head, dev)
        freeze(cache / "lock.json", config)
        print(
            config["development"],
            "selector",
            config["selector"] is not None,
            flush=True,
        )
        return
    config = json.loads((cache / "lock.json").read_text())
    if args.stage == "spatial":
        if not (cache / "spatial.json").exists():
            spatial(old, readers, config, cache / "spatial.npz", size)
    elif args.stage == "historical":
        cached(
            cache,
            "historical",
            lambda p: encode_split(
                old, {r["image_id"] for r in metadata(old)}, readers, p, size
            ),
        )
    else:
        if sha(new) != SECOND_SHA:
            raise ValueError("Reserved NIH shard hash mismatch")
        previous = metadata(train) + metadata(old)
        seen_ids = {r["image_id"] for r in previous}
        seen_patients = {r["patient_id"] for r in previous}
        rows = metadata(new)
        keep = {
            r["image_id"]
            for r in rows
            if r["image_id"] not in seen_ids and r["patient_id"] not in seen_patients
        }
        freeze(
            cache / "reserved_cohort.json",
            dict(
                total=len(rows),
                eligible_before_content_dedup=len(keep),
                excluded_id=sum(r["image_id"] in seen_ids for r in rows),
                excluded_patient=sum(r["patient_id"] in seen_patients for r in rows),
            ),
        )
        data = cached(
            cache,
            "reserved",
            lambda p: encode_split(
                new, keep, readers, p, size, seen=old_pixels([train, old])
            ),
        )
        assert not seen_patients.intersection(
            data["patient"]
        ) and not seen_ids.intersection(data["ids"])
    replay(cache, args.output)


if __name__ == "__main__":
    main()
