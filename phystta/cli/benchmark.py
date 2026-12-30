"""Run paired, held-out technical-shift experiments on CPU."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit, xlogy
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from phystta.data.split import patient_level_split
from phystta.intervention.eraser import BiasSubspaceFitter, LinearSubspaceEraser, MatrixProjectionEraser, TaskPreservingEraser
from phystta.metrics import brier_score, expected_calibration_error, reliability_curve
from phystta.metrics.risk import risk_coverage_curve
from phystta.monitoring.shift_monitor import ShiftMonitor, detection_delay
from phystta.shifts import GlareShift, MotionBlurShift
from phystta.utils.bootstrap import sample_cluster_bootstrap_indices_from_index
from phystta.utils.io import metric_report_json, repo_fingerprint, sha256_file, write_reprovenance_bundle, write_yaml

from .cpu_demo import features, phantoms
from .radiograph_benchmark import image_features
from .workbench import render_workbench, workbench_template

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
FIT_LEVEL = 0.5
METHODS = {
    "source": "Frozen source",
    "projection": "Soft task-preserving",
    "unprotected": "Unprotected projection",
    "random": "Matched random",
    "leace": "LEACE",
    "entropy": "MEMO (linear head)",
}
SHIFTS = {
    "motion_blur": (MotionBlurShift(), "Horizontal blur",
                    "Horizontal box convolution with zero padding. Kernel length is in input pixels."),
    "glare": (GlareShift(), "Veiling glare",
              "Mixes the image with a Gaussian low-pass copy. Sigma is in input pixels."),
}
ARCHIVE_MD5 = "28209eda62fecd6e6a2d98b1501bb15f"
REFERENCE_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
ARCHIVE_DOI = "https://doi.org/10.5281/zenodo.10519652"


@dataclass
class Cohort:
    images: torch.Tensor
    labels: np.ndarray
    groups: np.ndarray
    ids: np.ndarray

    def take(self, rows):
        return Cohort(self.images[rows], self.labels[rows], self.groups[rows], self.ids[rows])


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_cohorts(profile, seed, archive):
    if profile == "cpu":
        rng = np.random.default_rng(seed)
        images, labels = phantoms(rng, 360)
        # The second view retains the same simulated subject signal and label.
        views = (images + torch.from_numpy(rng.normal(0, 0.022, images.shape)).float()).clamp(0, 1)
        all_cases = Cohort(torch.cat((images, views)), np.tile(labels, 2), np.tile(np.arange(len(labels)), 2),
                           np.arange(2 * len(labels)))
        index = pd.DataFrame({"patient_id": np.arange(len(labels)), "label": labels})
        split = patient_level_split(index, ["label"], seed, 0.6, 0.2, 0.2)
        cohorts = {name: all_cases.take(np.flatnonzero(np.isin(all_cases.groups, np.asarray(ids, dtype=int))))
                   for name, ids in split.items()}
        metadata = {"name": "Stripe phantoms", "evidence": "CPU engineering verification",
                    "task": "Vertical stripe", "unit": "simulated patient",
                    "identity": digest(all_cases.images.numpy(), all_cases.labels),
                    "limitations": ["Generated stripe phantoms with two views per simulated patient.",
                                    "The prediction target has no pathological meaning."]}
        return cohorts, metadata, features

    if archive is None or not archive.is_file():
        raise ValueError("Provide the official 28-pixel PneumoniaMNIST archive with --archive.")
    if hashlib.md5(archive.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("PneumoniaMNIST archive checksum failed. Obtain the 28-pixel file from Zenodo 10519652.")
    removed, raw_counts, all_seen, raw = {}, {}, {}, {}
    with np.load(archive, allow_pickle=False) as data:
        for name in ("train", "val", "test"):
            images = data[name + "_images"]
            labels = data[name + "_labels"].reshape(-1)
            if images.ndim != 3 or images.shape[1:] != (28, 28) or len(images) != len(labels):
                raise ValueError(f"Invalid image or label shape in PneumoniaMNIST {name}")
            if not np.isin(labels, (0, 1)).all():
                raise ValueError(f"Invalid label in PneumoniaMNIST {name}")
            hashes = [digest(image) for image in images]
            raw[name] = (images, labels, hashes)
            raw_counts[name] = len(labels)
            for hash_id, label in zip(hashes, labels):
                if all_seen.setdefault(hash_id, label) != label:
                    raise ValueError("Exact pixel duplicate has inconsistent labels")

    cohorts, used = {}, set()
    # Keep the official test partition intact except for repeated pixels. Reserve
    # training images before selecting previously unseen validation images.
    for name in ("test", "train", "val"):
        images, labels, hashes = raw[name]
        keep = []
        for i, hash_id in enumerate(hashes):
            if hash_id not in used:
                used.add(hash_id)
                keep.append(i)
        removed[name] = len(images) - len(keep)
        ids = np.asarray(hashes)[keep]
        cohorts[name] = Cohort(torch.from_numpy(images[keep, None].astype(np.float32) / 255),
                               labels[keep], ids, np.asarray(keep))
    metadata = {"name": "PneumoniaMNIST", "evidence": "Bounded real-data evaluation",
                "task": "Pneumonia", "unit": "unique image", "identity": sha256_file(archive),
                "source": ARCHIVE_DOI, "license": "CC BY 4.0",
                "attribution": "MedMNIST+ (Yang et al.), derived from pediatric radiographs by Kermany et al. "
                               "Shifted panels apply a simulated image transform.",
                "raw_split_counts": raw_counts, "exact_duplicates_removed": removed,
                "limitations": ["The archive omits patient and site IDs. Patient overlap and subgroup effects "
                                "cannot be audited. Intervals resample paired unique images.",
                                "This single pediatric archive has 28 × 28 processed images and a binary label.",
                                "The source head was trained from scratch. No pretrained weights were used."]}
    return cohorts, metadata, lambda x: image_features(x.numpy()).astype(np.float64)


def shifted_images(images, family, level):
    if level == 0:
        return images
    shift = SHIFTS[family][0]
    return torch.stack([shift.apply(image, level) for image in images])


def fit_source(train, val, encoder, seed):
    train_z, val_z = encoder(train.images), encoder(val.images)
    models = [LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(train_z, train.labels)
              for c in (0.1, 1.0, 10.0)]
    scores = [brier_score(model.predict_proba(val_z)[:, 1], val.labels) for model in models]
    return models[int(np.argmin(scores))], dict(zip((0.1, 1.0, 10.0), scores))


def fit_edits(clean, shifted, weight, seed, strength):
    fitter = BiasSubspaceFitter(seed)
    direction, _ = fitter.fit_svd(clean, shifted, k=1)
    feature_dtype = torch.as_tensor(clean).dtype
    mean = torch.as_tensor(clean.mean(axis=0), dtype=feature_dtype)
    raw = LinearSubspaceEraser(torch.as_tensor(direction, dtype=feature_dtype))
    task_basis = torch.as_tensor(weight.T, dtype=feature_dtype)
    soft = TaskPreservingEraser(raw, task_basis, mode="head_subspace_soft",
                                preserve_strength=strength)
    random_basis = torch.as_tensor(np.random.default_rng(seed).normal(size=direction.shape), dtype=feature_dtype)
    random_raw = LinearSubspaceEraser(random_basis)
    random = TaskPreservingEraser(random_raw, task_basis, mode="head_subspace_soft",
                                  preserve_strength=strength)
    projection, meta = fitter.fit_leace(clean, shifted, np.full(len(shifted), FIT_LEVEL))
    leace = MatrixProjectionEraser(torch.as_tensor(projection, dtype=feature_dtype), meta=meta)
    edits = {"source": lambda x: x, "projection": lambda x: soft(x - mean) + mean,
             "unprotected": lambda x: raw(x - mean) + mean,
             "random": lambda x: random(x - mean) + mean, "leace": leace}
    return {key: lambda x, edit=edit: edit(torch.as_tensor(x, dtype=mean.dtype)).numpy()
            for key, edit in edits.items()}


def view_features(images, encoder):
    # Explicit one-pixel, edge-replicated translations. The ensemble is a fixed
    # image-sensitivity experiment and the view set used by the adaptation control.
    padded = torch.nn.functional.pad(images, (1, 1, 1, 1), mode="replicate")
    height, width = images.shape[-2:]
    return np.stack([encoder(padded[:, :, y:y + height, x:x + width])
                     for y, x in ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2))], axis=1)


def memo_view_probabilities(views, weight, bias, lr=0.05):
    # Analytic gradient of Bernoulli marginal entropy. One independent SGD step
    # per image, then predict on the original view using its adapted linear head.
    views = np.asarray(views, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    p = expit(views @ weight + bias)
    # Float32 rounds 1 - 1e-12 back to 1, making the entropy slope infinite.
    marginal = p.mean(axis=1).clip(1e-12, 1 - 1e-12)
    slope = np.log1p(-marginal) - np.log(marginal)
    logistic_gradient = p * (1 - p)
    grad_w = (logistic_gradient[..., None] * views).mean(axis=1) * slope[:, None]
    grad_b = logistic_gradient.mean(axis=1) * slope
    return expit(np.einsum("nvd,nd->nv", views, weight - lr * grad_w) + (bias - lr * grad_b)[:, None])


def auc(labels, probabilities):
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    return float((rankdata(probabilities)[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_stats(y, p, reference, resamples):
    brier = (p - y) ** 2
    delta_brier = brier - (reference - y) ** 2
    point = np.array([auc(y, p), brier.mean(), auc(y, p) - auc(y, reference), delta_brier.mean()])
    replicates = []
    for idx in resamples:
        sampled_auc = auc(y[idx], p[idx])
        replicates.append([sampled_auc, brier[idx].mean(),
                           sampled_auc - auc(y[idx], reference[idx]), delta_brier[idx].mean()])
    replicates = np.asarray(replicates)
    result = {}
    for i, name in enumerate(("auroc", "brier", "delta_auroc", "delta_brier")):
        valid = replicates[:, i][np.isfinite(replicates[:, i])]
        interval = np.quantile(valid, (.025, .975)).tolist() if len(valid) else [None, None]
        result[name] = {"value": float(point[i]), "ci95": interval, "valid_resamples": int(len(valid))}
    return result


def curves(p, y, sensitivity):
    calibration = reliability_curve(p, y, 10)
    risk = risk_coverage_curve((p >= .5) != y, np.maximum(p, 1 - p), points=25)
    counts, edges = np.histogram(sensitivity, bins=np.linspace(0, 0.5, 21))
    return {
        "calibration": {key: value.tolist() for key, value in calibration.items()},
        "risk": {key: value.tolist() for key, value in risk.items()},
        "view_sensitivity": {"count": counts.tolist(), "edges": edges.tolist()},
        "predictive_entropy_mean": float(-(xlogy(p, p) + xlogy(1 - p, 1 - p)).mean()),
    }


def png_data(image):
    buffer = io.BytesIO()
    pixels = np.rint(image[0].numpy().clip(0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def example_rows(test, predictions, rows, include):
    """Retain the fixed examples and a bounded sample of errors and flips."""
    if not include:
        return []
    selected = dict.fromkeys(np.linspace(0, len(test.labels) - 1, 6, dtype=int).tolist())
    clean = {row["method"]: predictions[row["key"]] for row in rows if row["level"] == 0}
    for row in rows:
        scores = predictions[row["key"]]
        predicted = scores >= 0.5
        wrong = predicted != test.labels
        flipped = predicted != (clean[row["method"]] >= 0.5)
        for mask in (wrong, flipped):
            candidates = np.flatnonzero(mask)
            if len(candidates):
                index = candidates[np.argmax(np.abs(scores[candidates] - 0.5))]
                selected[int(index)] = None
    return list(selected)


def reference_images(archive, test, indices):
    if hashlib.md5(archive.read_bytes()).hexdigest() != REFERENCE_MD5:
        raise ValueError("Expected the official 224-pixel PneumoniaMNIST archive.")
    with np.load(archive, allow_pickle=False) as data:
        pixels = data["test_images"]
        labels = data["test_labels"].reshape(-1)
        if pixels.shape != (624, 224, 224) or not np.array_equal(labels[test.ids], test.labels):
            raise ValueError("Reference split does not match the model inputs.")
        return [png_data(torch.from_numpy(pixels[test.ids[i]][None].astype(np.float32) / 255)) for i in indices]


def evaluated_scenarios(cohorts, encoder, model, config):
    train, val, test = (cohorts[name] for name in ("train", "val", "test"))
    if len(train.labels) > config["max_probe_training_images"]:
        probe_rng = np.random.default_rng(config["seed"])
        train = train.take(np.sort(probe_rng.choice(len(train.labels), config["max_probe_training_images"], replace=False)))
    train_clean, val_clean, test_clean = (encoder(split.images) for split in (train, val, test))
    source_clean = model.predict_proba(test_clean)[:, 1]
    weight, bias = model.coef_[0], float(model.intercept_[0])
    predictions, representations, rows = {}, {}, []
    clusters = np.unique(test.groups)
    group_index = {str(group): np.flatnonzero(test.groups == group) for group in clusters}
    rng = np.random.default_rng(config["seed"])
    resamples = [sample_cluster_bootstrap_indices_from_index(clusters, group_index, rng)
                 for _ in range(config["resamples"])]

    for family in config["shifts"]:
        print(f"Evaluating {SHIFTS[family][1]}", flush=True)
        val_shift = encoder(shifted_images(val.images, family, FIT_LEVEL))
        train_shift = encoder(shifted_images(train.images, family, FIT_LEVEL))
        edits = fit_edits(val_clean, val_shift, model.coef_, config["seed"], config["preserve_strength"])
        nuisance_train = np.repeat([0, 1], len(train.labels))
        probes = {}
        for key, edit in edits.items():
            x = np.concatenate((edit(train_clean), edit(train_shift)))
            linear = LogisticRegression(max_iter=2000, random_state=config["seed"]).fit(x, nuisance_train)
            nonlinear = SVC(kernel="rbf").fit(x, nuisance_train)
            probes[key] = (linear.decision_function, nonlinear.decision_function)

        for level in LEVELS:
            shifted = shifted_images(test.images, family, level)
            views = view_features(shifted, encoder)
            features_now = views[:, 0, :]
            p_source = expit(features_now @ weight + bias) if level else source_clean
            params = SHIFTS[family][0].physical_params(level) if level else {}
            if family == "motion_blur" and level:
                length = int(round(params["motion_kernel_px"]))
                params["applied_kernel_px"] = length if length % 2 else length + 1
            key_base = f"{family}_{int(level * 100):03d}"
            for method in METHODS:
                edit = edits["source" if method == "entropy" else method]
                shape = views.shape
                edited = edit(views.reshape(-1, shape[-1])).reshape(shape)
                z = edited[:, 0, :]
                p_views = expit(edited @ weight + bias)
                if method == "entropy":
                    # Score the original and each alternate view under the same fitted per-image head.
                    p_views = memo_view_probabilities(views, weight, bias)
                p = p_source if method == "source" else p_views[:, 0]
                sensitivity = p_views.std(axis=1)
                nuisance_auc = None
                if level > 0 and method != "entropy":
                    x = np.concatenate((edit(test_clean), z))
                    y = np.repeat([0, 1], len(z))
                    nuisance_auc = {kind: float(roc_auc_score(y, probe(x)))
                                    for kind, probe in zip(("linear", "rbf"), probes[method])}
                stats = paired_stats(test.labels, p, p_source, resamples)
                key = f"{key_base}_{method}"
                predictions[key] = p
                if method != "entropy":
                    representations[key] = z.astype(np.float32)
                rows.append({
                    "key": key, "scenario": key_base, "shift": family, "level": level, "method": method,
                    "parameters": {key: val for key, val in params.items() if isinstance(val, (int, float, str, bool))},
                    "metrics": stats, "ece": expected_calibration_error(p, test.labels, n_bins=10),
                    "task_accuracy": float(((p >= .5) == test.labels).mean()),
                    "clean_shift_delta_brier": float(((p - test.labels) ** 2 - (source_clean - test.labels) ** 2).mean()),
                    "distortion_rms": float(np.sqrt(np.mean((z - features_now) ** 2))),
                    "nuisance": nuisance_auc, "support": {"rows": len(p), "positives": int(test.labels.sum()),
                                                         "clusters": len(clusters)},
                    "representation_key": f"{key_base}_source" if method == "entropy" else key,
                    **curves(p, test.labels, sensitivity),
                })
    return rows, predictions, representations


def controlled_monitor(seed):
    rng = np.random.default_rng(seed)
    monitor = ShiftMonitor(alert_quantile=0.95, min_consecutive_alerts=2)
    monitor.calibrate({"score": rng.normal(size=2000).tolist()})
    results = []
    for offset in (0.0, 1.0, 2.0, 3.0):
        false_alerts, detected, delays = 0, 0, []
        for scores in rng.normal(size=(200, 80)):
            scores[40:] += offset
            monitor.reset()
            events = [monitor.update("score", score, i) for i, score in enumerate(scores)]
            false_alerts += sum(event.alert for event in (events[:40] if offset else events))
            delay = detection_delay(events, 40)
            detected += int(delay >= 0)
            if delay >= 0:
                delays.append(delay)
        results.append({"mean_offset_sd": offset, "streams": 200, "change_step": 40 if offset else None,
                        "null_windows": 8000 if offset else 16000, "false_alert_windows": false_alerts,
                        "post_change_alert_streams": detected if offset else None,
                        "median_detection_delay_windows": float(np.median(delays)) if offset and delays else None})
    return {"protocol": "Independent Gaussian scalar windows with a step change at window 40.",
            "calibration": monitor.calibration(), "results": results}


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    config = {"profile": args.profile, "seed": args.seed, "preserve_strength": args.preserve_strength,
              "shifts": args.shift or list(SHIFTS), "levels": list(LEVELS), "development_fit_level": FIT_LEVEL,
              "resamples": args.resamples, "confidence_bins": 10, "threshold": 0.5,
              "memo_learning_rate": 0.05, "projection_basis_rank": 1, "max_probe_training_images": 768, "include_examples": args.include_examples}
    if args.evidence_dir:
        reports = {key: args.evidence_dir / f"{key}.json" for key in ("nih_paired", "vindr_v4_v5", "frozen_lora")}
        config["external_report_hashes"] = {key: sha256_file(path) for key, path in reports.items()}
    if args.reference_archive:
        config["reference_sha256"] = sha256_file(args.reference_archive)
    print("Validating source, labels and cohort splits", flush=True)
    cohorts, dataset, encoder = load_cohorts(args.profile, args.seed, args.archive)
    cohort_summary = {}
    for name, cohort in cohorts.items():
        cohort_summary[name] = {"rows": len(cohort.labels), "positives": int(cohort.labels.sum()),
                                "clusters": len(np.unique(cohort.groups)),
                                "fingerprint": digest(cohort.images.numpy(), cohort.labels, cohort.groups, cohort.ids)}
    test = cohorts["test"]
    print("Fitting source head and selecting regularization on validation", flush=True)
    model, val_scores = fit_source(cohorts["train"], cohorts["val"], encoder, args.seed)
    model_name = ("Profile dispersion logistic regression" if args.profile == "cpu"
                  else "2 × 2 pooled-pixel logistic regression")
    config["source_model"] = {"name": model_name, "C": model.C, "validation_brier": val_scores}
    rows, predictions, representations = evaluated_scenarios(cohorts, encoder, model, config)
    case_rows = example_rows(test, predictions, rows, args.profile == "cpu" or args.include_examples)
    images = {}
    for row in rows:
        row["example_predictions"] = predictions[row["key"]][case_rows].tolist()
        if case_rows and row["scenario"] not in images:
            shifted = shifted_images(test.images[case_rows], row["shift"], row["level"])
            images[row["scenario"]] = [png_data(image) for image in shifted]
    if args.reference_archive:
        dataset["reference_sha256"] = sha256_file(args.reference_archive)
        images["reference_224"] = reference_images(args.reference_archive, test, case_rows)
    code = repo_fingerprint()
    template = workbench_template()
    code["workbench_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    code["dependency_versions"] = package_versions()
    protocol = {"dataset": dataset["identity"], "unit": dataset["unit"], "task": dataset["task"],
                "cohorts": {name: details["fingerprint"] for name, details in cohort_summary.items()},
                "model": model_name, "shifts": config["shifts"], "levels": config["levels"],
                "protocol_version": 1, "resamples": config["resamples"],
                "threshold": config["threshold"], "confidence_bins": config["confidence_bins"],
                "resample_method": "paired percentile bootstrap"}
    run_id = f"{args.profile}-{canonical_hash((protocol, config, code['code_sha256'], code['dependency_versions']))[:12]}"
    experiment = {"schema": 1, "id": run_id, "compatibility": canonical_hash(protocol),
                  "dataset": dataset, "cohorts": cohort_summary, "config": config,
                  "preprocessing": "Grayscale [0, 1] with image-space shifts before feature extraction.",
                  "source_weights_sha256": digest(model.coef_, model.intercept_),
                  "code": {key: value for key, value in code.items() if key != "repo_root"},
                  "methods": METHODS, "shifts": {key: {"name": SHIFTS[key][1], "description": SHIFTS[key][2]}
                                               for key in config["shifts"]},
                  "cases": [int(test.ids[i]) for i in case_rows], "case_labels": test.labels[case_rows].tolist(),
                  "images": images, "rows": rows,
                  "monitor": controlled_monitor(args.seed) if args.profile == "cpu" else None}
    if args.evidence_dir:
        experiment["external_reports"] = {key: json.loads(path.read_text()) for key, path in reports.items()}
    print("Writing attributable results and workbench", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    write_result(args.out, experiment, predictions, representations, test, model, template, args.archive, protocol, args.reference_archive)
    print(f"{run_id}  {args.out / 'index.html'}", flush=True)


def package_versions():
    from importlib.metadata import version

    return {name: version(name) for name in ("concept-erasure", "numpy", "scipy", "torch", "scikit-learn")}


def write_result(out, experiment, predictions, representations, test, model, template, archive, protocol, reference_archive=None):
    from .benchmark_report import write_report

    arrays = {"case_ids": test.ids, "group_ids": test.groups, "labels": test.labels}
    np.savez_compressed(out / "predictions.npz", **arrays, **predictions)
    np.savez_compressed(out / "representations.npz", case_ids=test.ids, **representations)
    np.savez(out / "source_head.npz", weights=model.coef_, intercept=model.intercept_)
    write_yaml(out / "resolved_runtime_config.yaml", experiment["config"])
    assets = write_report(out, experiment)
    declared = ["resolved_runtime_config.yaml", "predictions.npz", "representations.npz", "source_head.npz", *assets]
    experiment["artifacts"] = declared + ["artifact_manifest.json", "code_fingerprint.json", "input_artifact_hashes.json"]
    payload = metric_report_json(experiment)
    (out / "experiment.json").write_text(payload + "\n", encoding="utf-8")
    (out / "index.html").write_text(render_workbench(payload, template=template), encoding="utf-8")

    manifest = {"run_id": experiment["id"], "compatibility": experiment["compatibility"],
                "resolved_config_dump": experiment["config"], "dataset": experiment["dataset"],
                "cohorts": experiment["cohorts"], "model_revision": experiment["source_weights_sha256"],
                "preprocess_signature": experiment["preprocessing"], "shift_families": list(experiment["shifts"]),
                "pair_mode": "same image before and after controlled transformation", "protocol": protocol,
                "figure_outputs": [name for name in assets if name.endswith(".pdf")],
                "outputs": {name: sha256_file(out / name) for name in [*declared, "experiment.json", "index.html"]}}
    inputs = {"dataset": archive}
    if reference_archive:
        inputs["reference"] = reference_archive
    write_reprovenance_bundle(out, artifact_manifest=manifest, input_artifact_paths=inputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("cpu", "pneumoniamnist"))
    parser.add_argument("--out", "--out_dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Official 28×28 PneumoniaMNIST NPZ")
    parser.add_argument("--evidence-dir", type=Path, help="Directory of aggregate NIH and VinDr-CXR reports")
    parser.add_argument("--reference-archive", type=Path, help="Official 224×224 PneumoniaMNIST NPZ for display")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--shift", choices=SHIFTS, action="append")
    parser.add_argument("--preserve-strength", type=float, default=0.75)
    parser.add_argument("--resamples", type=int, default=300)
    parser.add_argument("--include-examples", action="store_true", help="Export attributed examples, including errors and threshold crossings")
    args = parser.parse_args(argv)
    if args.reference_archive and (args.profile != "pneumoniamnist" or not args.include_examples):
        parser.error("--reference-archive requires --profile pneumoniamnist --include-examples")
    if args.seed < 0 or args.resamples < 20 or not 0 <= args.preserve_strength <= 1:
        parser.error("Seed must be nonnegative, resamples at least 20, and preserve strength in [0, 1].")
    if args.archive is not None and args.profile != "pneumoniamnist":
        parser.error("--archive applies to the pneumoniamnist profile")
    if args.shift and len(set(args.shift)) != len(args.shift):
        parser.error("Each shift family can be selected once")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            run(args)
    except (ValueError, FileExistsError) as exc:
        print(f"Benchmark: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    main()
