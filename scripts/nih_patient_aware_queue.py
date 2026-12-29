"""Compare frozen NIH image ranking with one-image-per-patient review allocation."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

CAPACITY = 60
BOOTSTRAPS = 4000
SEED = 42
PNEUMOTHORAX_COLUMN = 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def read_reference(path: Path) -> dict[str, tuple[int, int]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {norm(name): name for name in (reader.fieldnames or [])}
        image_col = next(
            (columns[k] for k in ("imageindex", "imageid") if k in columns), None
        )
        patient_col = columns.get("patientid")
        label_col = columns.get("pneumothorax")
        set_col = columns.get("setid")
        if image_col is None or patient_col is None or label_col is None:
            raise ValueError(
                "Missing image, patient, or Pneumothorax annotation column"
            )
        result: dict[str, tuple[int, int]] = {}
        for row in reader:
            if set_col and row[set_col].strip().lower() != "test":
                continue
            image_id = re.sub(r"(?i)\.png$", "", row[image_col].strip())
            if not re.fullmatch(r"\d{8}_\d{3}", image_id):
                raise ValueError("Unexpected NIH image identifier format")
            patient = int(row[patient_col])
            if int(image_id[:8]) != patient:
                raise ValueError("NIH patient and image identifiers disagree")
            label = row[label_col].strip().upper()
            if label not in {"YES", "NO"}:
                continue
            if image_id in result:
                raise ValueError("Duplicate NIH adjudication row")
            result[image_id] = (patient, int(label == "YES"))
    return result


def load_shards(
    root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(root.glob("test-*.npz"))
    if not paths:
        raise ValueError("No frozen test shards found")
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ids", "patient", "y", "resnet_H", "chex_H")
    }
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for key in parts:
                if key not in data:
                    raise ValueError(f"Missing frozen array: {key}")
                parts[key].append(data[key])
    values = {key: np.concatenate(chunks, axis=0) for key, chunks in parts.items()}
    order = np.argsort(values["ids"], kind="stable")
    values = {key: value[order] for key, value in values.items()}
    if len(set(values["ids"].tolist())) != len(values["ids"]):
        raise ValueError("Duplicate image across shards")
    return (
        values["ids"],
        values["patient"].astype(np.int64),
        values["y"],
        values["resnet_H"],
        values["chex_H"],
    )


def stable_order(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def selected_multiplicity(
    weights: np.ndarray, order: np.ndarray, capacity: int
) -> np.ndarray:
    ranked = weights[:, order]
    prior = np.cumsum(ranked, axis=1) - ranked
    chosen = np.clip(capacity - prior, 0, ranked)
    selected = np.zeros_like(chosen)
    selected[:, order] = chosen
    return selected


def bootstrap_delta(
    y: np.ndarray,
    patient: np.ndarray,
    score: np.ndarray,
    best_image: np.ndarray,
    capacity: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique, group = np.unique(patient, return_inverse=True)
    n_patients = len(unique)
    rng = np.random.default_rng(SEED)
    multiplicity = rng.multinomial(
        n_patients, np.full(n_patients, 1 / n_patients), size=BOOTSTRAPS
    )

    ordinary_order = stable_order(score)
    ordinary_weights = multiplicity[:, group]
    ordinary_selected = selected_multiplicity(
        ordinary_weights, ordinary_order, capacity
    )
    ordinary_images = (ordinary_selected @ y.astype(np.int64)).astype(np.int64)
    any_positive = np.zeros((BOOTSTRAPS, n_patients), dtype=bool)
    for g in range(n_patients):
        rows = group == g
        any_positive[:, g] = np.any(
            (ordinary_selected[:, rows] > 0) & y[rows][None, :].astype(bool), axis=1
        )
    ordinary_patients = (any_positive * multiplicity).sum(axis=1).astype(np.int64)

    best_y = y[best_image].astype(np.int64)
    best_score = score[best_image]
    patient_order = stable_order(best_score)
    patient_selected = selected_multiplicity(multiplicity, patient_order, capacity)
    patient_found = (patient_selected @ best_y).astype(np.int64)
    if not (np.all(ordinary_images <= capacity) and np.all(patient_found <= capacity)):
        raise ValueError("Bootstrap queue exceeded fixed capacity")
    return patient_found - ordinary_patients, patient_found - ordinary_images


def run(args: argparse.Namespace) -> dict:
    ids, cached_patient, _cached_report_labels, resnet, chex = load_shards(
        args.data_dir
    )
    reference = read_reference(args.annotations_gz)
    missing = [image_id for image_id in ids if image_id not in reference]
    if missing:
        raise ValueError("Some frozen cohort images lack a binary expert annotation")
    ref_patient = np.asarray(
        [reference[image_id][0] for image_id in ids], dtype=np.int64
    )
    y = np.asarray([reference[image_id][1] for image_id in ids], dtype=np.int64)
    if not np.array_equal(cached_patient, ref_patient):
        raise ValueError("Frozen patient groups disagree with NIH reference")
    head = json.loads(args.head_json.read_text())
    model = json.loads(args.two_score_json.read_text())
    head_coef = np.asarray(head["coef"], dtype=np.float64)
    head_intercept = np.asarray(head["intercept"], dtype=np.float64)
    if head_coef.ndim != 2 or head_coef.shape[1] != resnet.shape[1]:
        raise ValueError("Frozen ResNet head shape does not match cached features")
    projected = resnet.astype(np.float64) @ head_coef.T + head_intercept
    x = np.column_stack(
        (chex[:, PNEUMOTHORAX_COLUMN], projected[:, PNEUMOTHORAX_COLUMN])
    )
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    score = ((x - mean) / scale) @ coef + float(model["intercept"])
    if not np.isfinite(score).all():
        raise ValueError("Non-finite frozen two-score prediction")

    unique = np.unique(cached_patient)
    best_image = np.empty(len(unique), dtype=np.int64)
    for i, patient_id in enumerate(unique):
        rows = np.flatnonzero(cached_patient == patient_id)
        best_image[i] = rows[np.argmax(score[rows])]
    if len(y) <= CAPACITY or len(unique) <= CAPACITY:
        raise ValueError("The cohort must exceed the fixed review capacity")
    ordinary_order = stable_order(score)
    ordinary_selected = ordinary_order[:CAPACITY]
    patient_order = stable_order(score[best_image])
    patient_selected = best_image[patient_order[:CAPACITY]]
    ordinary_positive_images = int(y[ordinary_selected].sum())
    ordinary_positive_patients = len(
        np.unique(cached_patient[ordinary_selected][y[ordinary_selected] == 1])
    )
    patient_positive_images = int(y[patient_selected].sum())
    patient_positive_patients = len(
        np.unique(cached_patient[patient_selected][y[patient_selected] == 1])
    )
    if patient_positive_images != patient_positive_patients:
        raise ValueError(
            "Patient-aware queue selected more than one positive image per patient"
        )
    patient_delta, image_delta = bootstrap_delta(
        y, cached_patient, score, best_image, CAPACITY
    )
    return {
        "scope": "exploratory queue-allocation analysis on the previously inspected NIH panel; frozen two-score model; no refit",
        "cohort": {
            "images": int(len(y)),
            "patients": int(len(unique)),
            "positive_images": int(y.sum()),
            "positive_patients": int(len(np.unique(cached_patient[y == 1]))),
        },
        "capacity": CAPACITY,
        "ordinary_image_queue": {
            "positive_images": ordinary_positive_images,
            "positive_patients": int(ordinary_positive_patients),
        },
        "patient_aware_queue": {
            "positive_images": patient_positive_images,
            "positive_patients": int(patient_positive_patients),
            "rule": "rank patients by their highest-scored image; select one image per selected patient",
        },
        "patient_bootstrap": {
            "draws": BOOTSTRAPS,
            "seed": SEED,
            "patient_aware_minus_ordinary_positive_patients_ci95": np.quantile(
                patient_delta, [0.025, 0.975]
            ).tolist(),
            "patient_aware_minus_ordinary_positive_images_ci95": np.quantile(
                image_delta, [0.025, 0.975]
            ).tolist(),
        },
        "input_sha256": {
            "annotations": sha256(args.annotations_gz),
            "resnet_head": sha256(args.head_json),
            "two_score": sha256(args.two_score_json),
            "shards": {
                p.name: sha256(p) for p in sorted(args.data_dir.glob("test-*.npz"))
            },
        },
        "patient_or_image_rows_written": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--annotations-gz", type=Path, required=True)
    parser.add_argument("--head-json", type=Path, required=True)
    parser.add_argument("--two-score-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "cohort": result["cohort"],
                "capacity": result["capacity"],
                "ordinary": result["ordinary_image_queue"],
                "patient_aware": result["patient_aware_queue"],
                "patient_bootstrap": result["patient_bootstrap"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
