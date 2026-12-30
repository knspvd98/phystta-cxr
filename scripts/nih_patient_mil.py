"""Patient-grouped MIL objective for fixed-capacity pneumothorax review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def scale_fit(x: np.ndarray, weights: np.ndarray | None = None):
    if weights is None:
        mean = x.mean(axis=0)
        var = x.var(axis=0)
    else:
        weights = weights / weights.sum()
        mean = weights @ x
        var = weights @ ((x - mean) ** 2)
    scale = np.sqrt(var)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def logistic_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None):
    """L2 logistic regression with C=1 and an unpenalized intercept."""
    x = np.column_stack([x, np.ones(len(x))])
    y = y.astype(np.float64)
    weights = np.ones(len(y)) if weights is None else weights.astype(np.float64)
    penalty = np.eye(x.shape[1])
    penalty[-1, -1] = 0.0
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        z = np.clip(x @ beta, -35, 35)
        p = 1.0 / (1.0 + np.exp(-z))
        curvature = np.maximum(p * (1.0 - p), 1e-10) * weights
        gradient = x.T @ (weights * (p - y)) + penalty @ beta
        hessian = (x.T * curvature) @ x + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta[:-1], float(beta[-1])


def logistic_score(model, x: np.ndarray) -> np.ndarray:
    coef, intercept = model
    return x @ coef + intercept


def grouped_folds(x: np.ndarray, y: np.ndarray, n_splits: int, seed: int):
    """Stratify binary patients and yield deterministic patient-held-out folds."""
    rng = np.random.default_rng(seed)
    bins = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    folds = [[] for _ in range(n_splits)]
    for rows in bins:
        for fold, chunk in enumerate(np.array_split(rows, n_splits)):
            folds[fold].extend(chunk.tolist())
    all_rows = np.arange(len(y))
    for valid in folds:
        valid = np.asarray(sorted(valid), dtype=np.int64)
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[valid] = False
        yield all_rows[train_mask], valid


def top_two_pool(
    x: np.ndarray,
    patient: np.ndarray,
    unique: np.ndarray,
    risk: np.ndarray,
    ids: np.ndarray,
) -> np.ndarray:
    """Mean the two highest unsupervised standardized-score exams per patient."""
    pooled = np.empty((len(unique), x.shape[1]), dtype=np.float64)
    for i, patient_id in enumerate(unique):
        rows = np.flatnonzero(patient == patient_id)
        ranked = order(risk[rows], ids[rows])
        pooled[i] = x[rows[ranked[:2]]].mean(axis=0)
    return pooled


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def order(scores: np.ndarray, key: np.ndarray) -> np.ndarray:
    return np.lexsort((key.astype(str), -scores))


def slot_counts(y, patient, image_scores, group_scores, representative, ids, capacity):
    unique = np.unique(patient)
    image_groups = np.searchsorted(unique, patient)
    group_y = np.zeros(len(unique), dtype=bool)
    np.logical_or.at(group_y, image_groups, y.astype(bool))
    patient_results = {}
    for name, scores, best in (
        (
            "patient_first",
            group_scores["patient_first"],
            representative["patient_first"],
        ),
        (
            "patient_mil_max",
            group_scores["patient_mil_max"],
            representative["patient_mil_max"],
        ),
        (
            "patient_mil_mean",
            group_scores["patient_mil_mean"],
            representative["patient_mil_mean"],
        ),
        (
            "patient_mil_top2",
            group_scores["patient_mil_top2"],
            representative["patient_mil_top2"],
        ),
    ):
        chosen_groups = np.argsort(-scores, kind="stable")[:capacity]
        chosen_images = best[chosen_groups]
        detected_pos_images = chosen_images[y[chosen_images].astype(bool)]
        patient_results[name] = dict(
            slots=int(len(chosen_groups)),
            positive_images=int(y[chosen_images].sum()),
            positive_patients=int(np.unique(patient[detected_pos_images]).size),
            positive_patients_any_exam_label=int(group_y[chosen_groups].sum()),
        )
    ranked_images = order(image_scores, ids)[:capacity]
    return dict(
        image_queue=dict(
            slots=int(len(ranked_images)),
            positive_images=int(y[ranked_images].sum()),
            positive_patients=int(
                np.unique(patient[ranked_images[y[ranked_images]]]).size
            ),
        ),
        one_image_per_patient=patient_results,
    )


def bootstrap(
    y,
    group_y,
    group_scores,
    representative,
    mil_image_scores,
    patient_rows,
    unique,
    capacity,
    ids,
):
    oa = np.lexsort((unique.astype(str), -group_scores["patient_first"]))
    ob = np.lexsort((unique.astype(str), -group_scores["patient_mil_max"]))
    oc = np.lexsort((unique.astype(str), -group_scores["patient_mil_mean"]))
    od = np.lexsort((unique.astype(str), -group_scores["patient_mil_top2"]))
    rng = np.random.default_rng(2026)
    delta_images = np.empty(4000, dtype=np.int16)
    delta_patients = np.empty(4000, dtype=np.int16)
    delta_mean_images = np.empty(4000, dtype=np.int16)
    delta_mean_patients = np.empty(4000, dtype=np.int16)
    delta_top2_images = np.empty(4000, dtype=np.int16)
    delta_top2_patients = np.empty(4000, dtype=np.int16)
    delta_cap2_images = np.empty(4000, dtype=np.int16)
    delta_cap2_patients = np.empty(4000, dtype=np.int16)
    for draw in range(len(delta_images)):
        sampled = rng.integers(len(unique), size=len(unique))
        multiplicity = np.bincount(sampled, minlength=len(unique))

        def select(ordering, best):
            mass = multiplicity[ordering]
            selected = np.clip(capacity - np.r_[0, mass.cumsum()[:-1]], 0, mass)
            images = best[ordering]
            positive_image = y[images].astype(bool)
            n_detected = int(selected @ positive_image)
            # One image per patient copy => detected positive patients == detected positive images.
            return n_detected, n_detected

        a = select(oa, representative["patient_first"])
        b = select(ob, representative["patient_mil_max"])
        c = select(oc, representative["patient_mil_mean"])
        d = select(od, representative["patient_mil_top2"])
        delta_images[draw] = b[0] - a[0]
        delta_patients[draw] = b[1] - a[1]
        delta_mean_images[draw] = c[0] - a[0]
        delta_mean_patients[draw] = c[1] - a[1]
        delta_top2_images[draw] = d[0] - a[0]
        delta_top2_patients[draw] = d[1] - a[1]

        expanded_rows = np.concatenate([patient_rows[group] for group in sampled])
        expanded_group = np.concatenate(
            [
                np.full(len(patient_rows[group]), copy, dtype=np.int32)
                for copy, group in enumerate(sampled)
            ]
        )
        ranking = np.lexsort(
            (
                ids[expanded_rows].astype(str),
                expanded_group,
                -mil_image_scores[expanded_rows],
            )
        )
        used = np.zeros(len(sampled), dtype=np.int8)
        positive_copy = np.zeros(len(sampled), dtype=bool)
        cap2_images = cap2_patients = slots = 0
        for position in ranking:
            copy = expanded_group[position]
            if used[copy] >= 2:
                continue
            row = expanded_rows[position]
            used[copy] += 1
            slots += 1
            if y[row]:
                cap2_images += 1
                positive_copy[copy] = True
            if slots == capacity:
                break
        cap2_patients = int(positive_copy.sum())
        delta_cap2_images[draw] = cap2_images - a[0]
        delta_cap2_patients[draw] = cap2_patients - a[1]
    return dict(
        draws=len(delta_images),
        patient_clusters=len(unique),
        patient_mil_minus_patient_first=dict(
            positive_images_median=float(np.median(delta_images)),
            positive_images_95pct=np.quantile(delta_images, [0.025, 0.975]).tolist(),
            positive_patients_median=float(np.median(delta_patients)),
            positive_patients_95pct=np.quantile(
                delta_patients, [0.025, 0.975]
            ).tolist(),
        ),
        patient_mil_mean_minus_patient_first=dict(
            positive_images_median=float(np.median(delta_mean_images)),
            positive_images_95pct=np.quantile(
                delta_mean_images, [0.025, 0.975]
            ).tolist(),
            positive_patients_median=float(np.median(delta_mean_patients)),
            positive_patients_95pct=np.quantile(
                delta_mean_patients, [0.025, 0.975]
            ).tolist(),
        ),
        patient_mil_top2_minus_patient_first=dict(
            positive_images_median=float(np.median(delta_top2_images)),
            positive_images_95pct=np.quantile(
                delta_top2_images, [0.025, 0.975]
            ).tolist(),
            positive_patients_median=float(np.median(delta_top2_patients)),
            positive_patients_95pct=np.quantile(
                delta_top2_patients, [0.025, 0.975]
            ).tolist(),
        ),
        patient_mil_cap2_minus_patient_first=dict(
            positive_images_median=float(np.median(delta_cap2_images)),
            positive_images_95pct=np.quantile(
                delta_cap2_images, [0.025, 0.975]
            ).tolist(),
            positive_patients_median=float(np.median(delta_cap2_patients)),
            positive_patients_95pct=np.quantile(
                delta_cap2_patients, [0.025, 0.975]
            ).tolist(),
        ),
    )


def limited_queue(scores, y, patient, ids, capacity, limit):
    ranked = order(scores, ids)
    used = {}
    chosen = []
    for row in ranked:
        key = patient[row]
        if used.get(key, 0) >= limit:
            continue
        chosen.append(row)
        used[key] = used.get(key, 0) + 1
        if len(chosen) == capacity:
            break
    chosen = np.asarray(chosen, dtype=np.int64)
    return dict(
        slots=int(len(chosen)),
        positive_images=int(y[chosen].sum()),
        positive_patients=int(np.unique(patient[chosen[y[chosen].astype(bool)]]).size),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-seed", type=int, default=42)
    args = parser.parse_args()
    data = np.load(args.features, allow_pickle=False)
    ids = data["ids"]
    patient = data["patient"].astype(np.int64)
    y = data["y"].astype(bool)
    x = data["x"].astype(np.float64)
    if (
        x.shape != (655, 6)
        or y.shape != (655,)
        or len(np.unique(patient)) != 434
        or int(y.sum()) != 122
    ):
        raise ValueError("Frozen expert development cohort differs")
    if not np.isfinite(x).all() or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid feature or image ID in development bundle")
    unique = np.unique(patient)
    image_group = np.searchsorted(unique, patient)
    group_y = np.zeros(len(unique), dtype=np.int8)
    group_x_max = np.zeros((len(unique), x.shape[1]), dtype=np.float64)
    group_x_mean = np.zeros((len(unique), x.shape[1]), dtype=np.float64)
    for i in range(len(unique)):
        rows = np.flatnonzero(image_group == i)
        group_y[i] = int(y[rows].any())
        group_x_max[i] = x[rows].max(axis=0)
        group_x_mean[i] = x[rows].mean(axis=0)
    image_oof = np.full(len(y), np.nan)
    mil_max_image_oof = np.full(len(y), np.nan)
    mil_mean_image_oof = np.full(len(y), np.nan)
    mil_top2_image_oof = np.full(len(y), np.nan)
    group_max_oof = np.full(len(unique), np.nan)
    group_mean_oof = np.full(len(unique), np.nan)
    group_top2_oof = np.full(len(unique), np.nan)
    reps_image = np.full(len(unique), -1, dtype=np.int64)
    reps_max = np.full(len(unique), -1, dtype=np.int64)
    reps_mean = np.full(len(unique), -1, dtype=np.int64)
    reps_top2 = np.full(len(unique), -1, dtype=np.int64)
    cv = grouped_folds
    image_weight = 1.0 / np.bincount(image_group)[image_group]
    # Split over patients, with patient outcome as the stratification target.
    for fold, (train_group, valid_group) in enumerate(
        cv(group_x_max, group_y, n_splits=5, seed=args.fold_seed), start=1
    ):
        train_patients, valid_patients = unique[train_group], unique[valid_group]
        train_image = np.flatnonzero(np.isin(patient, train_patients))
        valid_image = np.flatnonzero(np.isin(patient, valid_patients))

        image_mean, image_scale = scale_fit(x[train_image], image_weight[train_image])
        image_model = logistic_fit(
            (x[train_image] - image_mean) / image_scale,
            y[train_image],
            image_weight[train_image],
        )
        image_score = logistic_score(
            image_model, (x[valid_image] - image_mean) / image_scale
        )
        image_oof[valid_image] = image_score

        input_risk = ((x - image_mean) / image_scale).mean(axis=1)
        top2_group_x = top_two_pool(x, patient, unique, input_risk, ids)

        train_group_features = group_x_max[train_group]
        max_mean, max_scale = scale_fit(train_group_features)
        max_model = logistic_fit(
            (train_group_features - max_mean) / max_scale, group_y[train_group]
        )
        group_score = logistic_score(
            max_model, (group_x_max[valid_group] - max_mean) / max_scale
        )
        group_max_oof[valid_group] = group_score

        train_mean_features = group_x_mean[train_group]
        mean_center, mean_scale = scale_fit(train_mean_features)
        mean_model = logistic_fit(
            (train_mean_features - mean_center) / mean_scale, group_y[train_group]
        )
        mean_group_score = logistic_score(
            mean_model, (group_x_mean[valid_group] - mean_center) / mean_scale
        )
        group_mean_oof[valid_group] = mean_group_score

        train_top2_features = top2_group_x[train_group]
        top2_center, top2_scale = scale_fit(train_top2_features)
        top2_model = logistic_fit(
            (train_top2_features - top2_center) / top2_scale, group_y[train_group]
        )
        top2_group_score = logistic_score(
            top2_model, (top2_group_x[valid_group] - top2_center) / top2_scale
        )
        group_top2_oof[valid_group] = top2_group_score

        for patient_id, group_i in zip(valid_patients, valid_group, strict=True):
            rows = np.flatnonzero(patient == patient_id)
            reps_image[group_i] = rows[np.argmax(image_oof[rows])]
            max_individual = logistic_score(max_model, (x[rows] - max_mean) / max_scale)
            mil_max_image_oof[rows] = max_individual
            reps_max[group_i] = rows[np.argmax(max_individual)]
            mean_individual = logistic_score(
                mean_model, (x[rows] - mean_center) / mean_scale
            )
            mil_mean_image_oof[rows] = mean_individual
            reps_mean[group_i] = rows[np.argmax(mean_individual)]
            top2_individual = logistic_score(
                top2_model, (x[rows] - top2_center) / top2_scale
            )
            mil_top2_image_oof[rows] = top2_individual
            reps_top2[group_i] = rows[np.argmax(top2_individual)]
        print("patient_mil fold", fold, "patients", len(valid_group), flush=True)

    if (
        not np.isfinite(image_oof).all()
        or not np.isfinite(mil_max_image_oof).all()
        or not np.isfinite(mil_mean_image_oof).all()
        or not np.isfinite(mil_top2_image_oof).all()
        or not np.isfinite(group_max_oof).all()
        or not np.isfinite(group_mean_oof).all()
        or not np.isfinite(group_top2_oof).all()
        or (reps_image < 0).any()
        or (reps_max < 0).any()
        or (reps_mean < 0).any()
        or (reps_top2 < 0).any()
    ):
        raise ValueError("Incomplete patient-heldout predictions")
    group_scores = {
        "patient_first": np.max(
            np.where(
                image_group[:, None] == np.arange(len(unique)),
                image_oof[:, None],
                -np.inf,
            ),
            axis=0,
        ),
        "patient_mil_max": group_max_oof,
        "patient_mil_mean": group_mean_oof,
        "patient_mil_top2": group_top2_oof,
    }
    capacity = int(0.10 * len(y))
    counts = slot_counts(
        y,
        patient,
        image_oof,
        group_scores,
        {
            "patient_first": reps_image,
            "patient_mil_max": reps_max,
            "patient_mil_mean": reps_mean,
            "patient_mil_top2": reps_top2,
        },
        ids,
        capacity,
    )
    patient_rows = [np.flatnonzero(image_group == i) for i in range(len(unique))]
    counts["patient_mil_max_two"] = limited_queue(
        mil_max_image_oof, y, patient, ids, capacity, 2
    )
    delta = bootstrap(
        y,
        group_y,
        group_scores,
        {
            "patient_first": reps_image,
            "patient_mil_max": reps_max,
            "patient_mil_mean": reps_mean,
            "patient_mil_top2": reps_top2,
        },
        mil_max_image_oof,
        patient_rows,
        unique,
        capacity,
        ids,
    )
    result = {
        "scope": "Five-fold patient-held-out cross-validation on the 655-image expert development cohort; no reserved panel access.",
        "bootstrap_interpretation": "Paired cluster bootstrap recomputes queue membership while holding out-of-fold model predictions fixed; it does not include model-fitting uncertainty.",
        "hypothesis": "A patient-level weak label on the mean of the two exams with the highest label-free standardized score will retain stronger positive evidence than averaging all exams while avoiding max-pooling sensitivity to one score spike.",
        "protocol": {
            "features": "Frozen CheXpert and ResNet H/L/S projections, six global pneumothorax scores.",
            "folds": 5,
            "random_state": args.fold_seed,
            "logistic_c": 1.0,
            "capacity": capacity,
            "candidate": "Group target is any positive expert-labeled exam; compare max, mean and top-two mean pooling; select the highest-scoring image for the selected patient.",
        },
        "cohort": {
            "images": len(y),
            "patients": len(unique),
            "positive_images": int(y.sum()),
            "positive_patients": int(group_y.sum()),
        },
        "outcomes": counts,
        "paired_patient_bootstrap": delta,
        "features_sha256": sha(args.features),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".partial")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp.replace(args.output)
    print(json.dumps({"outcomes": counts, "paired": delta}, indent=2), flush=True)


if __name__ == "__main__":
    main()
