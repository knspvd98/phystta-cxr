"""Freeze rule and development controls, then replay paired NIH shifts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from paired_metrics import compare, freeze, metrics, threshold
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

MODELS = ("resnet18", "densenet121")
SHIFTS = ("clean", "motion", "exposure")
ENDPOINT = 1


def logits(x):
    return logit(np.clip(x, 1e-6, 1 - 1e-6))


def discover(d, cut):
    y = d["y"][:, ENDPOINT].astype(bool)
    ref = d["clean"][:, ENDPOINT] >= cut
    trials = []
    for method, qs in [
        ("grid", [0.8, 0.9, 0.95, 0.99]),
        ("random", np.random.default_rng(42).uniform(0.8, 0.995, 4)),
    ]:
        for q in qs:
            limit = float(np.quantile(d["clean_energy"], q))
            for direction in (1, -1):
                t = (
                    limit
                    if direction == 1
                    else float(np.quantile(d["clean_energy"], 1 - q))
                )
                n, diff = 0, 0
                patients, negatives = set(), set()
                for k in SHIFTS[1:]:
                    m = direction * (d[k + "_energy"] - t) > 0
                    patients.update(d["patient"][m & y])
                    negatives.update(d["patient"][m & ~y])
                    n += int((y & m).sum())
                    diff += int(
                        ((ref.astype(int) - (d[k][:, ENDPOINT] >= cut)) * m * y).sum()
                    )
                if min(len(patients), len(negatives)) >= 20:
                    trials.append(
                        {
                            "method": method,
                            "limit": t,
                            "direction": direction,
                            "n": n,
                            "excess": 100 * diff / n,
                            "positive_patients": len(patients),
                        }
                    )
    return {
        method: max(
            (r for r in trials if r["method"] == method), key=lambda r: r["excess"]
        )
        for method in ["grid", "random"]
    }


def fit(d, ix):
    stack = np.vstack([logits(d[k][ix]) for k in SHIFTS])
    target = np.tile(logits(d["clean"][ix]), (3, 1))
    y = np.tile(d["y"][ix], (3, 1))
    energy = np.concatenate([d[k + "_energy"][ix] for k in SHIFTS])
    design = np.column_stack([stack, np.log(energy + 1e-8)])
    ridge = Ridge(alpha=10).fit(design, target)
    platt = [LogisticRegression().fit(stack[:, [j]], a) for j, a in enumerate(y.T)]
    return ridge, platt


def policies(d, key, fitted):
    ridge, platt = fitted
    p = d[key]
    x = logits(p)
    z = np.column_stack([x, np.log(d[key + "_energy"] + 1e-8)])
    return {
        "raw": p,
        "flip": (p + d[key + "_flip"]) / 2,
        "soft": (p + d[key + "_soft"]) / 2,
        "recal": np.column_stack(
            [c.predict_proba(x[:, [j]])[:, 1] for j, c in enumerate(platt)]
        ),
        "ridge": expit(0.5 * x + 0.5 * ridge.predict(z)),
    }


def develop(d):
    # All transformations of one patient stay together during control selection.
    pred = {}
    for train, valid in GroupKFold(4).split(d["y"], groups=d["patient"]):
        fitted = fit(d, train)
        for k in SHIFTS:
            for policy, p in policies(d, k, fitted).items():
                pred.setdefault((policy, k), np.empty_like(p))[valid] = p[valid]
    cuts, loss = {}, {}
    for policy in ("raw", "flip", "soft", "recal", "ridge"):
        cuts[policy] = threshold(d["y"], pred[policy, "clean"]).tolist()
        loss[policy] = float(np.mean([(pred[policy, k] - d["y"]) ** 2 for k in SHIFTS]))
    return {
        "cuts": cuts,
        "oof_brier": loss,
        "control": min(["raw", "flip", "recal"], key=loss.get),
    }


def replay(root):
    dev = {m: np.load(root / f"{m}_train.npz") for m in MODELS}
    for key in (
        "patient",
        "ids",
        "labels",
        "y",
        "clean_energy",
        "motion_energy",
        "exposure_energy",
    ):
        np.testing.assert_array_equal(dev[MODELS[0]][key], dev[MODELS[1]][key])
    cache = root / "policy_predictions.npz"

    def evidence():
        paths = [root / "lock.json", cache] + [
            root / f"{m}_{split}.npz" for m in MODELS for split in ("train", "test")
        ]
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    cached = (root / "policy_hashes.json").exists()
    if cached:
        freeze(root / "policy_hashes.json", evidence())
        plan = json.loads((root / "lock.json").read_text())
        rule = plan["rule"]
        predictions = dict(np.load(cache))
    else:
        predictions = {}
        plan = {m: develop(d) for m, d in dev.items()}
        rule = discover(dev[MODELS[0]], plan[MODELS[0]]["cuts"]["raw"][ENDPOINT])
        plan.update(
            rule=rule,
            primary="Atelectasis, grid on motion and random on held-out joint vs same clean image, increased misses",
            fix="ridge vs control",
            specificity=0.90,
            review=0.10,
            version=1,
        )
        freeze(root / "lock.json", plan)
    result = {}
    for m, d in dev.items():
        test = np.load(root / f"{m}_test.npz")
        if set(test["patient"]) & set(d["patient"]):
            raise ValueError("Patient overlap")
        if m == MODELS[0]:
            first = test
        np.testing.assert_array_equal(test["labels"], d["labels"])
        if len(np.unique(test["ids"])) != len(test["y"]):
            raise ValueError("Duplicate NIH image")
        for k in (
            "ids",
            "patient",
            "y",
            "labels",
            "clean_energy",
            "motion_energy",
            "exposure_energy",
            "joint_energy",
        ):
            np.testing.assert_array_equal(test[k], first[k])
        if not cached:
            fitted = fit(d, np.arange(len(d["y"])))
        cuts = plan[m]["cuts"]
        result[m] = {}
        for k in (*SHIFTS, "joint"):
            prefix = f"{m}_{k}_"
            if not cached:
                predictions.update(
                    {
                        prefix + key: value
                        for key, value in policies(test, k, fitted).items()
                    }
                )
            p = {key: predictions[prefix + key] for key in cuts}
            selected = rule["random" if k in ("joint", "exposure") else "grid"]
            priority = selected["direction"] * (test[k + "_energy"] - selected["limit"])

            def delta(a, b, ca, cb, test=test, cuts=cuts, priority=priority):
                return compare(
                    test["patient"],
                    test["y"][:, ENDPOINT],
                    a[:, ENDPOINT],
                    b[:, ENDPOINT],
                    cuts[ca][ENDPOINT],
                    priority > 0,
                    priority,
                    cuts[cb][ENDPOINT],
                )

            control = plan[m]["control"]
            result[m][k] = {
                "failure": delta(test["clean"], p["raw"], "raw", "raw"),
                "fix_control": delta(p[control], p["ridge"], control, "ridge"),
                "interventions": {
                    method: delta(p["raw"], v, "raw", method) for method, v in p.items()
                },
                "scores": {
                    method: metrics(test["y"], v, test["labels"])
                    for method, v in p.items()
                },
            }
    if not cached:
        np.savez(cache, **predictions)
        freeze(root / "policy_hashes.json", evidence())
    return result


def null_check(features, weights, bias):
    w = weights.astype(float)
    x = features.astype(float)
    # Remove only the component of centered features orthogonal to every head row.
    shift = x - x.mean(0)
    delta = shift - (shift @ np.linalg.pinv(w)) @ w
    before = x @ w.T + bias
    after = (x - delta) @ w.T + bias
    np.testing.assert_allclose(after, before, atol=1e-10, rtol=0)
    return {
        "max_logit_error": float(abs(after - before).max()),
        "rms": float(np.mean(delta**2) ** 0.5),
    }


def archived(folder):
    import torch

    root = folder / "erasure_eval"
    manifest = json.loads((root / "input_artifact_hashes.json").read_text())
    match = {
        k: hashlib.sha256((folder / Path(v["path"]).name).read_bytes()).hexdigest()
        == v["sha256"]
        for k, v in manifest.items()
    }
    if not match["head"] or not match["eraser"]:
        raise ValueError("Archived weights mismatch")
    with torch.serialization.safe_globals([torch.nn.Linear]):
        head = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    ref = np.load(folder / "safety_eval/_checkpoints/reference_tensors.npz")
    w, b = head.weight.detach().numpy(), head.bias.detach().numpy()
    x = ref["feats_ref"]
    np.testing.assert_allclose(expit(x @ w.T + b), ref["probs_ref"], atol=1e-6)
    np.testing.assert_array_equal(
        ref["probs_ref"], np.load(root / "_checkpoints/calibration_probs.npy")
    )
    np.testing.assert_array_equal(
        ref["labels_ref"], np.load(root / "_checkpoints/calibration_labels.npy")
    )
    labels = json.loads((folder / "head_meta.json").read_text())["label_cols"]
    t = threshold(ref["labels_ref"], ref["probs_ref"])
    result = {
        "hashes": match,
        "null": null_check(x, w, b),
        "status": "archived exploratory",
    }
    for name in ("motion_blur__002", "exposure__002", "poisson__002"):
        path = root / "scenario_bundles" / name
        y, other, a, bp, groups = [
            np.load(path / (k + ".npy"))
            for k in [
                "labels_no_eraser",
                "labels_eraser",
                "probs_no_eraser",
                "probs_eraser",
                "metric_groups",
            ]
        ]
        np.testing.assert_array_equal(y, other)
        j = labels.index("Pneumothorax")
        result[name] = {
            "raw": metrics(y, a, labels),
            "eraser": metrics(y, bp, labels),
            "paired": compare(
                groups,
                y[:, j],
                a[:, j],
                bp[:, j],
                t[j],
                np.ones(len(y), bool),
                -abs(bp[:, j] - t[j]),
            ),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    output = archived(args.archive) if args.archive else replay(args.root)
    path = args.root / ("archive.json" if args.archive else "results.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False))
