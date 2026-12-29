"""Test equal-workload review queues with frozen NIH detail predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from detail_reliability import LABELS, heads_from_cache, probability
from nih_expert_reference import annotations, normalize_column
from nih_paired import sha

REFERENCE = {"4343882785", "4343883593", "4343883996"}
FINDING = "Atelectasis"


def reader_panel(path, consensus):
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [normalize_column(c) for c in raw]
    exam = "imageindex" if "imageindex" in raw else "imageid"
    raw[exam] = raw[exam].str.replace(r"(?i)\.png$", "", regex=True)
    raw["patientid"] = pd.to_numeric(raw.patientid)
    if not (
        raw[exam].str.fullmatch(r"\d{8}_\d{3}").all()
        and (raw[exam].str[:8].astype(int) == raw.patientid).all()
    ):
        raise ValueError("Invalid NIH identifiers")
    raw[FINDING] = raw[FINDING.lower()].str.strip().str.upper().map({"YES": 1, "NO": 0})
    panel = raw.pivot(index=exam, columns="readerid", values=FINDING)
    if (
        len(panel) != 810
        or len(panel.columns) != 5
        or not REFERENCE <= set(panel.columns)
    ):
        raise ValueError("Unexpected NIH reader panel")
    if panel.isna().any().any() or set(panel.index) != set(consensus.index):
        raise ValueError("Incomplete NIH reader panel")
    vote = (panel[sorted(REFERENCE)].sum(axis=1) >= 2).astype(int)
    np.testing.assert_array_equal(vote, consensus[FINDING].reindex(vote.index))
    return panel.drop(columns=sorted(REFERENCE))


def review(y, patient, scores, *, family_size=1):
    unique, groups = np.unique(patient, return_inverse=True)
    k = len(y) // 10
    if not k:
        return {
            "n": len(y),
            "patients": len(unique),
            "positive": int(y.sum()),
            "slots": k,
        }
    rng = np.random.default_rng(42)
    orders = {key: np.argsort(-score, kind="stable") for key, score in scores.items()}
    boot = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique), size=4000)
    weights = boot[:, groups]
    quota = weights.sum(axis=1) // 10

    def estimate(order):
        counts = weights[:, order]
        prior = np.cumsum(counts, axis=1) - counts
        selected = np.clip(quota[:, None] - prior, 0, counts)
        keep = quota > 0
        return (selected[keep] @ y[order]) / quota[keep] * 100

    ref = estimate(orders["H"])
    result = {}
    for key, order in orders.items():
        found = int(y[order[:k]].sum())
        entry = dict(
            found=found, remaining=int(y.sum()) - found, without_disagreement=k - found
        )
        if key != "H":
            delta = estimate(order) - ref
            entry["delta_per_100_ci95"] = np.quantile(delta, [0.025, 0.975]).tolist()
            if family_size > 1 and key == "H_plus_signed":
                tail = 0.025 / family_size
                entry["delta_per_100_family95"] = np.quantile(
                    delta, [tail, 1 - tail]
                ).tolist()
        result[key] = entry
    result["random_expected"] = {"expected_found": float(k * y.mean())}
    return dict(
        n=len(y), patients=len(unique), positive=int(y.sum()), slots=k, arms=result
    )


def reader_queues(data, lock, known, candidates, outcome, family_size=1):
    col = LABELS.index(FINDING)
    head = heads_from_cache(lock["head"])
    cohort = {}
    for reader, initial in candidates.items():
        eligible = np.asarray(initial) == 0
        cohort[reader] = {}
        for model in lock["calibrations"]:
            raw = {
                arm: data[f"{model}_{arm}"][known][eligible] for arm in ("H", "L", "S")
            }
            if model == "resnet":
                raw = {arm: head(value) for arm, value in raw.items()}
            h, l, s = (raw[arm][:, col] for arm in ("H", "L", "S"))
            cut = lock["calibrations"][model]["L"]["cut"][col]
            calibration = lock["calibrations"][model]["L"]
            margin = np.abs(probability(calibration, raw["L"])[:, col] - cut)
            scores = {
                "H": h,
                "H_plus_signed": rankdata(h) + rankdata(h - l),
                "H_plus_absolute": rankdata(h) + rankdata(abs(h - l)),
                "sharpening": s,
                "uncertainty": -margin,
            }
            cohort[reader][model] = review(
                outcome[eligible],
                data["patient"][known][eligible],
                scores,
                family_size=family_size,
            )
    return cohort


def run(args):
    consensus, _ = annotations(args.consensus, "all")
    panel = reader_panel(args.readers, consensus) if args.readers else None
    lock_path = args.cache / "lock.json"
    lock = json.loads(lock_path.read_text())
    head = heads_from_cache(lock["head"])
    col = LABELS.index(FINDING)
    report = dict(
        scope="exploratory, previously inspected prediction caches",
        consensus_sha256=sha(args.consensus),
        lock_sha256=sha(lock_path),
        cohorts={},
    )
    for split in ("reserved", "historical"):
        path = args.cache / f"{split}.npz"
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Changed frozen cache")
        with np.load(path, allow_pickle=False) as data:
            ref = consensus.reindex(data["ids"])
            known = ref[FINDING].notna().to_numpy()
            np.testing.assert_array_equal(
                ref.patient.to_numpy()[known], data["patient"][known]
            )
            candidates = {"report_proxy": data["y"][known, col].astype(bool)}
            if panel is not None:
                candidates = dict(iter(panel.reindex(data["ids"][known]).items()))
            outcome = ref[FINDING].to_numpy()[known].astype(int)
            cohort = {"expert_error_audit": {}}
            for model, calibrators in lock["calibrations"].items():
                raw = {arm: data[f"{model}_{arm}"][known] for arm in ("H", "L")}
                if model == "resnet":
                    raw = {arm: head(value) for arm, value in raw.items()}
                cal = calibrators["H"]
                prob = probability(cal, raw["H"])[:, col]
                margin = abs(prob - cal["cut"][col])
                error = ((prob >= cal["cut"][col]) != outcome).astype(int)
                sensitivity = abs(raw["H"][:, col] - raw["L"][:, col])
                cohort["expert_error_audit"][model] = review(
                    error,
                    data["patient"][known],
                    {
                        "H": -margin,
                        "detail_instability": sensitivity,
                        "margin_plus_instability": rankdata(-margin)
                        + rankdata(sensitivity),
                    },
                )

            cohort.update(reader_queues(data, lock, known, candidates, outcome))
            report["cohorts"][split] = cohort
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("consensus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--readers", type=Path)
    options = parser.parse_args()
    data = run(options)
    with options.output.open("x") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
