"""Reuse locked NIH predictions with independently read reference labels."""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from detail_reliability import LABELS, heads_from_cache, probability
from nih_paired import sha
from paired_metrics import metrics, paired_decisions

BUNDLED_SHA = "1d1b846e463753ed0219f67e21b10c8aef381897dbd64865c8191aa5794e8048"


def normalize_column(key):
    return "".join(c for c in key.lower() if c.isalnum())


def annotations(path, panel):
    data = pd.read_csv(path)
    columns = {normalize_column(k): k for k in data}
    id_col = next(
        (columns[key] for key in ("imageindex", "imageid") if key in columns), None
    )
    if id_col is None or "patientid" not in columns or "readerid" in columns:
        raise ValueError(
            "Expected image-level adjudication or majority labels with patient IDs"
        )
    data["exam"] = data[id_col].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    if (
        not data["exam"].str.fullmatch(r"\d{8}_\d{3}").all()
        or data.exam.duplicated().any()
    ):
        raise ValueError("Unknown or duplicate NIH image IDs")
    data["patient"] = pd.to_numeric(data[columns["patientid"]], errors="raise")
    if not np.array_equal(data.patient, data.exam.str.split("_").str[0].astype(int)):
        raise ValueError("Expert image and patient IDs disagree")
    if panel == "four" and "setid" in columns:
        data = data[data[columns["setid"]].str.lower() == "test"].copy()
    findings = LABELS if panel == "all" else ["Pneumothorax"]
    for name in findings:
        col = columns.get(normalize_column(name))
        if col is None:
            raise ValueError(f"Missing {name} in the declared expert panel")
        value = data[col].astype("string").str.strip().str.upper()
        if not (
            value.isin(["YES", "NO", "HEDGE", "UNKNOWN", "UNCERTAIN", ""])
            | value.isna()
        ).all():
            raise ValueError(f"Unrecognized label coding for {name}")
        data[name] = value.map({"YES": 1, "NO": 0})
    return data.set_index("exam")[["patient", *findings]], findings


def compare_references(data, lock, table, findings):
    matches = table.reindex(data["ids"])
    present = matches.patient.notna().to_numpy()
    np.testing.assert_array_equal(
        matches.patient.to_numpy()[present], data["patient"][present]
    )
    result = dict(
        cache_n=len(matches),
        expert_n=len(table),
        matched=int(present.sum()),
        unmatched_cache=int((~present).sum()),
        unmatched_expert=len(table) - int(present.sum()),
        matched_patients=len(np.unique(data["patient"][present])),
        findings={},
    )
    resnet = heads_from_cache(lock["head"])
    for finding in findings:
        col = LABELS.index(finding)
        known = matches[finding].notna().to_numpy()
        expert = matches[finding].to_numpy()[known].astype(bool)
        original = data["y"][known, col].astype(bool)
        ids, patient = data["ids"][known], data["patient"][known]
        summaries = {}
        for model, cal in lock["calibrations"].items():
            prob, pred, fixed = {}, {}, {}
            for arm in ("L", "H", "S"):
                feature = data[f"{model}_{arm}"][known]
                raw = resnet(feature) if model == "resnet" else feature
                prob[arm] = probability(cal[arm], raw)[:, col]
                pred[arm] = prob[arm] >= cal[arm]["cut"][col]
                fixed[arm] = probability(cal["H"], raw)[:, col] >= cal["H"]["cut"][col]
            summaries[model] = {}
            for name, y in (("expert", expert), ("report_same_exams", original)):
                if not len(y):
                    continue
                summaries[model][name] = dict(
                    scores={
                        arm: metrics(y[:, None], p[:, None], [finding])[finding]
                        for arm, p in prob.items()
                    },
                    H_vs_L=paired_decisions(ids, patient, y, pred["L"], pred["H"]),
                    H_vs_S=paired_decisions(ids, patient, y, pred["S"], pred["H"]),
                    fixed_H_cutoff=paired_decisions(
                        ids, patient, y, fixed["L"], fixed["H"]
                    ),
                )
        result["findings"][finding] = dict(
            scored=int(known.sum()),
            uncertain=int((present & ~known).sum()),
            disagreements=int((expert != original).sum()),
            models=summaries,
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--all-findings", type=Path)
    parser.add_argument("--four-findings", type=Path)
    args = parser.parse_args()
    path = args.all_findings or args.four_findings
    if path is None:
        package = Path(find_spec("torchxrayvision").origin).parent
        path = package / "data/google2019_nih-chest-xray-labels.csv.gz"
        if sha(path) != BUNDLED_SHA:
            raise ValueError("Installed TorchXRayVision annotations changed")
    panel = "all" if args.all_findings else "four"
    table, findings = annotations(path, panel)
    lock_file = args.cache / "lock.json"
    lock = json.loads(lock_file.read_text())
    result = {
        "panel": panel,
        "reference_sha256": sha(path),
        "lock_sha256": sha(lock_file),
        "cohorts": {},
    }
    for split in ("reserved", "historical"):
        file = args.cache / f"{split}.npz"
        expected = json.loads(file.with_suffix(".json").read_text())["sha256"]
        if sha(file) != expected:
            raise ValueError("Changed frozen prediction cache")
        with np.load(file, allow_pickle=False) as data:
            if len(set(data["ids"])) != len(data["ids"]):
                raise ValueError("Duplicate cached NIH image IDs")
            result["cohorts"][split] = compare_references(data, lock, table, findings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial")
    temp.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temp.replace(args.out)


if __name__ == "__main__":
    main()
