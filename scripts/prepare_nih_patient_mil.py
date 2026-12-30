"""Build the local expert-labeled development bundle for patient-level MIL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(name: str) -> str:
    return "".join(character for character in name.lower() if character.isalnum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path("work/nih-expert-expansion/heldout.npz")
    )
    parser.add_argument(
        "--lock", type=Path, default=Path("work/reliability-v2/cxr/lock.json")
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.cache, allow_pickle=False)
    ids = data["ids"].astype(str)
    patient = data["patient"].astype(np.int64)
    reference = pd.read_csv(args.reference)
    columns = {normalize(str(name)): name for name in reference.columns}
    id_column = columns.get("imageindex", columns.get("imageid"))
    if id_column is None or "patientid" not in columns or "pneumothorax" not in columns:
        raise ValueError(
            "Expert table does not contain image, patient and Pneumothorax columns"
        )
    reference["exam"] = (
        reference[id_column].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    )
    reference["patient"] = pd.to_numeric(
        reference[columns["patientid"]], errors="raise"
    )
    if (
        reference["exam"].duplicated().any()
        or not reference["exam"].str.fullmatch(r"\d{8}_\d{3}").all()
        or not np.array_equal(
            reference["patient"], reference["exam"].str.split("_").str[0].astype(int)
        )
    ):
        raise ValueError("Expert image/patient IDs are invalid")
    labels = reference.set_index("exam").reindex(ids)
    if not np.array_equal(labels.patient.to_numpy(), patient):
        raise ValueError("Expert-label and frozen-cache patients do not match")
    y = (
        labels[columns["pneumothorax"]]
        .astype("string")
        .str.strip()
        .str.upper()
        .map({"YES": 1, "NO": 0})
    )
    if y.isna().any():
        raise ValueError("Development bundle includes unknown expert labels")
    y = y.to_numpy(np.uint8)

    lock = json.loads(args.lock.read_text())
    head = lock["head"]
    projected = data["resnet_H"] @ np.asarray(head["coef"], dtype=float).T
    projected += np.asarray(head["intercept"], dtype=float)
    # Match the frozen stack order: Pneumothorax, Effusion, Atelectasis.
    finding_order = [2, 1, 0]
    features = np.column_stack(
        (data["chex_H"][:, finding_order], projected[:, finding_order])
    ).astype(np.float32)
    if (len(ids), len(np.unique(patient)), int(y.sum())) != (655, 434, 122):
        raise ValueError("Expert development cohort differs from its frozen contract")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=ids, patient=patient, y=y, x=features)
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "images": len(ids),
                "patients": len(np.unique(patient)),
                "positive_images": int(y.sum()),
                "positive_patients": int(np.unique(patient[y.astype(bool)]).size),
                "features": list(features.shape),
                "bundle_sha256": sha(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
