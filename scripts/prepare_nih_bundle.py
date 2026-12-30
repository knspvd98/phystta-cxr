"""Prepare patient-disjoint NIH ChestX-ray14 bundle + Google expert panels for Phase 2 RAD-DINO."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from phystta.data.nih_experts import expert_test_rows
import torch
from huggingface_hub import hf_hub_download


REPO_ID = "timm/nih-chest-xray-14"
REVISION = "c1bf579641b3256b4d49924436984b82bee5834d"
TARGET_LABELS = ["Atelectasis", "Effusion", "Pneumothorax", "Cardiomegaly", "Abnormal"]


def _parse_nih_labels(df: pd.DataFrame) -> np.ndarray:
    # timm/nih-chest-xray-14 exact ClassLabel mapping:
    # 0: Atelectasis, 1: Cardiomegaly, 4: Effusion, 13: Pneumothorax, [] (empty): No Finding
    y = np.zeros((len(df), 5), dtype=np.float32)
    if "label_names" in df.columns:
        for i, names in enumerate(df["label_names"]):
            items = {str(x).strip() for x in names}
            y[i, 0] = 1.0 if "Atelectasis" in items else 0.0
            y[i, 1] = 1.0 if "Effusion" in items else 0.0
            y[i, 2] = 1.0 if "Pneumothorax" in items else 0.0
            y[i, 3] = 1.0 if "Cardiomegaly" in items else 0.0
            y[i, 4] = 1.0 if len(items) > 0 else 0.0
        return y
    col = "labels" if "labels" in df.columns else "Finding Labels"
    for i, val in enumerate(df[col]):
        if isinstance(val, str):
            items = {s.strip() for s in val.split("|")}
            y[i, 0] = 1.0 if "Atelectasis" in items else 0.0
            y[i, 1] = 1.0 if "Effusion" in items else 0.0
            y[i, 2] = 1.0 if "Pneumothorax" in items else 0.0
            y[i, 3] = 1.0 if "Cardiomegaly" in items else 0.0
            y[i, 4] = 0.0 if ("No Finding" in items or not items) else 1.0
        else:
            s = set(int(x) for x in val)
            y[i, 0] = 1.0 if 0 in s else 0.0
            y[i, 1] = 1.0 if 4 in s else 0.0
            y[i, 2] = 1.0 if 13 in s else 0.0
            y[i, 3] = 1.0 if 1 in s else 0.0
            y[i, 4] = 1.0 if len(s) > 0 else 0.0
    return y


def _extract_bytes(df: pd.DataFrame) -> list[bytes]:
    out = []
    for item in df["image"]:
        out.append(item["bytes"] if isinstance(item, dict) else bytes(item))
    return out


def _load_expert_all(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    id_col = "Image ID" if "Image ID" in df.columns else "Image Index"
    df["exam"] = df[id_col].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    df["patient"] = df["Patient ID"].astype(int)
    for col in ["Atelectasis", "Effusion", "Pneumothorax", "Cardiomegaly", "Abnormal"]:
        if col in df.columns:
            df[col] = (
                df[col].astype(str).str.strip().str.upper().map({"YES": 1.0, "NO": 0.0})
            )
    return df.set_index("exam")


def _load_expert_four(csv_gz_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_gz_path)
    df = expert_test_rows(df)
    df["exam"] = (
        df["Image Index"].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    )
    df["patient"] = df["Patient ID"].astype(int)
    df["Pneumothorax"] = (
        df["Pneumothorax"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"YES": 1.0, "NO": 0.0})
    )
    df = df.dropna(subset=["Pneumothorax"])
    return df.set_index("exam")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-all-csv", type=Path, required=True)
    parser.add_argument("--expert-four-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-train-shards", type=int, default=6)
    args = parser.parse_args()

    exp810_df = _load_expert_all(args.expert_all_csv)
    exp_four_df = _load_expert_four(args.expert_four_csv)
    # Exclude exp810 patients from exp609 so panels are strictly patient-disjoint
    exp609_df = exp_four_df[
        ~exp_four_df["patient"].isin(set(exp810_df["patient"]))
    ].copy()

    expert_patients = set(exp810_df["patient"]) | set(exp609_df["patient"])
    want_810 = set(exp810_df.index)
    want_609 = set(exp609_df.index)

    exp810_bytes: dict[str, bytes] = {}
    exp609_bytes: dict[str, bytes] = {}

    # Scan test shards for expert images
    for s_idx in range(10):
        fname = f"data/test-{s_idx:05d}-of-00010.parquet"
        p = hf_hub_download(
            repo_id=REPO_ID, filename=fname, revision=REVISION, repo_type="dataset"
        )
        df = pd.read_parquet(p)
        df["exam"] = (
            df["image_id"].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
        )
        m810 = df["exam"].isin(want_810)
        if m810.any():
            for ex, b in zip(df.loc[m810, "exam"], _extract_bytes(df.loc[m810])):
                exp810_bytes[ex] = b
        m609 = df["exam"].isin(want_609)
        if m609.any():
            for ex, b in zip(df.loc[m609, "exam"], _extract_bytes(df.loc[m609])):
                exp609_bytes[ex] = b
        print(
            f"Scanned test shard {s_idx}: exp810={len(exp810_bytes)}, exp609={len(exp609_bytes)}",
            flush=True,
        )

    # Scan train shards (excluding ANY expert-panel patient)
    tr_bytes, tr_y, tr_pat = [], [], []
    for s_idx in range(args.n_train_shards):
        fname = f"data/train-{s_idx:05d}-of-00032.parquet"
        p = hf_hub_download(
            repo_id=REPO_ID, filename=fname, revision=REVISION, repo_type="dataset"
        )
        df = pd.read_parquet(p)
        keep = ~df["patient_id"].astype(int).isin(expert_patients)
        sub = df.loc[keep].reset_index(drop=True)
        tr_bytes.extend(_extract_bytes(sub))
        tr_y.append(_parse_nih_labels(sub))
        tr_pat.append(sub["patient_id"].to_numpy(dtype=np.int64))
        print(f"Loaded train shard {s_idx}: total_kept={len(tr_bytes)}", flush=True)

    all_y = np.concatenate(tr_y, axis=0)
    all_pat = np.concatenate(tr_pat, axis=0)
    unique_pats = np.unique(all_pat)
    rng = np.random.default_rng(42)
    val_pats = set(
        rng.choice(
            unique_pats, size=max(1, int(0.15 * len(unique_pats))), replace=False
        )
    )
    is_val = np.array([p in val_pats for p in all_pat], dtype=bool)
    is_tr = ~is_val
    assert not (set(all_pat[is_tr]) & set(all_pat[is_val]))
    assert not (set(all_pat) & expert_patients)

    ex810_ids = sorted(exp810_bytes.keys())
    ex810_y = np.zeros((len(ex810_ids), 5), dtype=np.float32)
    for i, eid in enumerate(ex810_ids):
        row = exp810_df.loc[eid]
        for j, col in enumerate(TARGET_LABELS):
            v = row[col]
            ex810_y[i, j] = float(v) if pd.notna(v) else 0.0

    ex609_ids = sorted(exp609_bytes.keys())
    ex609_y = np.zeros((len(ex609_ids), 5), dtype=np.float32)
    for i, eid in enumerate(ex609_ids):
        ex609_y[i, 2] = float(exp609_df.loc[eid, "Pneumothorax"])

    args.output.mkdir(parents=True, exist_ok=True)
    tr_idx = np.flatnonzero(is_tr)
    va_idx = np.flatnonzero(is_val)
    torch.save(
        {"bytes": [tr_bytes[i] for i in tr_idx], "y": all_y[tr_idx]},
        args.output / "train.pt",
    )
    torch.save(
        {"bytes": [tr_bytes[i] for i in va_idx], "y": all_y[va_idx]},
        args.output / "val.pt",
    )
    del tr_bytes
    torch.save(
        {"bytes": [exp810_bytes[k] for k in ex810_ids], "y": ex810_y},
        args.output / "exp810.pt",
    )
    torch.save(
        {"bytes": [exp609_bytes[k] for k in ex609_ids], "y": ex609_y},
        args.output / "exp609.pt",
    )
    print(
        f"Saved splits in {args.output}: train={len(tr_idx)}, val={len(va_idx)}, exp810={len(ex810_ids)}, exp609={len(ex609_ids)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
