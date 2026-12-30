"""Train the CXR v2 model on NIH ChestX-ray14."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from phystta.data.nih_experts import expert_test_rows
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from phystta.safety.conformal_triage import calibrate_cxr_triage, route_cxr_triage
from phystta.safety.cxr_physics_gate import extract_cxr_physics_vector

REPO_ID = "timm/nih-chest-xray-14"
REVISION = "c1bf579641b3256b4d49924436984b82bee5834d"

# Official timm/nih-chest-xray-14 14 ClassLabel indices + index 14 = Abnormal
NIH_14_CLASSES = [
    "Atelectasis",  # 0
    "Cardiomegaly",  # 1
    "Effusion",  # 2 (HF idx 4 - we map by label_names when available)
    "Infiltration",  # 3
    "Mass",  # 4
    "Nodule",  # 5
    "Pneumonia",  # 6
    "Pneumothorax",  # 7
    "Consolidation",  # 8
    "Edema",  # 9
    "Emphysema",  # 10
    "Fibrosis",  # 11
    "Pleural_Thickening",  # 12
    "Hernia",  # 13
]
ALL_15_CLASSES = NIH_14_CLASSES + ["Abnormal"]
CLASS_TO_IDX = {name: i for i, name in enumerate(NIH_14_CLASSES)}
HF_IDX_TO_NAME = {
    0: "Atelectasis",
    1: "Cardiomegaly",
    2: "Consolidation",
    3: "Edema",
    4: "Effusion",
    5: "Emphysema",
    6: "Fibrosis",
    7: "Hernia",
    8: "Infiltration",
    9: "Mass",
    10: "Nodule",
    11: "Pleural_Thickening",
    12: "Pneumonia",
    13: "Pneumothorax",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "auroc": float("nan"),
            "ap": float("nan"),
            "brier": float("nan"),
        }
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y.astype(np.float64)) ** 2)),
    }


def parse_nih_15_labels(df: pd.DataFrame) -> np.ndarray:
    y = np.zeros((len(df), 15), dtype=np.uint8)
    if "label_names" in df.columns:
        for i, names in enumerate(df["label_names"]):
            found = False
            for raw in names:
                nm = str(raw).strip()
                if nm in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[nm]] = 1
                    found = True
            if found:
                y[i, 14] = 1
        return y
    col = "labels" if "labels" in df.columns else "Finding Labels"
    for i, val in enumerate(df[col]):
        found = False
        if isinstance(val, str):
            for raw in val.split("|"):
                nm = raw.strip()
                if nm in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[nm]] = 1
                    found = True
        else:
            for code in val:
                nm = HF_IDX_TO_NAME.get(int(code))
                if nm is not None and nm in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[nm]] = 1
                    found = True
        if found:
            y[i, 14] = 1
    return y


class AsymmetricFocalLoss(nn.Module):
    """Asymmetric Loss for Multi-Label Classification (Ridnik et al., ICCV 2021)."""

    def __init__(
        self,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (
                1.0 - targets
            )
            loss = loss * torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
        return -loss.mean()


class CachedSpatialMILHead(nn.Module):
    """Gated Attention-MIL over 7x7 RAD-DINO spatial grid + CLS + 5-dim Acquisition FiLM."""

    def __init__(
        self,
        embed_dim: int = 768,
        phys_dim: int = 5,
        num_classes: int = 15,
        attn_dim: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.attn_v = nn.Linear(embed_dim, attn_dim)
        self.attn_u = nn.Linear(embed_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, num_classes)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(embed_dim * 2, num_classes)

    def forward(
        self, cls_tok: torch.Tensor, patches_49: torch.Tensor, u_phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # cls_tok: (B, 768), patches_49: (B, 49, 768), u_phys: (B, 5)
        gb = self.film(self.phys_norm(u_phys))
        dg, beta = gb.chunk(2, dim=-1)
        cls_mod = (1.0 + dg) * cls_tok + beta
        p_mod = (1.0 + dg.unsqueeze(1)) * patches_49 + beta.unsqueeze(1)

        a = torch.tanh(self.attn_v(p_mod)) * torch.sigmoid(
            self.attn_u(p_mod)
        )  # (B, 49, attn_dim)
        w = torch.softmax(
            self.attn_w(a), dim=1
        )  # (B, 49, C) -> per-class attention maps
        # Aggregate pooled context for classifier + mean spatial map
        pooled = torch.einsum("bnc,bnd->bcd", w, p_mod).mean(dim=1)  # (B, 768)
        feat = self.drop(torch.cat([cls_mod, pooled], dim=-1))
        logits = self.cls_head(feat)
        return logits, w  # w: (B, 49, C)


def extract_raddino_cls_and_7x7(
    backbone: nn.Module,
    image_bytes: list[bytes],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass bf16 RAD-DINO extraction: returns fp16 (cls, patches_49, phys_5)."""
    n = len(image_bytes)
    cls_out = np.empty((n, 768), dtype=np.float16)
    pat_out = np.empty((n, 49, 768), dtype=np.float16)
    phys_out = np.empty((n, 5), dtype=np.float32)

    backbone.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            imgs = []
            for j in range(start, end):
                im_g = Image.open(io.BytesIO(image_bytes[j])).convert("L")
                phys_out[j] = extract_cxr_physics_vector(np.asarray(im_g))
                im_rgb = im_g.convert("RGB").resize((518, 518), Image.BICUBIC)
                arr = np.asarray(im_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
                imgs.append((arr - mean) / std)
            xb = torch.from_numpy(np.stack(imgs, axis=0)).to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                out = backbone(pixel_values=xb).last_hidden_state  # (B, 1 + 1369, 768)
                c = out[:, 0, :]
                p = out[:, 1:, :].transpose(1, 2).reshape(len(imgs), 768, 37, 37)
                p7 = (
                    F.adaptive_avg_pool2d(p, (7, 7)).flatten(2).transpose(1, 2)
                )  # (B, 49, 768)
            cls_out[start:end] = c.float().cpu().numpy().astype(np.float16)
            pat_out[start:end] = p7.float().cpu().numpy().astype(np.float16)
    return cls_out, pat_out, phys_out


def load_expert_csvs(expert_all_csv: Path, expert_four_csv: Path):
    e810 = pd.read_csv(expert_all_csv)
    id_col = "Image ID" if "Image ID" in e810.columns else "Image Index"
    e810["exam"] = e810[id_col].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    e810["patient"] = e810["Patient ID"].astype(int)
    for col in ["Atelectasis", "Effusion", "Pneumothorax", "Cardiomegaly", "Abnormal"]:
        if col in e810.columns:
            e810[col] = (
                e810[col]
                .astype(str)
                .str.strip()
                .str.upper()
                .map({"YES": 1.0, "NO": 0.0})
            )
    e810 = e810.set_index("exam")

    ef = pd.read_csv(expert_four_csv)
    ef = expert_test_rows(ef)
    ef["exam"] = (
        ef["Image Index"].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    )
    ef["patient"] = ef["Patient ID"].astype(int)
    ef["Pneumothorax"] = (
        ef["Pneumothorax"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"YES": 1.0, "NO": 0.0})
    )
    ef = ef.dropna(subset=["Pneumothorax"])
    e609 = ef[~ef["patient"].isin(set(e810["patient"]))].set_index("exam")
    return e810, e609


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-all-csv", type=Path, required=True)
    parser.add_argument("--expert-four-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-train-shards", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU on RunPod"
    started = time.monotonic()

    from transformers import AutoImageProcessor, AutoModel

    print("Loading microsoft/rad-dino (MIT)...", flush=True)
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    backbone = AutoModel.from_pretrained("microsoft/rad-dino").to(device)
    backbone.eval()
    mean = np.array(proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(proc.image_std, dtype=np.float32).reshape(3, 1, 1)

    e810_df, e609_df = load_expert_csvs(args.expert_all_csv, args.expert_four_csv)
    expert_patients = set(e810_df["patient"]) | set(e609_df["patient"])
    want_810 = set(e810_df.index)
    want_609 = set(e609_df.index)

    # 1. Extract expert panels from test shards
    ex810_bytes: dict[str, bytes] = {}
    ex609_bytes: dict[str, bytes] = {}
    for s_idx in range(10):
        fname = f"data/test-{s_idx:05d}-of-00010.parquet"
        p = hf_hub_download(
            repo_id=REPO_ID, filename=fname, revision=REVISION, repo_type="dataset"
        )
        df = pd.read_parquet(p)
        df["exam"] = (
            df["image_id"].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
        )
        for ex_set, out_d in ((want_810, ex810_bytes), (want_609, ex609_bytes)):
            m = df["exam"].isin(ex_set)
            if m.any():
                for ex, item in zip(df.loc[m, "exam"], df.loc[m, "image"]):
                    out_d[ex] = item["bytes"] if isinstance(item, dict) else bytes(item)
    print(
        f"Expert images ready: exp810={len(ex810_bytes)}, exp609={len(ex609_bytes)}",
        flush=True,
    )

    ex810_ids = sorted(ex810_bytes.keys())
    c810, p810, u810 = extract_raddino_cls_and_7x7(
        backbone,
        [ex810_bytes[k] for k in ex810_ids],
        mean=mean,
        std=std,
        device=device,
        batch_size=args.batch_size,
    )
    ex609_ids = sorted(ex609_bytes.keys())
    c609, p609, u609 = extract_raddino_cls_and_7x7(
        backbone,
        [ex609_bytes[k] for k in ex609_ids],
        mean=mean,
        std=std,
        device=device,
        batch_size=args.batch_size,
    )

    y810 = np.zeros((len(ex810_ids), 15), dtype=np.float32)
    for i, eid in enumerate(ex810_ids):
        row = e810_df.loc[eid]
        for col, ci in [
            ("Atelectasis", 0),
            ("Cardiomegaly", 1),
            ("Effusion", 2),
            ("Pneumothorax", 7),
            ("Abnormal", 14),
        ]:
            v = row[col]
            y810[i, ci] = float(v) if pd.notna(v) else 0.0
    y609 = np.zeros((len(ex609_ids), 15), dtype=np.float32)
    for i, eid in enumerate(ex609_ids):
        y609[i, 7] = float(e609_df.loc[eid, "Pneumothorax"])

    # 2. Stream ALL 32 train shards in 1 bf16 pass, caching CLS + 7x7 + phys to disk per shard
    cache_dir = args.output_dir / "nih_feat_cache"
    cache_dir.mkdir(exist_ok=True)
    cls_list, pat_list, phys_list, y_list, patid_list = [], [], [], [], []
    for s_idx in range(args.n_train_shards):
        cfile = cache_dir / f"shard_{s_idx:02d}.npz"
        if not cfile.exists():
            fname = f"data/train-{s_idx:05d}-of-00032.parquet"
            p = hf_hub_download(
                repo_id=REPO_ID, filename=fname, revision=REVISION, repo_type="dataset"
            )
            df = pd.read_parquet(p)
            keep = ~df["patient_id"].astype(int).isin(expert_patients)
            sub = df.loc[keep].reset_index(drop=True)
            b_list = [
                it["bytes"] if isinstance(it, dict) else bytes(it)
                for it in sub["image"]
            ]
            cs, ps, us = extract_raddino_cls_and_7x7(
                backbone, b_list, mean, std, device, batch_size=args.batch_size
            )
            ys = parse_nih_15_labels(sub)
            pids = sub["patient_id"].to_numpy(dtype=np.int64)
            np.savez(cfile, cls=cs, pat=ps, phys=us, y=ys, pid=pids)
            # Clean raw parquet cache immediately to stay light on disk
            try:
                Path(p).unlink()
            except Exception:
                pass
        d = np.load(cfile)
        cls_list.append(d["cls"])
        pat_list.append(d["pat"])
        phys_list.append(d["phys"])
        y_list.append(d["y"])
        patid_list.append(d["pid"])
        if (s_idx + 1) % 4 == 0 or s_idx == args.n_train_shards - 1:
            print(
                f"Cached train shard {s_idx + 1}/{args.n_train_shards} (total={sum(len(x) for x in y_list)})",
                flush=True,
            )

    all_cls = np.concatenate(cls_list, axis=0)
    all_pat = np.concatenate(pat_list, axis=0)
    all_phys = np.concatenate(phys_list, axis=0)
    all_y = np.concatenate(y_list, axis=0).astype(np.float32)
    all_pid = np.concatenate(patid_list, axis=0)
    del cls_list, pat_list, phys_list, y_list, patid_list

    # Patient-disjoint split: 88% train / 12% val
    uniq_pats = np.unique(all_pid)
    rng = np.random.default_rng(args.seed)
    val_pats = set(
        rng.choice(uniq_pats, size=max(1, int(0.12 * len(uniq_pats))), replace=False)
    )
    is_val = np.array([p in val_pats for p in all_pid], dtype=bool)
    is_tr = ~is_val
    assert not (set(all_pid[is_tr]) & set(all_pid[is_val]))
    assert not (set(all_pid) & expert_patients)

    # Free backbone GPU memory before fast head training
    del backbone
    torch.cuda.empty_cache()

    print(
        f"Training 15-task ASL CachedSpatialMILHead on train={is_tr.sum()}, val={is_val.sum()}...",
        flush=True,
    )
    torch.manual_seed(args.seed)
    head = CachedSpatialMILHead(
        embed_dim=768, phys_dim=5, num_classes=15, attn_dim=256, dropout=0.25
    ).to(device)
    criterion = AsymmetricFocalLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-5
    )

    # Standardize physics vector on train split
    p_mean = all_phys[is_tr].mean(axis=0, keepdims=True)
    p_std = np.maximum(all_phys[is_tr].std(axis=0, keepdims=True), 1e-5)
    all_phys_s = ((all_phys - p_mean) / p_std).astype(np.float32)
    u810_s = ((u810 - p_mean) / p_std).astype(np.float32)
    u609_s = ((u609 - p_mean) / p_std).astype(np.float32)

    tr_ix = np.flatnonzero(is_tr)
    va_ix = np.flatnonzero(is_val)
    best_val_ap = -1.0
    head_ckpt = args.output_dir / "cxr_v2_raddino_asl_head.pt"

    def predict_cached(c_arr, p_arr, u_arr, bs=512):
        head.eval()
        logits_l, attn_l = [], []
        with torch.inference_mode():
            for s in range(0, len(c_arr), bs):
                e = min(s + bs, len(c_arr))
                cb = torch.from_numpy(c_arr[s:e].astype(np.float32)).to(device)
                pb = torch.from_numpy(p_arr[s:e].astype(np.float32)).to(device)
                ub = torch.from_numpy(u_arr[s:e]).to(device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg, w = head(cb, pb, ub)
                logits_l.append(lg.float().cpu().numpy())
                attn_l.append(w.float().cpu().numpy())
        return np.concatenate(logits_l, axis=0), np.concatenate(attn_l, axis=0)

    bs_tr = 256
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = rng.permutation(tr_ix)
        for s in range(0, len(perm), bs_tr):
            idx = perm[s : s + bs_tr]
            cb = torch.from_numpy(all_cls[idx].astype(np.float32)).to(device)
            pb = torch.from_numpy(all_pat[idx].astype(np.float32)).to(device)
            ub = torch.from_numpy(all_phys_s[idx]).to(device)
            yb = torch.from_numpy(all_y[idx]).to(device)
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                lg, _ = head(cb, pb, ub)
                loss = criterion(lg.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()
        if epoch % 2 == 0 or epoch == args.epochs:
            vlg, _ = predict_cached(all_cls[va_ix], all_pat[va_ix], all_phys_s[va_ix])
            vp = 1.0 / (1.0 + np.exp(-vlg))
            # Macro AP across the 5 key clinical endpoints (Atelectasis, Cardiomegaly, Effusion, Pneumothorax, Abnormal)
            key_idx = [0, 1, 2, 7, 14]
            macro_ap = float(
                np.mean(
                    [
                        average_precision_score(all_y[va_ix, k], vp[:, k])
                        for k in key_idx
                    ]
                )
            )
            print(
                f"Epoch {epoch:02d}/{args.epochs}: val_key5_macro_ap={macro_ap:.4f}",
                flush=True,
            )
            if macro_ap > best_val_ap:
                best_val_ap = macro_ap
                torch.save(
                    {
                        "state_dict": head.state_dict(),
                        "classes": ALL_15_CLASSES,
                        "phys_mean": p_mean.squeeze(0).tolist(),
                        "phys_std": p_std.squeeze(0).tolist(),
                        "train_n": int(is_tr.sum()),
                        "val_n": int(is_val.sum()),
                    },
                    head_ckpt,
                )

    best_obj = torch.load(head_ckpt, map_location=device, weights_only=False)
    head.load_state_dict(best_obj["state_dict"])

    va_lg, _ = predict_cached(all_cls[va_ix], all_pat[va_ix], all_phys_s[va_ix])
    l810, w810 = predict_cached(c810, p810, u810_s)
    l609, w609 = predict_cached(c609, p609, u609_s)
    pr810 = 1.0 / (1.0 + np.exp(-l810))
    pr609 = 1.0 / (1.0 + np.exp(-l609))

    # Fixed 3-zone Conformal Triage calibrated on large patient-disjoint NIH val
    lock_abn = calibrate_cxr_triage(
        va_lg[:, 14],
        all_y[va_ix, 14],
        alpha_fnr=0.02,
        min_positives_for_crc=150,
        urgent_quantile_neg=0.90,
    )
    triage_810 = route_cxr_triage(l810[:, 14], lock_abn)
    safe_norm = triage_810["routes"] == "SAFE_NORMAL"
    exp_abn = y810[:, 14].astype(bool)

    (args.output_dir / "cxr_v2_conformal_lock.json").write_text(
        json.dumps(lock_abn.to_dict(), indent=2) + "\n"
    )

    report = {
        "elapsed_seconds": time.monotonic() - started,
        "shards_used": args.n_train_shards,
        "train_n": int(is_tr.sum()),
        "val_n": int(is_val.sum()),
        "best_val_key5_macro_ap": best_val_ap,
        "head_ckpt_sha256": sha256_file(head_ckpt),
        "exp810_atelectasis": compute_binary_metrics(y810[:, 0], pr810[:, 0]),
        "exp810_cardiomegaly": compute_binary_metrics(y810[:, 1], pr810[:, 1]),
        "exp810_effusion": compute_binary_metrics(y810[:, 2], pr810[:, 2]),
        "exp810_abnormal": compute_binary_metrics(y810[:, 14], pr810[:, 14]),
        "exp609_pneumothorax": compute_binary_metrics(y609[:, 7], pr609[:, 7]),
        "conformal_safe_normal": {
            "safe_normal_fraction": float(np.mean(safe_norm)),
            "normal_cleared_fraction": float(np.mean(safe_norm[~exp_abn]))
            if (~exp_abn).any()
            else 0.0,
            "abnormal_sensitivity": float(1.0 - np.mean(safe_norm[exp_abn]))
            if exp_abn.any()
            else 1.0,
            "urgent_rate": float(np.mean(triage_810["routes"] == "URGENT")),
            "review_rate": float(np.mean(triage_810["routes"] == "REVIEW_REQUIRED")),
            "fnr_ucb95": lock_abn.fnr_upper_bound_95,
        },
        "bbox_localization_note": "Pointing game audit runs separately if NIH BBox_List_2017.csv is staged.",
    }
    (args.output_dir / "phase2_cxr_v2_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Training complete", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
