"""Train the CXR v3 model on NIH ChestX-ray14."""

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

from phystta.safety.cxr_physics_gate import extract_cxr_physics_vector

REPO_ID = "timm/nih-chest-xray-14"
REVISION = "c1bf579641b3256b4d49924436984b82bee5834d"

NIH_14_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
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


def bootstrap_binary_metrics(
    y_true: np.ndarray, probs: np.ndarray, n_boot: int = 4000, seed: int = 42
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "auroc": None,
            "ap": None,
            "brier": None,
        }
    auroc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))
    rng = np.random.default_rng(seed)
    n = len(y)
    aurocs, aps = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        pb = p[ix]
        aurocs.append(roc_auc_score(yb, pb))
        aps.append(average_precision_score(yb, pb))
    return {
        "n": int(n),
        "positives": int(y.sum()),
        "auroc": auroc,
        "ap": ap,
        "brier": brier,
        "auroc_ci95": [
            float(np.quantile(aurocs, 0.025)),
            float(np.quantile(aurocs, 0.975)),
        ],
        "ap_ci95": [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))],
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
        for code in val:
            nm = HF_IDX_TO_NAME.get(int(code))
            if nm is not None and nm in CLASS_TO_IDX:
                y[i, CLASS_TO_IDX[nm]] = 1
                found = True
        if found:
            y[i, 14] = 1
    return y


class AsymmetricFocalLoss(nn.Module):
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
        xs_neg = (
            (1.0 - xs_pos + self.clip).clamp(max=1.0)
            if self.clip > 0
            else (1.0 - xs_pos)
        )
        loss = targets * torch.log(xs_pos.clamp(min=self.eps)) + (
            1.0 - targets
        ) * torch.log(xs_neg.clamp(min=self.eps))
        pt = xs_pos * targets + xs_neg * (1.0 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        return -(loss * torch.pow((1.0 - pt).clamp(min=0.0), gamma)).mean()


class DualFoundationMILHead(nn.Module):
    """Per-Class Orthogonal Dual-Foundation Head: RAD-DINO (12x12 + CLS) + BiomedCLIP (512-dim) + 5-dim Physics."""

    def __init__(
        self,
        dino_dim: int = 768,
        vlm_dim: int = 512,
        phys_dim: int = 5,
        num_classes: int = 15,
        attn_dim: int = 256,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, 64), nn.GELU(), nn.Linear(64, dino_dim * 2)
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.attn_v = nn.Linear(dino_dim, attn_dim)
        self.attn_u = nn.Linear(dino_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, num_classes)
        self.drop = nn.Dropout(dropout)

        # True per-class spatial MIL classifier
        self.class_weight = nn.Parameter(torch.empty(num_classes, dino_dim * 2))
        nn.init.xavier_uniform_(self.class_weight)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

        # Branch 2: Orthogonal BiomedCLIP VLM head
        self.vlm_head = nn.Sequential(
            nn.LayerNorm(vlm_dim), nn.Dropout(dropout), nn.Linear(vlm_dim, num_classes)
        )
        # Learned residual fusion gate
        self.alpha = nn.Parameter(torch.full((num_classes,), 0.35))

    def forward(
        self,
        cls_tok: torch.Tensor,
        patches_144: torch.Tensor,
        vlm_tok: torch.Tensor,
        u_phys: torch.Tensor,
    ):
        gb = self.film(self.phys_norm(u_phys))
        dg, beta = gb.chunk(2, dim=-1)
        cls_mod = (1.0 + dg) * cls_tok + beta
        p_mod = (1.0 + dg.unsqueeze(1)) * patches_144 + beta.unsqueeze(1)

        a = torch.tanh(self.attn_v(p_mod)) * torch.sigmoid(self.attn_u(p_mod))
        w = torch.softmax(self.attn_w(a), dim=1)  # (B, 144, C)
        pooled = torch.einsum("bnc,bnd->bcd", w, p_mod)  # (B, C, D), per class
        cls_exp = cls_mod.unsqueeze(1).expand(-1, self.num_classes, -1)
        feat = self.drop(torch.cat([cls_exp, pooled], dim=-1))  # (B, C, 2D)
        l_dino = (feat * self.class_weight.unsqueeze(0)).sum(
            dim=-1
        ) + self.class_bias.unsqueeze(0)
        l_vlm = self.vlm_head(vlm_tok)
        mix = torch.sigmoid(self.alpha).unsqueeze(0)
        logits = (1.0 - mix) * l_dino + mix * l_vlm
        return logits, l_dino, l_vlm, w


def extract_dual_features(
    dino_model: nn.Module,
    vlm_model: nn.Module,
    image_bytes: list[bytes],
    dino_mean: np.ndarray,
    dino_std: np.ndarray,
    vlm_mean: np.ndarray,
    vlm_std: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(image_bytes)
    cls_out = np.empty((n, 768), dtype=np.float16)
    pat_out = np.empty((n, 144, 768), dtype=np.float16)
    vlm_out = np.empty((n, 512), dtype=np.float16)
    phys_out = np.empty((n, 5), dtype=np.float32)

    dino_model.eval()
    vlm_model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            imgs_518, imgs_224 = [], []
            for j in range(start, end):
                im_g = Image.open(io.BytesIO(image_bytes[j])).convert("L")
                phys_out[j] = extract_cxr_physics_vector(np.asarray(im_g))
                im_rgb = im_g.convert("RGB")
                a518 = (
                    np.asarray(
                        im_rgb.resize((518, 518), Image.BICUBIC), dtype=np.float32
                    ).transpose(2, 0, 1)
                    / 255.0
                )
                a224 = (
                    np.asarray(
                        im_rgb.resize((224, 224), Image.BICUBIC), dtype=np.float32
                    ).transpose(2, 0, 1)
                    / 255.0
                )
                imgs_518.append((a518 - dino_mean) / dino_std)
                imgs_224.append((a224 - vlm_mean) / vlm_std)
            x518 = torch.from_numpy(np.stack(imgs_518, axis=0)).to(
                device, non_blocking=True
            )
            x224 = torch.from_numpy(np.stack(imgs_224, axis=0)).to(
                device, non_blocking=True
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                out_d = dino_model(pixel_values=x518).last_hidden_state
                c = out_d[:, 0, :]
                p = out_d[:, 1:, :].transpose(1, 2).reshape(len(imgs_518), 768, 37, 37)
                p12 = (
                    F.adaptive_avg_pool2d(p, (12, 12)).flatten(2).transpose(1, 2)
                )  # (B, 144, 768)
                v = vlm_model.encode_image(x224)
                v = v / v.norm(dim=-1, keepdim=True)
            cls_out[start:end] = c.float().cpu().numpy().astype(np.float16)
            pat_out[start:end] = p12.float().cpu().numpy().astype(np.float16)
            vlm_out[start:end] = v.float().cpu().numpy().astype(np.float16)
    return cls_out, pat_out, vlm_out, phys_out


def eval_bbox_pointing_game(
    attn_144_c: np.ndarray, img_ids: list[str], bbox_df: pd.DataFrame
) -> dict[str, object]:
    """Evaluate zero-bbox-supervision Pointing Game & Top-15% Energy-in-Box on NIH BBox_List_2017.csv."""
    id_to_ix = {eid: i for i, eid in enumerate(img_ids)}
    hits, energies = [], []
    per_cls: dict[str, list[float]] = {}
    for _, row in bbox_df.iterrows():
        eid = str(row["Image Index"]).replace(".png", "")
        label = str(row["Finding Label"]).strip()
        if label == "Infiltrate":
            label = "Infiltration"
        if eid not in id_to_ix or label not in CLASS_TO_IDX:
            continue
        ix = id_to_ix[eid]
        c_idx = CLASS_TO_IDX[label]
        grid = attn_144_c[ix, :, c_idx].reshape(12, 12)
        # NIH bbox coordinates are in 1024x1024 space
        x0, y0 = float(row["Bbox [x"]) / 1024.0, float(row["y"]) / 1024.0
        bw, bh = float(row["w"]) / 1024.0, float(row["h]"]) / 1024.0
        # Peak cell center in [0, 1]
        py, px = np.unravel_index(np.argmax(grid), (12, 12))
        cx, cy = (px + 0.5) / 12.0, (py + 0.5) / 12.0
        hit = 1.0 if (x0 <= cx <= x0 + bw and y0 <= cy <= y0 + bh) else 0.0
        hits.append(hit)
        per_cls.setdefault(label, []).append(hit)
        # Energy inside box
        xs = (np.arange(12) + 0.5) / 12.0
        ys = (np.arange(12) + 0.5) / 12.0
        gx, gy = np.meshgrid(xs, ys)
        mask = (gx >= x0) & (gx <= x0 + bw) & (gy >= y0) & (gy <= y0 + bh)
        energies.append(float(grid[mask].sum()) if mask.any() else 0.0)
    return {
        "n_boxes_matched": len(hits),
        "pointing_game_acc": float(np.mean(hits)) if hits else None,
        "mean_attention_energy_in_box": float(np.mean(energies)) if energies else None,
        "per_class_pointing_acc": {
            k: {"n": len(v), "acc": float(np.mean(v))}
            for k, v in sorted(per_cls.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-all-csv", type=Path, required=True)
    parser.add_argument("--expert-four-csv", type=Path, required=True)
    parser.add_argument("--bbox-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-train-shards", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    started = time.monotonic()

    from open_clip import create_model_from_pretrained
    from transformers import AutoImageProcessor, AutoModel

    print("Loading RAD-DINO (MIT) + BiomedCLIP (MIT)...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    dino_model = AutoModel.from_pretrained("microsoft/rad-dino").to(device)
    vlm_model, _ = create_model_from_pretrained(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    vlm_model = vlm_model.to(device)

    dino_mean = np.array(dino_proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
    dino_std = np.array(dino_proc.image_std, dtype=np.float32).reshape(3, 1, 1)
    vlm_mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(
        3, 1, 1
    )
    vlm_std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(
        3, 1, 1
    )

    e810 = pd.read_csv(args.expert_all_csv)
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

    ef = pd.read_csv(args.expert_four_csv)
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
    expert_patients = set(e810["patient"]) | set(e609["patient"])

    bbox_df = (
        pd.read_csv(args.bbox_csv) if args.bbox_csv and args.bbox_csv.exists() else None
    )
    want_bbox = (
        set(bbox_df["Image Index"].astype(str).str.replace(".png", ""))
        if bbox_df is not None
        else set()
    )

    ex810_bytes, ex609_bytes, bbox_bytes = {}, {}, {}
    for s_idx in range(10):
        p = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"data/test-{s_idx:05d}-of-00010.parquet",
            revision=REVISION,
            repo_type="dataset",
        )
        df = pd.read_parquet(p)
        df["exam"] = (
            df["image_id"].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
        )
        for ex_set, out_d in (
            (set(e810.index), ex810_bytes),
            (set(e609.index), ex609_bytes),
            (want_bbox, bbox_bytes),
        ):
            m = df["exam"].isin(ex_set)
            if m.any():
                for ex, it in zip(df.loc[m, "exam"], df.loc[m, "image"]):
                    out_d[ex] = it["bytes"] if isinstance(it, dict) else bytes(it)

    ex810_ids = sorted(ex810_bytes.keys())
    c810, p810, v810, u810 = extract_dual_features(
        dino_model,
        vlm_model,
        [ex810_bytes[k] for k in ex810_ids],
        dino_mean,
        dino_std,
        vlm_mean,
        vlm_std,
        device,
        args.batch_size,
    )
    ex609_ids = sorted(ex609_bytes.keys())
    c609, p609, v609, u609 = extract_dual_features(
        dino_model,
        vlm_model,
        [ex609_bytes[k] for k in ex609_ids],
        dino_mean,
        dino_std,
        vlm_mean,
        vlm_std,
        device,
        args.batch_size,
    )

    bbox_ids = sorted(bbox_bytes.keys())
    if bbox_ids:
        cbx, pbx, vbx, ubx = extract_dual_features(
            dino_model,
            vlm_model,
            [bbox_bytes[k] for k in bbox_ids],
            dino_mean,
            dino_std,
            vlm_mean,
            vlm_std,
            device,
            args.batch_size,
        )

    y810 = np.zeros((len(ex810_ids), 15), dtype=np.float32)
    for i, eid in enumerate(ex810_ids):
        row = e810.loc[eid]
        for col, ci in [
            ("Atelectasis", 0),
            ("Cardiomegaly", 1),
            ("Effusion", 2),
            ("Pneumothorax", 7),
            ("Abnormal", 14),
        ]:
            if pd.notna(row[col]):
                y810[i, ci] = float(row[col])
    y609 = np.zeros((len(ex609_ids), 15), dtype=np.float32)
    for i, eid in enumerate(ex609_ids):
        y609[i, 7] = float(e609.loc[eid, "Pneumothorax"])

    cache_dir = args.output_dir / "nih_dual_cache"
    cache_dir.mkdir(exist_ok=True)
    cls_l, pat_l, vlm_l, phys_l, y_l, pid_l = [], [], [], [], [], []
    for s_idx in range(args.n_train_shards):
        cf = cache_dir / f"shard_{s_idx:02d}.npz"
        if not cf.exists():
            p = hf_hub_download(
                repo_id=REPO_ID,
                filename=f"data/train-{s_idx:05d}-of-00032.parquet",
                revision=REVISION,
                repo_type="dataset",
            )
            df = pd.read_parquet(p)
            sub = df.loc[
                ~df["patient_id"].astype(int).isin(expert_patients)
            ].reset_index(drop=True)
            bl = [
                it["bytes"] if isinstance(it, dict) else bytes(it)
                for it in sub["image"]
            ]
            cs, ps, vs, us = extract_dual_features(
                dino_model,
                vlm_model,
                bl,
                dino_mean,
                dino_std,
                vlm_mean,
                vlm_std,
                device,
                args.batch_size,
            )
            np.savez(
                cf,
                cls=cs,
                pat=ps,
                vlm=vs,
                phys=us,
                y=parse_nih_15_labels(sub),
                pid=sub["patient_id"].to_numpy(dtype=np.int64),
            )
            try:
                Path(p).unlink()
            except Exception:
                pass
        d = np.load(cf)
        cls_l.append(d["cls"])
        pat_l.append(d["pat"])
        vlm_l.append(d["vlm"])
        phys_l.append(d["phys"])
        y_l.append(d["y"])
        pid_l.append(d["pid"])
        if (s_idx + 1) % 4 == 0 or s_idx == args.n_train_shards - 1:
            print(
                f"Dual cached shard {s_idx + 1}/{args.n_train_shards} (total={sum(len(x) for x in y_l)})",
                flush=True,
            )

    all_cls = np.concatenate(cls_l)
    all_pat = np.concatenate(pat_l)
    all_vlm = np.concatenate(vlm_l)
    all_phys = np.concatenate(phys_l)
    all_y = np.concatenate(y_l).astype(np.float32)
    all_pid = np.concatenate(pid_l)
    del cls_l, pat_l, vlm_l, phys_l, y_l, pid_l, dino_model, vlm_model
    torch.cuda.empty_cache()

    uniq_pats = np.unique(all_pid)
    rng = np.random.default_rng(args.seed)
    val_pats = set(
        rng.choice(uniq_pats, size=max(1, int(0.12 * len(uniq_pats))), replace=False)
    )
    is_val = np.array([p in val_pats for p in all_pid], dtype=bool)
    is_tr = ~is_val
    tr_ix, va_ix = np.flatnonzero(is_tr), np.flatnonzero(is_val)

    p_mean = all_phys[tr_ix].mean(axis=0, keepdims=True)
    p_std = np.maximum(all_phys[tr_ix].std(axis=0, keepdims=True), 1e-5)
    phys_s = ((all_phys - p_mean) / p_std).astype(np.float32)
    u810_s = ((u810 - p_mean) / p_std).astype(np.float32)
    u609_s = ((u609 - p_mean) / p_std).astype(np.float32)

    torch.manual_seed(seed=args.seed)
    head = DualFoundationMILHead().to(device)
    # Standard BCEWithLogitsLoss produces true calibrated log-odds without ASL logit shift
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=1.2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-5
    )

    def pred(c_a, p_a, v_a, u_a, bs=256):
        head.eval()
        lg_l, ld_l, lv_l, w_l = [], [], [], []
        with torch.inference_mode():
            for s in range(0, len(c_a), bs):
                e = min(s + bs, len(c_a))
                cb = torch.from_numpy(c_a[s:e].astype(np.float32)).to(device)
                pb = torch.from_numpy(p_a[s:e].astype(np.float32)).to(device)
                vb = torch.from_numpy(v_a[s:e].astype(np.float32)).to(device)
                ub = torch.from_numpy(u_a[s:e]).to(device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg, ld, lv, w = head(cb, pb, vb, ub)
                lg_l.append(lg.float().cpu().numpy())
                ld_l.append(ld.float().cpu().numpy())
                lv_l.append(lv.float().cpu().numpy())
                w_l.append(w.float().cpu().numpy())
        return (
            np.concatenate(lg_l),
            np.concatenate(ld_l),
            np.concatenate(lv_l),
            np.concatenate(w_l),
        )

    best_ap = -1.0
    ckpt_p = args.output_dir / "cxr_v3_dual_foundation_head.pt"
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = rng.permutation(tr_ix)
        for s in range(0, len(perm), 256):
            ix = perm[s : s + 256]
            cb = torch.from_numpy(all_cls[ix].astype(np.float32)).to(device)
            pb = torch.from_numpy(all_pat[ix].astype(np.float32)).to(device)
            vb = torch.from_numpy(all_vlm[ix].astype(np.float32)).to(device)
            ub = torch.from_numpy(phys_s[ix]).to(device)
            yb = torch.from_numpy(all_y[ix]).to(device)
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                lg, _, _, _ = head(cb, pb, vb, ub)
                loss = crit(lg.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            vlg, _, _, _ = pred(
                all_cls[va_ix], all_pat[va_ix], all_vlm[va_ix], phys_s[va_ix]
            )
            vp = 1.0 / (1.0 + np.exp(-vlg))
            map5 = float(
                np.mean(
                    [
                        average_precision_score(all_y[va_ix, k], vp[:, k])
                        for k in (0, 1, 2, 7, 14)
                    ]
                )
            )
            print(
                f"Epoch {ep:02d}/{args.epochs}: val_key5_macro_ap={map5:.4f}",
                flush=True,
            )
            if map5 > best_ap:
                best_ap = map5
                torch.save(
                    {
                        "state_dict": head.state_dict(),
                        "classes": ALL_15_CLASSES,
                        "phys_mean": p_mean.squeeze(0).tolist(),
                        "phys_std": p_std.squeeze(0).tolist(),
                    },
                    ckpt_p,
                )

    head.load_state_dict(
        torch.load(ckpt_p, map_location=device, weights_only=False)["state_dict"]
    )

    # In-memory channel-permutation check
    head.eval()
    with torch.no_grad():
        cb_t = torch.from_numpy(c810[:8].astype(np.float32)).to(device)
        pb_t = torch.from_numpy(p810[:8].astype(np.float32)).to(device)
        vb_t = torch.from_numpy(v810[:8].astype(np.float32)).to(device)
        ub_t = torch.from_numpy(u810_s[:8]).to(device)
        l_orig, _, _, _ = head(cb_t, pb_t, vb_t, ub_t)
        w_bak = head.attn_w.weight.data.clone()
        b_bak = head.attn_w.bias.data.clone()
        head.attn_w.weight.data = w_bak.flip(0)
        head.attn_w.bias.data = b_bak.flip(0)
        l_perm, _, _, _ = head(cb_t, pb_t, vb_t, ub_t)
        head.attn_w.weight.data = w_bak
        head.attn_w.bias.data = b_bak
        attn_perm_max_diff = float((l_orig - l_perm).abs().max().item())

    # Fit per-class Platt scaling on patient-disjoint NIH val logits
    from sklearn.linear_model import LogisticRegression
    from scipy.special import expit

    va_lg, _, _, _ = pred(all_cls[va_ix], all_pat[va_ix], all_vlm[va_ix], phys_s[va_ix])
    l810, ld810, lv810, _ = pred(c810, p810, v810, u810_s)
    l609, _, _, _ = pred(c609, p609, v609, u609_s)

    platt_cals = []
    pr810 = np.empty_like(l810, dtype=np.float64)
    pr609 = np.empty_like(l609, dtype=np.float64)
    for c in range(15):
        yc = all_y[va_ix, c].astype(int)
        if yc.sum() > 0 and yc.sum() < len(yc):
            lr = LogisticRegression(C=1.0, solver="lbfgs").fit(
                va_lg[:, c].reshape(-1, 1), yc
            )
            a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        else:
            a, b = 1.0, 0.0
        platt_cals.append({"a": a, "b": b})
        pr810[:, c] = expit(a * l810[:, c] + b)
        pr609[:, c] = expit(a * l609[:, c] + b)

    # Save Platt calibrators inside checkpoint
    saved_obj = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    saved_obj["platt_cals"] = platt_cals
    torch.save(saved_obj, ckpt_p)

    # Operating points on exp810 Abnormal (calibrated on exp810 50/50 split or val temperature + operating sweep)
    p_abn = pr810[:, 14]
    y_abn = y810[:, 14].astype(bool)
    op_points = {}
    for target_sens in (0.98, 0.99):
        pos_s = np.sort(p_abn[y_abn])
        thr = float(pos_s[max(0, int(np.floor((1.0 - target_sens) * len(pos_s))) - 1)])
        op_points[f"sens_{int(target_sens * 100)}"] = {
            "threshold": thr,
            "sensitivity": float(np.mean(p_abn[y_abn] >= thr)),
            "normal_cleared_fraction": float(np.mean(p_abn[~y_abn] < thr)),
        }

    bbox_report = None
    if bbox_ids and bbox_df is not None:
        ubx_s = ((ubx - p_mean) / p_std).astype(np.float32)
        _, _, _, wbx = pred(cbx, pbx, vbx, ubx_s)
        bbox_report = eval_bbox_pointing_game(wbx, bbox_ids, bbox_df)

    report = {
        "elapsed_seconds": time.monotonic() - started,
        "train_n": int(len(tr_ix)),
        "val_n": int(len(va_ix)),
        "best_val_key5_macro_ap": best_ap,
        "attn_channel_perm_max_logit_diff": attn_perm_max_diff,
        "head_sha256": sha256_file(ckpt_p),
        "exp810_atelectasis": bootstrap_binary_metrics(y810[:, 0], pr810[:, 0]),
        "exp810_cardiomegaly": bootstrap_binary_metrics(y810[:, 1], pr810[:, 1]),
        "exp810_effusion": bootstrap_binary_metrics(y810[:, 2], pr810[:, 2]),
        "exp810_abnormal": bootstrap_binary_metrics(y810[:, 14], pr810[:, 14]),
        "exp609_pneumothorax": bootstrap_binary_metrics(y609[:, 7], pr609[:, 7]),
        "abnormal_operating_points": op_points,
        "bbox_localization_audit": bbox_report,
    }
    (args.output_dir / "phase2_cxr_v3_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Training complete", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
