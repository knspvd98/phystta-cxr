"""Train the CXR v5 lora37 model on NIH ChestX-ray14."""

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
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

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


def parse_nih_15(df: pd.DataFrame) -> np.ndarray:
    y = np.zeros((len(df), 15), dtype=np.float32)
    if "label_names" in df.columns:
        for i, names in enumerate(df["label_names"]):
            found = False
            for raw in names:
                nm = str(raw).strip()
                if nm in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[nm]] = 1.0
                    found = True
            if found:
                y[i, 14] = 1.0
        return y
    col = "labels" if "labels" in df.columns else "Finding Labels"
    for i, val in enumerate(df[col]):
        found = False
        for code in val:
            nm = HF_IDX_TO_NAME.get(int(code))
            if nm is not None and nm in CLASS_TO_IDX:
                y[i, CLASS_TO_IDX[nm]] = 1.0
                found = True
        if found:
            y[i, 14] = 1.0
    return y


class FullResPerClassMILHead(nn.Module):
    """Per-class Gated Attention-MIL directly over ALL 1,369 (37x37) RAD-DINO patches + 5-dim Physics."""

    def __init__(
        self,
        embed_dim: int = 768,
        phys_dim: int = 5,
        num_classes: int = 15,
        attn_dim: int = 192,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, 64), nn.GELU(), nn.Linear(64, embed_dim * 2)
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.attn_v = nn.Linear(embed_dim, attn_dim)
        self.attn_u = nn.Linear(embed_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, num_classes)
        self.drop = nn.Dropout(dropout)
        self.class_weight = nn.Parameter(torch.empty(num_classes, embed_dim * 2))
        nn.init.xavier_uniform_(self.class_weight)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(
        self, cls_tok: torch.Tensor, patches_1369: torch.Tensor, u_phys: torch.Tensor
    ):
        gb = self.film(self.phys_norm(u_phys))
        dg, beta = gb.chunk(2, dim=-1)
        cls_mod = (1.0 + dg) * cls_tok + beta
        p_mod = (1.0 + dg.unsqueeze(1)) * patches_1369 + beta.unsqueeze(1)
        a = torch.tanh(self.attn_v(p_mod)) * torch.sigmoid(self.attn_u(p_mod))
        w = torch.softmax(self.attn_w(a), dim=1)  # (B, 1369, C)
        pooled = torch.einsum("bnc,bnd->bcd", w, p_mod)  # (B, C, D), per class
        cls_exp = cls_mod.unsqueeze(1).expand(-1, self.num_classes, -1)
        feat = self.drop(torch.cat([cls_exp, pooled], dim=-1))
        logits = (feat * self.class_weight.unsqueeze(0)).sum(
            dim=-1
        ) + self.class_bias.unsqueeze(0)
        return logits, w


class ByteCXRDataset(Dataset):
    def __init__(
        self,
        img_bytes: list[bytes],
        y: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
    ):
        self.img_bytes = img_bytes
        self.y = y.astype(np.float32)
        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self) -> int:
        return len(self.img_bytes)

    def __getitem__(self, idx: int):
        im_g = Image.open(io.BytesIO(self.img_bytes[idx])).convert("L")
        if self.augment and np.random.random() < 0.5:
            im_g = im_g.transpose(Image.FLIP_LEFT_RIGHT)
        u_phys = extract_cxr_physics_vector(np.asarray(im_g))
        im_rgb = im_g.convert("RGB").resize((518, 518), Image.BICUBIC)
        arr = np.asarray(im_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if self.augment:
            if np.random.random() < 0.4:
                scale = float(np.random.uniform(0.88, 1.12))
                arr = np.clip(arr * scale, 0.0, 1.0)
        arr = (arr - self.mean) / self.std
        return (
            torch.from_numpy(arr),
            torch.from_numpy(u_phys),
            torch.from_numpy(self.y[idx]),
        )


def eval_bbox_37x37(
    attn_1369_c: np.ndarray, img_ids: list[str], bbox_df: pd.DataFrame
) -> dict[str, object]:
    id_to_ix = {eid: i for i, eid in enumerate(img_ids)}
    hits, energies = [], []
    per_cls: dict[str, list[float]] = {}
    xs = (np.arange(37) + 0.5) / 37.0
    ys = (np.arange(37) + 0.5) / 37.0
    gx, gy = np.meshgrid(xs, ys)
    for _, row in bbox_df.iterrows():
        eid = str(row["Image Index"]).replace(".png", "")
        label = str(row["Finding Label"]).strip()
        if label == "Infiltrate":
            label = "Infiltration"
        if eid not in id_to_ix or label not in CLASS_TO_IDX:
            continue
        grid = attn_1369_c[id_to_ix[eid], :, CLASS_TO_IDX[label]].reshape(37, 37)
        x0, y0 = float(row["Bbox [x"]) / 1024.0, float(row["y"]) / 1024.0
        bw, bh = float(row["w"]) / 1024.0, float(row["h]"]) / 1024.0
        py, px = np.unravel_index(np.argmax(grid), (37, 37))
        cx, cy = (px + 0.5) / 37.0, (py + 0.5) / 37.0
        hit = 1.0 if (x0 <= cx <= x0 + bw and y0 <= cy <= y0 + bh) else 0.0
        hits.append(hit)
        per_cls.setdefault(label, []).append(hit)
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


def metrics_ci(
    y_true: np.ndarray, probs: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    auroc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))
    rng = np.random.default_rng(seed)
    n = len(y)
    aus, aps = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        aus.append(roc_auc_score(yb, p[ix]))
        aps.append(average_precision_score(yb, p[ix]))
    return {
        "n": int(n),
        "positives": int(y.sum()),
        "auroc": auroc,
        "ap": ap,
        "brier": brier,
        "auroc_ci95": [float(np.quantile(aus, 0.025)), float(np.quantile(aus, 0.975))],
        "ap_ci95": [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-all-csv", type=Path, required=True)
    parser.add_argument("--expert-four-csv", type=Path, default=None)
    parser.add_argument("--bbox-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-train-shards", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    started = time.monotonic()
    torch.manual_seed(args.seed)

    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    mean = np.array(proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(proc.image_std, dtype=np.float32).reshape(3, 1, 1)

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

    if args.expert_four_csv is not None:
        ef = pd.read_csv(args.expert_four_csv)
        ef = expert_test_rows(ef)
        id_col_ef = "Image Index" if "Image Index" in ef.columns else "Image ID"
        ef["exam"] = (
            ef[id_col_ef].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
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
    else:
        e609 = pd.DataFrame()
    expert_patients = set(e810["patient"]) | (
        set(e609["patient"]) if len(e609) > 0 else set()
    )

    bbox_df = pd.read_csv(args.bbox_csv)
    want_bbox = set(bbox_df["Image Index"].astype(str).str.replace(".png", ""))

    ex810_b, ex609_b, bbox_b = {}, {}, {}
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
        for wset, outd in (
            (set(e810.index), ex810_b),
            (set(e609.index), ex609_b),
            (want_bbox, bbox_b),
        ):
            m = df["exam"].isin(wset)
            if m.any():
                for ex, it in zip(df.loc[m, "exam"], df.loc[m, "image"]):
                    outd[ex] = it["bytes"] if isinstance(it, dict) else bytes(it)

    tr_b, tr_y, tr_pid = [], [], []
    for s_idx in range(args.n_train_shards):
        p = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"data/train-{s_idx:05d}-of-00032.parquet",
            revision=REVISION,
            repo_type="dataset",
        )
        df = pd.read_parquet(p)
        sub = df.loc[~df["patient_id"].astype(int).isin(expert_patients)].reset_index(
            drop=True
        )
        tr_b.extend(
            [it["bytes"] if isinstance(it, dict) else bytes(it) for it in sub["image"]]
        )
        tr_y.append(parse_nih_15(sub))
        tr_pid.append(sub["patient_id"].to_numpy(dtype=np.int64))
        if (s_idx + 1) % 4 == 0:
            print(
                f"Loaded train shard {s_idx + 1}/{args.n_train_shards} (n={len(tr_b)})",
                flush=True,
            )

    all_y = np.concatenate(tr_y, axis=0)
    all_pid = np.concatenate(tr_pid, axis=0)
    uniq_p = np.unique(all_pid)
    rng = np.random.default_rng(args.seed)
    val_p = set(rng.choice(uniq_p, size=int(0.10 * len(uniq_p)), replace=False))
    is_val = np.array([pid in val_p for pid in all_pid], dtype=bool)
    tr_ix = np.flatnonzero(~is_val)
    va_ix = np.flatnonzero(is_val)
    print(
        f"Split: train={len(tr_ix)}, val={len(va_ix)}, exp810={len(ex810_b)}, exp609={len(ex609_b)}, bbox={len(bbox_b)}",
        flush=True,
    )

    tr_loader = DataLoader(
        ByteCXRDataset([tr_b[i] for i in tr_ix], all_y[tr_ix], mean, std, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    va_loader = DataLoader(
        ByteCXRDataset(
            [tr_b[i] for i in va_ix], all_y[va_ix], mean, std, augment=False
        ),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    ex810_ids = sorted(ex810_b.keys())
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
    ex609_ids = sorted(ex609_b.keys())
    y609 = np.zeros((len(ex609_ids), 15), dtype=np.float32)
    for i, eid in enumerate(ex609_ids):
        y609[i, 7] = float(e609.loc[eid, "Pneumothorax"])
    bbox_ids = sorted(bbox_b.keys())

    l810_loader = DataLoader(
        ByteCXRDataset([ex810_b[k] for k in ex810_ids], y810, mean, std),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=4,
    )
    l609_loader = (
        None
        if len(ex609_ids) == 0
        else DataLoader(
            ByteCXRDataset([ex609_b[k] for k in ex609_ids], y609, mean, std),
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=4,
        )
    )
    lbx_loader = DataLoader(
        ByteCXRDataset(
            [bbox_b[k] for k in bbox_ids], np.zeros((len(bbox_ids), 15)), mean, std
        ),
        batch_size=16,
        shuffle=False,
        num_workers=4,
    )

    # Full-resolution RAD-DINO + Top-6 LoRA (r=16, q_proj/v_proj) + Full 37x37 Per-Class MIL
    from peft import LoraConfig, get_peft_model

    backbone = AutoModel.from_pretrained("microsoft/rad-dino")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        layers_to_transform=list(range(6, 12)),
    )
    backbone = get_peft_model(backbone, lora_cfg).to(device)
    head = FullResPerClassMILHead(embed_dim=768, phys_dim=5, num_classes=15).to(device)

    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in backbone.parameters() if p.requires_grad],
                "lr": 3e-5,
            },
            {"params": head.parameters(), "lr": 4e-4},
        ],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=2e-6
    )

    def predict(loader, return_attn: bool = False):
        backbone.eval()
        head.eval()
        lg_l, w_l = [], []
        with torch.inference_mode():
            for xb, up, _ in loader:
                xb, up = xb.to(device), up.to(device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    tok = backbone(pixel_values=xb).last_hidden_state
                    lg, w = head(tok[:, 0, :], tok[:, 1:, :], up)
                lg_l.append(lg.float().cpu().numpy())
                if return_attn:
                    w_l.append(w.float().cpu().numpy().astype(np.float16))
        return (
            (np.concatenate(lg_l), np.concatenate(w_l))
            if return_attn
            else np.concatenate(lg_l)
        )

    best_ap = -1.0
    ckpt_p = args.output_dir / "cxr_v5_lora37_best.pt"
    for ep in range(1, args.epochs + 1):
        backbone.train()
        head.train()
        for xb, up, yb in tr_loader:
            xb, up, yb = (
                xb.to(device, non_blocking=True),
                up.to(device, non_blocking=True),
                yb.to(device, non_blocking=True),
            )
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                tok = backbone(pixel_values=xb).last_hidden_state
                lg, _ = head(tok[:, 0, :], tok[:, 1:, :], up)
                loss = crit(lg.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 2.0
            )
            opt.step()
        sched.step()
        vlg = predict(va_loader)
        vp = expit(vlg)
        map5 = float(
            np.mean(
                [
                    average_precision_score(all_y[va_ix, k], vp[:, k])
                    for k in (0, 1, 2, 7, 14)
                ]
            )
        )
        print(
            f"Epoch {ep:02d}/{args.epochs}: val_key5_macro_ap={map5:.4f} (best={max(best_ap, map5):.4f})",
            flush=True,
        )
        if map5 > best_ap:
            best_ap = map5
            lora_state = {
                k: v.cpu() for k, v in backbone.state_dict().items() if "lora_" in k
            }
            torch.save(
                {
                    "lora_state": lora_state,
                    "head_state": head.cpu().state_dict(),
                    "classes": ALL_15_CLASSES,
                },
                ckpt_p,
            )
            head.to(device)

    best = torch.load(ckpt_p, map_location=device, weights_only=False)
    head.load_state_dict(best["head_state"])
    backbone.load_state_dict(best["lora_state"], strict=False)

    va_lg = predict(va_loader)
    l810 = predict(l810_loader)
    l609 = (
        predict(l609_loader)
        if l609_loader is not None
        else np.zeros((0, 15), dtype=np.float32)
    )
    _, wbx = predict(lbx_loader, return_attn=True)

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
        if len(l609) > 0:
            pr609[:, c] = expit(a * l609[:, c] + b)

    best["platt_cals"] = platt_cals
    torch.save(best, ckpt_p)

    report = {
        "elapsed_seconds": time.monotonic() - started,
        "train_n": int(len(tr_ix)),
        "val_n": int(len(va_ix)),
        "n_train_shards": int(args.n_train_shards),
        "dataset_repo": REPO_ID,
        "dataset_revision": REVISION,
        "script_sha256": sha256_file(Path(__file__)),
        "expert_all_csv_sha256": sha256_file(args.expert_all_csv),
        "expert_four_csv_sha256": sha256_file(args.expert_four_csv)
        if (args.expert_four_csv and args.expert_four_csv.exists())
        else None,
        "bbox_csv_sha256": sha256_file(args.bbox_csv),
        "best_val_key5_macro_ap": best_ap,
        "ckpt_sha256": sha256_file(ckpt_p),
        "exp810_atelectasis": metrics_ci(y810[:, 0], pr810[:, 0]),
        "exp810_cardiomegaly": metrics_ci(y810[:, 1], pr810[:, 1]),
        "exp810_effusion": metrics_ci(y810[:, 2], pr810[:, 2]),
        "exp810_abnormal": metrics_ci(y810[:, 14], pr810[:, 14]),
        "exp810_pneumothorax": metrics_ci(y810[:, 7], pr810[:, 7])
        if 0 < y810[:, 7].sum() < len(y810)
        else None,
        "exp609_pneumothorax": metrics_ci(y609[:, 7], pr609[:, 7])
        if len(y609) > 0
        else None,
        "bbox_localization_37x37": eval_bbox_37x37(
            wbx.astype(np.float32), bbox_ids, bbox_df
        ),
    }
    (args.output_dir / "phase2_cxr_v5_lora37_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Training complete", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
