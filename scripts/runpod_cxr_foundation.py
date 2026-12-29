"""Train the CXR foundation model on NIH ChestX-ray14."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from phystta.models.foundation_cxr import SpatialPhysicsRADDINO
from phystta.safety.conformal_triage import calibrate_cxr_triage, route_cxr_triage
from phystta.safety.cxr_physics_gate import extract_cxr_physics_vector

TARGET_LABELS = ["Atelectasis", "Effusion", "Pneumothorax", "Cardiomegaly", "Abnormal"]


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


class NIHParquetDataset(Dataset):
    """Streams decoded 518x518 RGB + 5-dim physics vectors from staged NIH image bytes."""

    def __init__(
        self,
        image_bytes: list[bytes],
        labels: np.ndarray,
        mean: list[float],
        std: list[float],
        size: int = 518,
    ):
        self.image_bytes = image_bytes
        self.labels = labels.astype(np.float32)
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.size = size

    def __len__(self) -> int:
        return len(self.image_bytes)

    def __getitem__(self, idx: int):
        im_gray = Image.open(io.BytesIO(self.image_bytes[idx])).convert("L")
        arr_gray = np.asarray(im_gray)
        u_phys = extract_cxr_physics_vector(arr_gray)
        im_rgb = im_gray.convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        arr = np.asarray(im_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - self.mean) / self.std
        return (
            torch.from_numpy(arr),
            torch.from_numpy(u_phys),
            torch.from_numpy(self.labels[idx]),
        )


def predict_loader(
    model: SpatialPhysicsRADDINO, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.inference_mode():
        for xb, up, _ in loader:
            xb, up = xb.to(device), up.to(device)
            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = model(xb, up)["logits"]
            preds.append(logits.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-lora", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-head", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.monotonic()

    # Load pre-built NIH splits in data-dir/nih_splits/{train,val,exp810,exp609}.pt
    splits_dir = args.data_dir / "nih_splits"
    tr_d = torch.load(splits_dir / "train.pt", map_location="cpu", weights_only=False)
    va_d = torch.load(splits_dir / "val.pt", map_location="cpu", weights_only=False)
    ex810_d = torch.load(
        splits_dir / "exp810.pt", map_location="cpu", weights_only=False
    )
    ex609_d = torch.load(
        splits_dir / "exp609.pt", map_location="cpu", weights_only=False
    )
    bundle = {
        "train_bytes": tr_d["bytes"],
        "train_y": tr_d["y"],
        "val_bytes": va_d["bytes"],
        "val_y": va_d["y"],
        "exp810_bytes": ex810_d["bytes"],
        "exp810_y": ex810_d["y"],
        "exp609_bytes": ex609_d["bytes"],
        "exp609_y": ex609_d["y"],
    }
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    mean = list(proc.image_mean)
    std = list(proc.image_std)

    tr_ds = NIHParquetDataset(
        bundle["train_bytes"], bundle["train_y"], mean, std, size=518
    )
    va_ds = NIHParquetDataset(bundle["val_bytes"], bundle["val_y"], mean, std, size=518)
    ex810_ds = NIHParquetDataset(
        bundle["exp810_bytes"], bundle["exp810_y"], mean, std, size=518
    )
    ex609_ds = NIHParquetDataset(
        bundle["exp609_bytes"], bundle["exp609_y"], mean, std, size=518
    )

    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    va_loader = DataLoader(
        va_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    ex810_loader = DataLoader(
        ex810_ds, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    ex609_loader = DataLoader(
        ex609_ds, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    torch.manual_seed(args.seed)
    model = SpatialPhysicsRADDINO(num_classes=len(TARGET_LABELS), commercial=False).to(
        device
    )
    model.freeze_backbone()

    pos_counts = np.maximum(bundle["train_y"].sum(axis=0), 1.0)
    neg_counts = np.maximum(len(bundle["train_y"]) - pos_counts, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            neg_counts / pos_counts, dtype=torch.float32, device=device
        )
    )
    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-3)

    best_va_ap = -1.0
    head_ckpt = args.output_dir / "raddino_head_best.pt"
    if args.resume_head is not None and args.resume_head.exists():
        model.load_state_dict(
            torch.load(args.resume_head, map_location=device, weights_only=True)
        )
        va_logits = predict_loader(model, va_loader, device)
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        best_va_ap = float(
            np.mean(
                [
                    average_precision_score(bundle["val_y"][:, i], va_probs[:, i])
                    for i in range(len(TARGET_LABELS))
                ]
            )
        )
        print(f"Resumed Stage 2A Head: val_macro_ap={best_va_ap:.4f}", flush=True)
    else:
        for epoch in range(1, args.epochs_head + 1):
            model.train()
            for xb, up, yb in tr_loader:
                xb, up, yb = xb.to(device), up.to(device), yb.to(device)
                opt.zero_grad()
                with torch.amp.autocast(
                    device_type=device.type, enabled=(device.type == "cuda")
                ):
                    logits = model(xb, up)["logits"]
                    loss = criterion(logits, yb)
                loss.backward()
                opt.step()
            va_logits = predict_loader(model, va_loader, device)
            va_probs = 1.0 / (1.0 + np.exp(-va_logits))
            va_ap = float(
                np.mean(
                    [
                        average_precision_score(bundle["val_y"][:, i], va_probs[:, i])
                        for i in range(len(TARGET_LABELS))
                    ]
                )
            )
            print(f"Stage 2A Head epoch {epoch}: val_macro_ap={va_ap:.4f}", flush=True)
            if va_ap > best_va_ap:
                best_va_ap = va_ap
                torch.save(model.state_dict(), head_ckpt)
        model.load_state_dict(
            torch.load(head_ckpt, map_location=device, weights_only=True)
        )
    stage2a_810 = 1.0 / (1.0 + np.exp(-predict_loader(model, ex810_loader, device)))
    stage2a_609 = 1.0 / (1.0 + np.exp(-predict_loader(model, ex609_loader, device)))

    # Stage 2B: LoRA r=16 on ViT q_proj/v_proj + Attention-MIL head
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model.backbone = get_peft_model(model.backbone, lora_cfg)
    for p in model.head.parameters():
        p.requires_grad = True
    opt_lora = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": 1e-4,
            },
            {"params": model.head.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-3,
    )
    best_lora_ap = best_va_ap
    lora_ckpt = args.output_dir / "raddino_lora_best.pt"
    torch.save(model.state_dict(), lora_ckpt)

    for epoch in range(1, args.epochs_lora + 1):
        model.train()
        for xb, up, yb in tr_loader:
            xb, up, yb = xb.to(device), up.to(device), yb.to(device)
            opt_lora.zero_grad()
            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = model(xb, up)["logits"]
                loss = criterion(logits, yb)
            loss.backward()
            opt_lora.step()
        va_logits = predict_loader(model, va_loader, device)
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        va_ap = float(
            np.mean(
                [
                    average_precision_score(bundle["val_y"][:, i], va_probs[:, i])
                    for i in range(len(TARGET_LABELS))
                ]
            )
        )
        print(f"Stage 2B LoRA epoch {epoch}: val_macro_ap={va_ap:.4f}", flush=True)
        if va_ap > best_lora_ap:
            best_lora_ap = va_ap
            torch.save(model.state_dict(), lora_ckpt)

    model.load_state_dict(torch.load(lora_ckpt, map_location=device, weights_only=True))
    va_logits = predict_loader(model, va_loader, device)
    l_810 = predict_loader(model, ex810_loader, device)
    l_609 = predict_loader(model, ex609_loader, device)
    p_810 = 1.0 / (1.0 + np.exp(-l_810))
    p_609 = 1.0 / (1.0 + np.exp(-l_609))

    # Conformal triage on Abnormal (index 4) calibrated on patient-disjoint NIH val
    lock = calibrate_cxr_triage(va_logits[:, 4], bundle["val_y"][:, 4], alpha_fnr=0.02)
    triage_810 = route_cxr_triage(l_810[:, 4], lock)
    safe_norm = triage_810["routes"] == "SAFE_NORMAL"
    exp_abn = bundle["exp810_y"][:, 4].astype(bool)

    report = {
        "elapsed_seconds": time.monotonic() - started,
        "train_n": len(tr_ds),
        "val_n": len(va_ds),
        "stage2a_head_only": {
            "exp810_atelectasis": compute_binary_metrics(
                bundle["exp810_y"][:, 0], stage2a_810[:, 0]
            ),
            "exp810_effusion": compute_binary_metrics(
                bundle["exp810_y"][:, 1], stage2a_810[:, 1]
            ),
            "exp609_pneumothorax": compute_binary_metrics(
                bundle["exp609_y"][:, 2], stage2a_609[:, 2]
            ),
        },
        "stage2b_lora": {
            "exp810_atelectasis": compute_binary_metrics(
                bundle["exp810_y"][:, 0], p_810[:, 0]
            ),
            "exp810_effusion": compute_binary_metrics(
                bundle["exp810_y"][:, 1], p_810[:, 1]
            ),
            "exp810_abnormal": compute_binary_metrics(
                bundle["exp810_y"][:, 4], p_810[:, 4]
            ),
            "exp609_pneumothorax": compute_binary_metrics(
                bundle["exp609_y"][:, 2], p_609[:, 2]
            ),
            "conformal_safe_normal": {
                "safe_normal_fraction": float(np.mean(safe_norm)),
                "normal_cleared_fraction": float(np.mean(safe_norm[~exp_abn]))
                if (~exp_abn).any()
                else 0.0,
                "abnormal_sensitivity": float(1.0 - np.mean(safe_norm[exp_abn]))
                if exp_abn.any()
                else 1.0,
            },
        },
        "lora_ckpt_sha256": sha256_file(lora_ckpt),
    }
    (args.output_dir / "phase2_cxr_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
