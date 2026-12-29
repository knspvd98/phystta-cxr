"""Compare frozen and adapted RAD-DINO with the same spatial head."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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

from phystta.data.cxr_decode import load_cxr_bytes
from phystta.metrics.vindr import local_test, queue

from phystta.safety.cxr_physics_gate import (
    extract_cxr_physics_vector,
    inspect_cxr_physics,
)
from runpod_cxr_v5_lora37 import (
    ALL_15_CLASSES,
    REVISION,
    REPO_ID,
    FullResPerClassMILHead,
    eval_bbox_37x37,
    metrics_ci,
    parse_nih_15,
    sha256_file,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class DeterministicByteCXRDataset(Dataset):
    """Dataset with deterministic per-(epoch, idx) augmentation RNG for exact Frozen vs LoRA parity."""

    def __init__(
        self,
        img_bytes: list[bytes],
        y: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        *,
        augment: bool = False,
        base_seed: int = 42,
    ):
        self.img_bytes = img_bytes
        self.y = y.astype(np.float32)
        self.mean = mean
        self.std = std
        self.augment = augment
        self.base_seed = base_seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.img_bytes)

    def __getitem__(self, idx: int):
        im_g = Image.open(io.BytesIO(self.img_bytes[idx])).convert("L")
        rng = (
            np.random.default_rng(self.base_seed + self.epoch * 1_000_000 + idx)
            if self.augment
            else None
        )
        if rng is not None and rng.random() < 0.5:
            im_g = im_g.transpose(Image.FLIP_LEFT_RIGHT)
        u_phys = extract_cxr_physics_vector(np.asarray(im_g))
        im_rgb = im_g.convert("RGB").resize((518, 518), Image.BICUBIC)
        arr = np.asarray(im_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if rng is not None and rng.random() < 0.4:
            scale = float(rng.uniform(0.88, 1.12))
            arr = np.clip(arr * scale, 0.0, 1.0)
        arr = (arr - self.mean) / self.std
        return (
            torch.from_numpy(arr),
            torch.from_numpy(u_phys),
            torch.from_numpy(self.y[idx]),
        )


def apply_platt(logits: np.ndarray, cals: list[dict[str, float]]) -> np.ndarray:
    out = np.empty_like(logits, dtype=np.float64)
    for c, cal in enumerate(cals):
        out[:, c] = expit(cal["a"] * logits[:, c] + cal["b"])
    return out


def train_one_condition(
    *,
    mode: str,
    tr_ds: DeterministicByteCXRDataset,
    va_loader: DataLoader,
    all_y_va: np.ndarray,
    init_head_path: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
):
    assert mode in ("frozen", "lora")
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()

    backbone = AutoModel.from_pretrained("microsoft/rad-dino")
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            layers_to_transform=list(range(6, 12)),
        )
        backbone = get_peft_model(backbone, lora_cfg).to(device)
        params = [
            {
                "params": [p for p in backbone.parameters() if p.requires_grad],
                "lr": 3e-5,
            }
        ]
    else:
        for p in backbone.parameters():
            p.requires_grad = False
        backbone = backbone.to(device).eval()
        params = []

    head = FullResPerClassMILHead(embed_dim=768, phys_dim=5, num_classes=15)
    head.load_state_dict(
        torch.load(init_head_path, map_location="cpu", weights_only=True)
    )
    head = head.to(device)
    params.append({"params": head.parameters(), "lr": 4e-4})

    dl_gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=dl_gen,
        num_workers=8,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=4,
    )

    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(params, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    def predict_loader(loader: DataLoader, return_attn: bool = False):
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

    first_batch_sha = None
    best_ap = -1.0
    ckpt_p = out_dir / f"step3_{mode}_37x37_best.pt"
    for ep in range(1, epochs + 1):
        tr_ds.epoch = ep
        if mode == "lora":
            backbone.train()
        head.train()
        for b_idx, (xb, up, yb) in enumerate(tr_loader):
            if ep == 1 and b_idx == 0:
                first_batch_sha = digest(xb.numpy().tobytes() + yb.numpy().tobytes())
            xb, up, yb = (
                xb.to(device, non_blocking=True),
                up.to(device, non_blocking=True),
                yb.to(device, non_blocking=True),
            )
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if mode == "frozen":
                    with torch.no_grad():
                        tok = backbone(pixel_values=xb).last_hidden_state
                else:
                    tok = backbone(pixel_values=xb).last_hidden_state
                lg, _ = head(tok[:, 0, :], tok[:, 1:, :], up)
                loss = crit(lg.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 2.0
            )
            opt.step()
        sched.step()
        vlg = predict_loader(va_loader)
        vp = expit(vlg)
        map5 = float(
            np.mean(
                [
                    average_precision_score(all_y_va[:, k], vp[:, k])
                    for k in (0, 1, 2, 7, 14)
                ]
            )
        )
        print(
            f"[{mode}] Epoch {ep:02d}/{epochs} ({time.monotonic() - t0:.1f}s): val_key5_macro_ap={map5:.4f} (best={max(best_ap, map5):.4f})",
            flush=True,
        )
        if map5 > best_ap:
            best_ap = map5
            obj = {"head_state": head.cpu().state_dict(), "classes": ALL_15_CLASSES}
            if mode == "lora":
                obj["lora_state"] = {
                    k: v.cpu() for k, v in backbone.state_dict().items() if "lora_" in k
                }
            torch.save(obj, ckpt_p)
            head.to(device)

    best = torch.load(ckpt_p, map_location=device, weights_only=False)
    head.load_state_dict(best["head_state"])
    if mode == "lora":
        backbone.load_state_dict(best["lora_state"], strict=False)
    backbone.eval()
    head.eval()

    va_lg = predict_loader(va_loader)
    platt_cals = []
    for c in range(15):
        yc = all_y_va[:, c].astype(int)
        if 0 < yc.sum() < len(yc):
            lr = LogisticRegression(C=1.0, solver="lbfgs").fit(
                va_lg[:, c].reshape(-1, 1), yc
            )
            platt_cals.append(
                {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
            )
        else:
            platt_cals.append({"a": 1.0, "b": 0.0})
    best["platt_cals"] = platt_cals
    torch.save(best, ckpt_p)

    return (
        backbone,
        head,
        platt_cals,
        best_ap,
        ckpt_p,
        predict_loader,
        first_batch_sha,
        time.monotonic() - t0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vindr-root", type=Path, required=True)
    parser.add_argument("--expert-all-csv", type=Path, required=True)
    parser.add_argument("--expert-four-csv", type=Path, required=True)
    parser.add_argument("--bbox-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-train-shards", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    t0 = time.monotonic()

    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    d_mean = np.array(proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
    d_std = np.array(proc.image_std, dtype=np.float32).reshape(3, 1, 1)

    e810 = pd.read_csv(args.expert_all_csv)
    id_col = "Image ID" if "Image ID" in e810.columns else "Image Index"
    e810["exam"] = e810[id_col].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    e810["patient"] = e810["Patient ID"].astype(int)
    for col in ["Atelectasis", "Effusion", "Pneumothorax", "Cardiomegaly", "Abnormal"]:
        e810[col] = (
            e810[col].astype(str).str.strip().str.upper().map({"YES": 1.0, "NO": 0.0})
        )
    e810 = e810.set_index("exam")

    if args.expert_four_csv is not None:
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
        wsets = [(set(e810.index), ex810_b), (want_bbox, bbox_b)]
        if len(e609) > 0:
            wsets.append((set(e609.index), ex609_b))
        for wset, outd in wsets:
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
    all_y = np.concatenate(tr_y, axis=0)
    all_pid = np.concatenate(tr_pid, axis=0)
    uniq_p = np.unique(all_pid)
    rng = np.random.default_rng(args.seed)
    val_p = set(rng.choice(uniq_p, size=int(0.10 * len(uniq_p)), replace=False))
    is_val = np.array([pid in val_p for pid in all_pid], dtype=bool)
    tr_ix = np.flatnonzero(~is_val)
    va_ix = np.flatnonzero(is_val)
    print(
        f"NIH split: train={len(tr_ix)}, val={len(va_ix)}, exp810={len(ex810_b)}, exp609={len(ex609_b)}, bbox={len(bbox_b)}",
        flush=True,
    )

    tr_ds = DeterministicByteCXRDataset(
        [tr_b[i] for i in tr_ix],
        all_y[tr_ix],
        d_mean,
        d_std,
        augment=True,
        base_seed=args.seed,
    )
    va_ds = DeterministicByteCXRDataset(
        [tr_b[i] for i in va_ix],
        all_y[va_ix],
        d_mean,
        d_std,
        augment=False,
        base_seed=args.seed,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    # Initialize both arms from the same head.
    torch.manual_seed(args.seed)
    init_head_path = args.output_dir / "init_head.pt"
    init_head = FullResPerClassMILHead(embed_dim=768, phys_dim=5, num_classes=15)
    torch.save(init_head.state_dict(), init_head_path)
    init_head_sha = sha256_file(init_head_path)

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
        DeterministicByteCXRDataset(
            [ex810_b[k] for k in ex810_ids], y810, d_mean, d_std
        ),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=4,
    )
    l609_loader = (
        None
        if len(ex609_ids) == 0
        else DataLoader(
            DeterministicByteCXRDataset(
                [ex609_b[k] for k in ex609_ids], y609, d_mean, d_std
            ),
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=4,
        )
    )
    lbx_loader = DataLoader(
        DeterministicByteCXRDataset(
            [bbox_b[k] for k in bbox_ids], np.zeros((len(bbox_ids), 15)), d_mean, d_std
        ),
        batch_size=16,
        shuffle=False,
        num_workers=4,
    )

    res_conds = {}
    models_eval = {}
    first_batch_shas = {}
    pred_fns = {}
    for mode in ("frozen", "lora"):
        bb, hd, pcals, best_ap, ckpt_p, pred_fn, fb_sha, train_sec = (
            train_one_condition(
                mode=mode,
                tr_ds=tr_ds,
                va_loader=va_loader,
                all_y_va=all_y[va_ix],
                init_head_path=init_head_path,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                out_dir=args.output_dir,
            )
        )
        first_batch_shas[mode] = fb_sha
        pred_fns[mode] = pred_fn
        p810 = apply_platt(pred_fn(l810_loader), pcals)
        cond_rep = {
            "train_seconds": train_sec,
            "best_val_key5_macro_ap": best_ap,
            "ckpt_sha256": sha256_file(ckpt_p),
            "exp810_abnormal": metrics_ci(y810[:, 14], p810[:, 14]),
            "exp810_effusion": metrics_ci(y810[:, 2], p810[:, 2]),
            "exp810_cardiomegaly": metrics_ci(y810[:, 1], p810[:, 1]),
            "exp810_atelectasis": metrics_ci(y810[:, 0], p810[:, 0]),
            "exp810_pneumothorax": metrics_ci(y810[:, 7], p810[:, 7]),
        }
        if l609_loader is not None:
            p609 = apply_platt(pred_fn(l609_loader), pcals)
            cond_rep["exp609_pneumothorax"] = metrics_ci(y609[:, 7], p609[:, 7])
        res_conds[mode] = cond_rep
        models_eval[mode] = (bb, hd, pcals)

    assert first_batch_shas["frozen"] == first_batch_shas["lora"], (
        f"Batch parity mismatch: {first_batch_shas}"
    )
    print(
        f"Matching first batch init_head_sha={init_head_sha[:16]}, first_batch_sha={first_batch_shas['frozen'][:16]}",
        flush=True,
    )

    files, test, read_verified = local_test(args.vindr_root)

    run_hash = digest(
        json.dumps(
            {
                "weights": {k: v["ckpt_sha256"] for k, v in res_conds.items()},
                "code": [
                    sha256_file(p)
                    for p in (
                        Path(__file__),
                        Path(__file__).with_name("runpod_cxr_v5_lora37.py"),
                        Path(load_cxr_bytes.__code__.co_filename),
                        Path(inspect_cxr_physics.__code__.co_filename),
                    )
                ],
                "base": sha256_file(
                    Path(
                        hf_hub_download(
                            "microsoft/rad-dino",
                            "model.safetensors",
                            local_files_only=True,
                        )
                    )
                ),
            },
            sort_keys=True,
        ).encode()
    )

    def fetch_prep(name: str):
        raw = read_verified(name)
        study = load_cxr_bytes(raw, name)
        arr = study.image_u8
        gate = inspect_cxr_physics(arr)
        u_raw = extract_cxr_physics_vector(arr)
        im_rgb = Image.fromarray(arr).convert("RGB")
        x518 = (
            np.asarray(
                im_rgb.resize((518, 518), Image.BICUBIC), dtype=np.float32
            ).transpose(2, 0, 1)
            / 255.0
            - d_mean
        ) / d_std
        return {
            "run": run_hash,
            "id": Path(name).stem,
            "source": files[name],
            "gate": gate["status"],
            "pixels": digest(arr.tobytes()),
            "x518": x518,
            "u_raw": u_raw,
        }

    partial_jsonl = args.output_dir / "step3_vindr_partial.jsonl"
    cached_rows: dict[str, dict] = {}
    if partial_jsonl.exists():
        for line in partial_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("run") != run_hash or r.get("source") != files.get(
                    "test/" + r["id"] + ".dicom"
                ):
                    raise ValueError("Cached predictions do not match the current run")
                cached_rows[r["id"]] = r
        print(f"Resuming VinDr from {len(cached_rows)} saved predictions", flush=True)

    todo_names = [n for n in test if Path(n).stem not in cached_rows]
    bs = 16
    with ThreadPoolExecutor(max_workers=20) as pool, partial_jsonl.open("a") as jf:
        pending = deque()
        it = iter(todo_names)
        for _ in range(48):
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(fetch_prep, nxt))

        batch_buf = []
        done_cnt = len(cached_rows)
        while pending:
            fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(fetch_prep, nxt))
            batch_buf.append(fut.result())
            if len(batch_buf) < bs and pending:
                continue

            x518_t = torch.from_numpy(np.stack([x["x518"] for x in batch_buf])).to(
                device
            )
            u_t = torch.from_numpy(np.stack([x["u_raw"] for x in batch_buf])).to(device)
            probs_by_mode = {}
            with torch.inference_mode():
                for mode in ("frozen", "lora"):
                    bb, hd, pcals = models_eval[mode]
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        tok = bb(pixel_values=x518_t).last_hidden_state
                        lg, _ = hd(tok[:, 0, :], tok[:, 1:, :], u_t)
                    probs_by_mode[mode] = apply_platt(lg.float().cpu().numpy(), pcals)
            for j, item in enumerate(batch_buf):
                row = {
                    "run": run_hash,
                    "id": item["id"],
                    "source": item["source"],
                    "gate": item["gate"],
                    "pixels": item["pixels"],
                }
                for mode in ("frozen", "lora"):
                    row[mode] = {
                        c: float(probs_by_mode[mode][j, ci])
                        for ci, c in enumerate(ALL_15_CLASSES)
                    }
                jf.write(json.dumps(row, allow_nan=False) + "\n")
                cached_rows[row["id"]] = row
            jf.flush()
            done_cnt += len(batch_buf)
            batch_buf.clear()
            if done_cnt % 300 < bs or done_cnt == len(test):
                print(
                    f"VinDr ablation eval: {done_cnt}/{len(test)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    vindr_rows = [cached_rows[Path(n).stem] for n in test]
    frozen_pred_p = args.output_dir / "step3_vindr_predictions.json"
    frozen_pred_p.write_text(json.dumps(vindr_rows, sort_keys=True, allow_nan=False))
    frozen_pred_sha = sha256_file(frozen_pred_p)
    print(f"Frozen VinDr predictions SHA-256={frozen_pred_sha}", flush=True)

    labels = (
        pd.read_csv(io.BytesIO(read_verified("annotations/image_labels_test.csv")))
        .set_index("image_id")
        .loc[[r["id"] for r in vindr_rows]]
    )
    boxes = pd.read_csv(io.BytesIO(read_verified("annotations/annotations_test.csv")))
    ids = [r["id"] for r in vindr_rows]
    reject = np.array([r["gate"] in ("REJECT", "DECODE_ERROR") for r in vindr_rows])

    vindr_summary = {
        "note": "post_hoc_controlled_ablation_on_vindr_n3000",
        "prediction_sha256": frozen_pred_sha,
        "rejected": int(reject.sum()),
    }
    targets = {
        "Abnormal": 1 - labels["No finding"].to_numpy(),
        "Nodule/Mass": np.isin(
            ids, boxes.loc[boxes.class_name == "Nodule/Mass", "image_id"]
        ).astype(int),
        "Pleural effusion": np.isin(
            ids, boxes.loc[boxes.class_name == "Pleural effusion", "image_id"]
        ).astype(int),
        "Pneumothorax": np.isin(
            ids, boxes.loc[boxes.class_name == "Pneumothorax", "image_id"]
        ).astype(int),
    }
    for lab, y in targets.items():
        entry = {"positives": int(y.sum())}
        scores = {}
        for mode in ("frozen", "lora"):
            sc = np.array(
                [
                    max(r[mode]["Mass"], r[mode]["Nodule"])
                    if lab == "Nodule/Mass"
                    else r[mode]["Effusion" if lab == "Pleural effusion" else lab]
                    for r in vindr_rows
                ]
            )
            scores[mode] = np.where(reject, 2.0, sc)
            entry[mode] = {
                "auc": float(roc_auc_score(y, sc)),
                "ap": float(average_precision_score(y, sc)),
                "brier": float(np.mean((y - sc) ** 2)),
                "recall": queue(y, scores[mode], np.ones((1, len(y)), int))[0].tolist(),
            }
        rng_b = np.random.default_rng(175)
        n_v = len(y)
        draws = []
        for _ in range(100):
            w = rng_b.multinomial(n_v, np.ones(n_v) / n_v, size=100)
            draws.append(queue(y, scores["lora"], w) - queue(y, scores["frozen"], w))
        entry["delta_recall_lora_minus_frozen_ci95"] = np.quantile(
            np.concatenate(draws), [0.025, 0.975], axis=0
        ).tolist()
        vindr_summary[lab] = entry

    # Evaluate the highest-scoring patch against the reference boxes.
    for mode in ("frozen", "lora"):
        _, wbx = pred_fns[mode](lbx_loader, return_attn=True)
        res_conds[mode]["bbox_localization_37x37"] = eval_bbox_37x37(
            wbx.astype(np.float32), bbox_ids, bbox_df
        )

    final_report = {
        "elapsed_seconds": time.monotonic() - t0,
        "train_n": int(len(tr_ix)),
        "val_n": int(len(va_ix)),
        "init_head_sha256": init_head_sha,
        "first_batch_sha256": first_batch_shas,
        "nih_ablation": res_conds,
        "vindr_ablation": vindr_summary,
    }
    (args.output_dir / "step3_ablation_report.json").write_text(
        json.dumps(final_report, indent=2) + "\n"
    )
    print("=== STEP 3 CONTROLLED ABLATION COMPLETE ===", flush=True)
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
