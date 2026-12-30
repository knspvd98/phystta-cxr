"""Compare CXR models on the NIH expert panels using patient resampling."""

from __future__ import annotations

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
from PIL import Image
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

import argparse
from phystta.safety.cxr_physics_gate import extract_cxr_physics_vector


class _PerClassDualFoundationMILHead(nn.Module):
    def __init__(
        self,
        dino_dim: int = 768,
        vlm_dim: int = 512,
        phys_dim: int = 5,
        num_classes: int = 15,
        attn_dim: int = 256,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, 64), nn.GELU(), nn.Linear(64, dino_dim * 2)
        )
        self.attn_v = nn.Linear(dino_dim, attn_dim)
        self.attn_u = nn.Linear(dino_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, num_classes)
        self.drop = nn.Dropout(0.0)
        self.class_weight = nn.Parameter(torch.empty(num_classes, dino_dim * 2))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.vlm_head = nn.Sequential(
            nn.LayerNorm(vlm_dim), nn.Dropout(0.0), nn.Linear(vlm_dim, num_classes)
        )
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
        w = torch.softmax(self.attn_w(a), dim=1)
        pooled = torch.einsum("bnc,bnd->bcd", w, p_mod)
        cls_exp = cls_mod.unsqueeze(1).expand(-1, self.num_classes, -1)
        feat = self.drop(torch.cat([cls_exp, pooled], dim=-1))
        l_dino = (feat * self.class_weight.unsqueeze(0)).sum(
            dim=-1
        ) + self.class_bias.unsqueeze(0)
        l_vlm = self.vlm_head(vlm_tok)
        mix = torch.sigmoid(self.alpha).unsqueeze(0)
        logits = (1.0 - mix) * l_dino + mix * l_vlm
        return logits


def recall_at_quota(y: np.ndarray, scores: np.ndarray, quota: float) -> float:
    """Recall in top floor(quota * N) slots with proportional tie handling at the boundary."""
    n = len(y)
    k = int(np.floor(quota * n))
    pos = float(y.sum())
    if pos <= 0 or k <= 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    boundary = s_sorted[k - 1]
    strictly_above = s_sorted > boundary
    at_boundary = s_sorted == boundary
    n_above = int(strictly_above.sum())
    rem = k - n_above
    caught = float(y_sorted[strictly_above].sum())
    if rem > 0 and at_boundary.any():
        caught += float(y_sorted[at_boundary].mean()) * rem
    return caught / pos


def paired_patient_bootstrap(
    y: np.ndarray,
    p4: np.ndarray,
    p5: np.ndarray,
    patient_ids: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 175,
    include_queue: bool = False,
) -> dict[str, object]:
    y = np.asarray(y, dtype=np.float64)
    p4 = np.asarray(p4, dtype=np.float64)
    p5 = np.asarray(p5, dtype=np.float64)
    uniq_p, inv = np.unique(patient_ids, return_inverse=True)
    p_to_idx = [np.flatnonzero(inv == i) for i in range(len(uniq_p))]

    out: dict[str, object] = {
        "n": int(len(y)),
        "patients": int(len(uniq_p)),
        "positives": int(y.sum()),
        "v4_auroc": float(roc_auc_score(y, p4)),
        "v5_auroc": float(roc_auc_score(y, p5)),
        "delta_auroc": float(roc_auc_score(y, p5) - roc_auc_score(y, p4)),
        "v4_ap": float(average_precision_score(y, p4)),
        "v5_ap": float(average_precision_score(y, p5)),
        "delta_ap": float(
            average_precision_score(y, p5) - average_precision_score(y, p4)
        ),
        "v4_brier": float(np.mean((p4 - y) ** 2)),
        "v5_brier": float(np.mean((p5 - y) ** 2)),
        "delta_brier": float(np.mean((p5 - y) ** 2) - np.mean((p4 - y) ** 2)),
    }
    if include_queue:
        for q in (0.10, 0.20):
            tag = int(round(q * 100))
            r4 = recall_at_quota(y, p4, q)
            r5 = recall_at_quota(y, p5, q)
            out[f"v4_recall_top{tag}"] = r4
            out[f"v5_recall_top{tag}"] = r5
            out[f"delta_recall_top{tag}"] = r5 - r4

    rng = np.random.default_rng(seed)
    d_auc, d_ap, d_br = [], [], []
    d_q10, d_q20 = [], []
    m = len(uniq_p)
    for _ in range(n_boot):
        draw = rng.integers(0, m, size=m)
        ix = np.concatenate([p_to_idx[i] for i in draw])
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        p4b, p5b = p4[ix], p5[ix]
        d_auc.append(roc_auc_score(yb, p5b) - roc_auc_score(yb, p4b))
        d_ap.append(average_precision_score(yb, p5b) - average_precision_score(yb, p4b))
        d_br.append(float(np.mean((p5b - yb) ** 2) - np.mean((p4b - yb) ** 2)))
        if include_queue:
            d_q10.append(
                recall_at_quota(yb, p5b, 0.10) - recall_at_quota(yb, p4b, 0.10)
            )
            d_q20.append(
                recall_at_quota(yb, p5b, 0.20) - recall_at_quota(yb, p4b, 0.20)
            )

    def _ci(arr: list[float]) -> list[float]:
        return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]

    out["delta_auroc_ci95"] = _ci(d_auc)
    out["delta_ap_ci95"] = _ci(d_ap)
    out["delta_brier_ci95"] = _ci(d_br)
    if include_queue:
        out["delta_recall_top10_ci95"] = _ci(d_q10)
        out["delta_recall_top20_ci95"] = _ci(d_q20)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("expert-all", "expert-four", "v5", "v4", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--v4-head", type=Path)
    parser.add_argument("--shards", type=Path, nargs="+")
    args = parser.parse_args()
    EXP810_CSV, EXP609_CSV = args.expert_all, args.expert_four
    V5_REPLAY_NPZ, OUT_NPZ, OUT_JSON = args.v5, args.v4, args.output
    V4_HEAD_PATH, PARQUET_PATHS = args.v4_head, args.shards
    if not OUT_NPZ.exists() and (not PARQUET_PATHS or not V4_HEAD_PATH):
        parser.error("Provide --shards and --v4-head to compute missing v4 scores")
    t0 = time.monotonic()
    rep5 = np.load(V5_REPLAY_NPZ, allow_pickle=False)
    v5_proba = rep5["v5_proba"]
    v5_classes = [str(c) for c in rep5["classes"]]
    expected_sha = str(rep5["sorted_ids_sha256"])

    e810 = pd.read_csv(EXP810_CSV)
    id_col = "Image ID" if "Image ID" in e810.columns else "Image Index"
    e810["exam"] = e810[id_col].astype(str).str.replace(r"(?i)\.png$", "", regex=True)
    e810["patient"] = e810["Patient ID"].astype(int)
    for col in [
        "Abnormal",
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Pneumothorax",
        "Mass",
        "Nodule",
    ]:
        e810[col] = (
            e810[col].astype(str).str.strip().str.upper().map({"YES": 1.0, "NO": 0.0})
        )
    e810 = e810.set_index("exam")

    ef = pd.read_csv(EXP609_CSV)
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

    all_ids = sorted(set(e810.index) | set(e609.index))
    got_sha = hashlib.sha256("\n".join(all_ids).encode("utf-8")).hexdigest()
    assert got_sha == expected_sha, f"ID SHA mismatch: {got_sha} != {expected_sha}"
    assert len(all_ids) == len(v5_proba) == 1550
    print(f"Verified 1,550 IDs. SHA-256={got_sha[:16]}...", flush=True)

    img_map = {}
    cached = OUT_NPZ.exists()
    if cached:
        print(f"Reusing cached {OUT_NPZ}", flush=True)
        with np.load(OUT_NPZ, allow_pickle=False) as cache:
            if (
                str(cache["sorted_ids_sha256"]) != got_sha
                or list(cache["classes"]) != v5_classes
            ):
                raise ValueError("v4 cache does not match the panel or class order")
            v4_proba = cache["v4_proba"]
    else:
        want = set(all_ids)
        for path in PARQUET_PATHS:
            df = pd.read_parquet(path, columns=["image_id", "image"])
            for eid, image in zip(df.image_id, df.image):
                eid = str(eid).removesuffix(".png")
                if eid in want:
                    img_map[eid] = image["bytes"] if isinstance(image, dict) else image
        if set(img_map) != want:
            raise ValueError("Incomplete image collection")
        from open_clip import create_model_from_pretrained
        from transformers import AutoImageProcessor, AutoModel

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(
            f"Running CXR v4 on {device} (fp16 backbones, batch_size=4, head fp32 on CPU)...",
            flush=True,
        )
        proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
        dino = AutoModel.from_pretrained("microsoft/rad-dino")
        vlm, _ = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        if device.type == "mps":
            dino = dino.half().to(device).eval()
            vlm = vlm.half().to(device).eval()
        else:
            dino = dino.to(device).eval()
            vlm = vlm.to(device).eval()

        h_obj = torch.load(V4_HEAD_PATH, map_location="cpu", weights_only=True)
        head = _PerClassDualFoundationMILHead(num_classes=len(h_obj["classes"]))
        head.load_state_dict(h_obj["state_dict"])
        head = head.eval()
        phys_mean = np.asarray(h_obj["phys_mean"], dtype=np.float32)
        phys_std = np.asarray(h_obj["phys_std"], dtype=np.float32)
        platt_cals = h_obj["platt_cals"]
        assert list(h_obj["classes"]) == v5_classes

        d_mean = np.array(proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
        d_std = np.array(proc.image_std, dtype=np.float32).reshape(3, 1, 1)
        v_mean = np.array(
            [0.48145466, 0.4578275, 0.40821073], dtype=np.float32
        ).reshape(3, 1, 1)
        v_std = np.array(
            [0.26862954, 0.26130258, 0.27577711], dtype=np.float32
        ).reshape(3, 1, 1)

        bs = 4
        logits_all = []
        with torch.inference_mode():
            for s in range(0, len(all_ids), bs):
                batch_ids = all_ids[s : s + bs]
                x518_l, x224_l, u_l = [], [], []
                for eid in batch_ids:
                    im_g = Image.open(io.BytesIO(img_map[eid])).convert("L")
                    u_l.append(extract_cxr_physics_vector(np.asarray(im_g)))
                    im_rgb = im_g.convert("RGB")
                    a518 = (
                        np.asarray(
                            im_rgb.resize((518, 518), Image.BICUBIC), dtype=np.float32
                        ).transpose(2, 0, 1)
                        / 255.0
                        - d_mean
                    ) / d_std
                    a224 = (
                        np.asarray(
                            im_rgb.resize((224, 224), Image.BICUBIC), dtype=np.float32
                        ).transpose(2, 0, 1)
                        / 255.0
                        - v_mean
                    ) / v_std
                    x518_l.append(a518)
                    x224_l.append(a224)

                x518 = torch.from_numpy(np.stack(x518_l))
                x224 = torch.from_numpy(np.stack(x224_l))
                if device.type == "mps":
                    x518 = x518.half().to(device)
                    x224 = x224.half().to(device)
                else:
                    x518 = x518.to(device)
                    x224 = x224.to(device)
                u_std = ((np.stack(u_l) - phys_mean) / phys_std).astype(np.float32)
                ut = torch.from_numpy(u_std)

                tok = dino(pixel_values=x518).last_hidden_state.float().cpu()
                v = vlm.encode_image(x224).float().cpu()
                del x518, x224

                c = tok[:, 0, :]
                p = tok[:, 1:, :].transpose(1, 2).reshape(len(batch_ids), 768, 37, 37)
                p12 = F.adaptive_avg_pool2d(p, (12, 12)).flatten(2).transpose(1, 2)
                v = v / v.norm(dim=-1, keepdim=True)
                lg = head(c, p12, v, ut)
                logits_all.append(lg.numpy())
                if device.type == "mps" and (s // bs + 1) % 10 == 0:
                    torch.mps.empty_cache()
                if (s // bs + 1) % 25 == 0 or s + bs >= len(all_ids):
                    print(
                        f"  CXR v4 inferred {min(s + bs, len(all_ids))}/1550 ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

        logits_np = np.concatenate(logits_all, axis=0).astype(np.float64)
        v4_proba = np.empty_like(logits_np)
        for ci, cal in enumerate(platt_cals):
            v4_proba[:, ci] = expit(cal["a"] * logits_np[:, ci] + cal["b"])
        np.savez_compressed(
            OUT_NPZ,
            v4_proba=v4_proba,
            classes=np.array(v5_classes),
            sorted_ids_sha256=got_sha,
        )
        print(f"Saved {OUT_NPZ}", flush=True)

    for scores in (v4_proba, v5_proba):
        if scores.shape != (len(all_ids), len(v5_classes)) or not np.all(
            (scores >= 0) & (scores <= 1)
        ):
            raise ValueError("Invalid probability matrix")
    id_to_row = {eid: i for i, eid in enumerate(all_ids)}
    idx810 = np.array([id_to_row[eid] for eid in e810.index], dtype=int)
    p810 = e810["patient"].to_numpy()
    idx609 = np.array([id_to_row[eid] for eid in e609.index], dtype=int)
    p609 = e609["patient"].to_numpy()

    results = {
        "sorted_ids_sha256": got_sha,
        "v4_head_sha256": hashlib.sha256(V4_HEAD_PATH.read_bytes()).hexdigest()
        if V4_HEAD_PATH and not cached
        else None,
        "v4_replay_sha256": hashlib.sha256(OUT_NPZ.read_bytes()).hexdigest(),
        "v5_replay_sha256": hashlib.sha256(V5_REPLAY_NPZ.read_bytes()).hexdigest(),
        "bootstrap_draws": 4000,
        "bootstrap_unit": "patient_cluster",
        "exp810": {},
        "exp609": {},
    }

    for col in [
        "Abnormal",
        "Effusion",
        "Cardiomegaly",
        "Atelectasis",
        "Pneumothorax",
        "Mass",
        "Nodule",
    ]:
        ci = v5_classes.index(col)
        y = e810[col].to_numpy(dtype=np.float64)
        m = ~np.isnan(y)
        results["exp810"][col] = paired_patient_bootstrap(
            y[m],
            v4_proba[idx810[m], ci],
            v5_proba[idx810[m], ci],
            p810[m],
            include_queue=(col in ("Pneumothorax", "Abnormal", "Effusion")),
        )

    ci_ptx = v5_classes.index("Pneumothorax")
    results["exp609"]["Pneumothorax"] = paired_patient_bootstrap(
        e609["Pneumothorax"].to_numpy(dtype=np.float64),
        v4_proba[idx609, ci_ptx],
        v5_proba[idx609, ci_ptx],
        p609,
        include_queue=True,
    )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== PAIRED PATIENT-CLUSTERED CXR v4 vs CXR v5 (1,550 EXPERT CXRs) ===")
    for panel in ("exp810", "exp609"):
        print(f"\n--- {panel} ---")
        for col, d in results[panel].items():
            line = (
                f"  {col:13s} AUROC {d['v4_auroc']:.4f} -> {d['v5_auroc']:.4f} "
                f"(Δ={d['delta_auroc']:+.4f} [{d['delta_auroc_ci95'][0]:+.4f}, {d['delta_auroc_ci95'][1]:+.4f}]) | "
                f"AP {d['v4_ap']:.4f} -> {d['v5_ap']:.4f} (Δ={d['delta_ap']:+.4f} [{d['delta_ap_ci95'][0]:+.4f}, {d['delta_ap_ci95'][1]:+.4f}])"
            )
            if "v5_recall_top20" in d:
                line += (
                    f" | Top20% {d['v4_recall_top20'] * 100:.1f}% -> {d['v5_recall_top20'] * 100:.1f}% "
                    f"(Δ={d['delta_recall_top20'] * 100:+.1f}pp [{d['delta_recall_top20_ci95'][0] * 100:+.1f}, {d['delta_recall_top20_ci95'][1] * 100:+.1f}])"
                )
            print(line)


if __name__ == "__main__":
    main()
