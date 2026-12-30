"""Compare two NIH-trained models on the local VinDr-CXR test split."""

from __future__ import annotations

import hashlib
import io
import json
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.special import expit

from phystta.data.cxr_decode import load_cxr_bytes
from phystta.metrics.vindr import outcomes, local_test
from phystta.safety.cxr_physics_gate import (
    extract_cxr_physics_vector,
    inspect_cxr_physics,
)
from paired_v4_vs_v5_eval import _PerClassDualFoundationMILHead
from runpod_cxr_v5_lora37 import FullResPerClassMILHead, sha256_file
from transformers import AutoImageProcessor, AutoModel
from open_clip import create_model_from_pretrained


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vindr-root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.output
    files, test, read_verified = local_test(args.vindr_root)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required")

    t0 = time.monotonic()
    cache = Path.home() / ".cache/huggingface/hub"
    sources = [
        Path(__file__),
        Path(__file__).with_name("runpod_cxr_v5_lora37.py"),
        Path(__file__).with_name("paired_v4_vs_v5_eval.py"),
        Path(load_cxr_bytes.__code__.co_filename),
        Path(inspect_cxr_physics.__code__.co_filename),
    ]
    for model in ("rad-dino", "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"):
        base = cache / ("models--microsoft--" + model)
        rev = (base / "refs/main").read_text().strip()
        sources.extend(
            sorted(p for p in (base / "snapshots" / rev).glob("*") if p.is_file())
        )
    provenance = {str(p.name): sha256_file(p) for p in sources}
    if (
        provenance.get("model.safetensors")
        != "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae"
    ):
        raise ValueError("RAD-DINO SHA mismatch")

    (folder / "components.json").write_text(json.dumps(provenance, indent=2))
    script_sha = sha256_file(Path(__file__))

    # Load v4 + v5 models onto CUDA
    v4_path = args.models / "cxr_v4_perclass_dual_head.pt"
    v5_path = args.models / "cxr_v5_lora37_best.pt"
    if (
        sha256_file(v4_path)
        != "b9c0b435fe2468336407373c54504ff9833975a72ec1ed391abafc1da24132f6"
    ):
        raise ValueError("Unexpected checkpoint")
    if (
        sha256_file(v5_path)
        != "261ca0224b0866023e598678739e8b61d5338979749fef90cad06dd48a9de393"
    ):
        raise ValueError("Unexpected checkpoint")

    run_hash = digest(
        json.dumps(
            [provenance, sha256_file(v4_path), sha256_file(v5_path)], sort_keys=True
        ).encode()
    )
    proc = AutoImageProcessor.from_pretrained(
        "microsoft/rad-dino", local_files_only=True
    )
    dino_v4 = (
        AutoModel.from_pretrained("microsoft/rad-dino", local_files_only=True)
        .to(device)
        .eval()
    )
    vlm, _ = create_model_from_pretrained(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    vlm = vlm.to(device).eval()

    h4 = torch.load(v4_path, map_location="cpu", weights_only=True)
    head4 = _PerClassDualFoundationMILHead(num_classes=len(h4["classes"]))
    head4.load_state_dict(h4["state_dict"])
    head4 = head4.to(device).eval()
    phys_mean4 = torch.from_numpy(np.asarray(h4["phys_mean"], dtype=np.float32)).to(
        device
    )
    phys_std4 = torch.from_numpy(np.asarray(h4["phys_std"], dtype=np.float32)).to(
        device
    )
    classes4 = list(h4["classes"])
    platt4 = h4["platt_cals"]

    h5 = torch.load(v5_path, map_location="cpu", weights_only=True)
    if list(h5["classes"]) != classes4:
        raise ValueError("Class order mismatch")
    head5 = FullResPerClassMILHead()
    head5.load_state_dict(h5["head_state"])
    head5 = head5.to(device).eval()
    dino_v5 = AutoModel.from_pretrained(
        "microsoft/rad-dino", local_files_only=True
    ).eval()
    matrices = dict(h5["lora_state"])
    with torch.no_grad():
        for i in range(6, 12):
            for proj in ("q_proj", "v_proj"):
                key = f"encoder.layer.{i}.attention.{proj}"
                a, b = [
                    matrices.pop(
                        f"base_model.model.{key}.lora_{k}.default.weight"
                    ).float()
                    for k in "AB"
                ]
                dino_v5.get_submodule(key).weight.add_(b @ a, alpha=2)
    if matrices:
        raise ValueError("Unexpected adapter weights")
    dino_v5 = dino_v5.to(device).eval()
    platt5 = h5["platt_cals"]

    d_mean = np.array(proc.image_mean, dtype=np.float32).reshape(3, 1, 1)
    d_std = np.array(proc.image_std, dtype=np.float32).reshape(3, 1, 1)
    v_mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(
        3, 1, 1
    )
    v_std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(
        3, 1, 1
    )
    print(f"CUDA models ready in {time.monotonic() - t0:.1f}s", flush=True)

    def fetch_and_prep(name: str) -> dict:
        out_p = folder / (Path(name).stem + ".json")
        if out_p.exists():
            rec = json.loads(out_p.read_text())
            if rec["source"] == files[name] and rec["run"] == run_hash:
                return {"cached": True, "record": rec}
        raw = read_verified(name)
        rec = {
            "id": Path(name).stem,
            "source": files[name],
            "script": script_sha,
            "run": run_hash,
        }
        try:
            study = load_cxr_bytes(raw, name)
        except (ValueError, OSError, RuntimeError, AttributeError, IndexError):
            rec.update(gate="DECODE_ERROR", pixels=files[name])
            return {"cached": False, "record": rec, "valid": False}
        arr = study.image_u8
        gate = inspect_cxr_physics(arr)
        rec.update(
            gate=gate["status"], view=study.view_position, pixels=digest(arr.tobytes())
        )
        u_raw = extract_cxr_physics_vector(arr)
        im_rgb = Image.fromarray(arr).convert("RGB")
        x518 = (
            np.asarray(
                im_rgb.resize((518, 518), Image.BICUBIC), dtype=np.float32
            ).transpose(2, 0, 1)
            / 255.0
            - d_mean
        ) / d_std
        x224 = (
            np.asarray(
                im_rgb.resize((224, 224), Image.BICUBIC), dtype=np.float32
            ).transpose(2, 0, 1)
            / 255.0
            - v_mean
        ) / v_std
        return {
            "cached": False,
            "record": rec,
            "valid": True,
            "x518": x518,
            "x224": x224,
            "u_raw": u_raw,
        }

    records: list[dict] = []
    bs = 16
    with ThreadPoolExecutor(max_workers=12) as pool:
        for s in range(0, len(test), bs):
            chunk_names = test[s : s + bs]
            items = list(pool.map(fetch_and_prep, chunk_names))
            valid_items = [it for it in items if not it["cached"] and it["valid"]]
            if valid_items:
                x518_t = torch.from_numpy(
                    np.stack([it["x518"] for it in valid_items])
                ).to(device)
                x224_t = torch.from_numpy(
                    np.stack([it["x224"] for it in valid_items])
                ).to(device)
                u_t = torch.from_numpy(
                    np.stack([it["u_raw"] for it in valid_items])
                ).to(device)
                u4_std = (u_t - phys_mean4) / phys_std4

                with torch.inference_mode():
                    tok4 = dino_v4(pixel_values=x518_t).last_hidden_state
                    c4 = tok4[:, 0, :]
                    p4 = (
                        F.adaptive_avg_pool2d(
                            tok4[:, 1:, :]
                            .transpose(1, 2)
                            .reshape(len(valid_items), 768, 37, 37),
                            (12, 12),
                        )
                        .flatten(2)
                        .transpose(1, 2)
                    )
                    v = vlm.encode_image(x224_t)
                    v = v / v.norm(dim=-1, keepdim=True)
                    lg4 = head4(c4, p4, v, u4_std).cpu().numpy()

                    tok5 = dino_v5(pixel_values=x518_t).last_hidden_state
                    lg5, _ = head5(tok5[:, 0, :], tok5[:, 1:, :], u_t)
                    lg5 = lg5.cpu().numpy()

                for j, it in enumerate(valid_items):
                    v4_d = {
                        c: float(expit(cal["a"] * float(z) + cal["b"]))
                        for c, z, cal in zip(classes4, lg4[j], platt4, strict=True)
                    }
                    v5_d = {
                        c: float(expit(cal["a"] * float(z) + cal["b"]))
                        for c, z, cal in zip(classes4, lg5[j], platt5, strict=True)
                    }
                    assert np.isfinite([*v4_d.values(), *v5_d.values()]).all()
                    it["record"]["v4"] = v4_d
                    it["record"]["v5"] = v5_d

            for it in items:
                rec = it["record"]
                if not it["cached"]:
                    (folder / (rec["id"] + ".json")).write_text(
                        json.dumps(rec, allow_nan=False)
                    )
                records.append(rec)

            done = s + len(chunk_names)
            if done % 160 == 0 or done == len(test):
                print(
                    f"Processed {done}/{len(test)} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    frozen = folder / "predictions.json"
    frozen.write_text(json.dumps(records, sort_keys=True, allow_nan=False))
    frozen_sha = sha256_file(frozen)
    print(f"Frozen SHA256 {frozen_sha}", flush=True)

    labels = pd.read_csv(io.BytesIO(read_verified("annotations/image_labels_test.csv")))
    boxes = pd.read_csv(io.BytesIO(read_verified("annotations/annotations_test.csv")))
    result = outcomes(records, labels, boxes)
    result["prediction_sha256"] = frozen_sha
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
