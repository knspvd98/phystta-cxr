"""CXR Physics Gate: detects resolution depletion, JPEG blockiness, and exposure clipping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CXRPhysicsGateConfig:
    min_height: int = 384
    min_width: int = 384
    min_laplacian_var: float = 8.0
    min_hf_energy_ratio: float = 0.0025
    max_border_clip_fraction: float = 0.35
    min_dynamic_range: float = 0.15


def _laplacian_variance(gray: np.ndarray) -> float:
    # 4-neighbor discrete Laplacian
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _hf_energy_ratio(gray: np.ndarray) -> float:
    # High-frequency energy ratio outside the central low-pass quarter of 2D FFT
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag2 = np.abs(f) ** 2
    total = float(np.sum(mag2)) + 1e-12
    cy, cx = h // 2, w // 2
    ry, rx = max(1, h // 6), max(1, w // 6)
    low = mag2[cy - ry : cy + ry, cx - rx : cx + rx]
    return float(max(0.0, (total - float(np.sum(low))) / total))


def inspect_cxr_physics(
    image: np.ndarray,
    *,
    config: CXRPhysicsGateConfig | None = None,
) -> dict[str, Any]:
    """Inspect a 2D grayscale CXR image (uint8 [0,255], uint16, or float [0,1]) for physical quality."""
    cfg = config or CXRPhysicsGateConfig()
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale CXR image, got shape {image.shape}")

    h, w = arr.shape
    reasons_reject: list[str] = []
    reasons_warn: list[str] = []

    if not np.isfinite(arr).all():
        return {
            "status": "REJECT",
            "reject": True,
            "reasons": ["non_finite_pixels"],
            "metrics": {},
        }

    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        norm = arr.astype(np.float64) / max(max_val, 1.0)
    else:
        arr_f = arr.astype(np.float64)
        norm = arr_f / 255.0 if arr_f.max() > 1.5 else arr_f

    if h < cfg.min_height or w < cfg.min_width:
        reasons_reject.append(f"low_source_resolution:{h}x{w}")

    dyn_range = float(np.quantile(norm, 0.99) - np.quantile(norm, 0.01))
    if dyn_range < cfg.min_dynamic_range:
        reasons_reject.append("collapsed_dynamic_range")

    clip_frac = float(np.mean((norm <= 0.005) | (norm >= 0.995)))
    if clip_frac > cfg.max_border_clip_fraction:
        reasons_warn.append("heavy_exposure_clipping")

    # Compute sharpness on [0, 255] scale so thresholds are consistent across bit depths
    lap_var = _laplacian_variance(norm * 255.0)
    hf_ratio = _hf_energy_ratio(norm)
    if lap_var < cfg.min_laplacian_var:
        reasons_reject.append("severe_blur_or_upsampled_detail")
    if hf_ratio < cfg.min_hf_energy_ratio:
        reasons_warn.append("low_high_frequency_detail")

    status = "REJECT" if reasons_reject else ("WARN" if reasons_warn else "PASS")
    return {
        "status": status,
        "reject": bool(reasons_reject),
        "reasons": reasons_reject + reasons_warn,
        "metrics": {
            "height": int(h),
            "width": int(w),
            "dynamic_range": dyn_range,
            "clip_fraction": clip_frac,
            "laplacian_var": lap_var,
            "hf_energy_ratio": hf_ratio,
        },
    }


def extract_cxr_physics_vector(image: np.ndarray) -> np.ndarray:
    """Return 5-dim acquisition/detail feature vector for Acquisition-FiLM."""
    rep = inspect_cxr_physics(image)
    m = rep["metrics"]
    if not m:
        return np.zeros(5, dtype=np.float32)
    return np.array(
        [
            np.log1p(m["height"]),
            np.log1p(m["width"]),
            m["dynamic_range"],
            np.log1p(max(m["laplacian_var"], 0.0)),
            np.log(max(m["hf_energy_ratio"], 1e-6)),
        ],
        dtype=np.float32,
    )
