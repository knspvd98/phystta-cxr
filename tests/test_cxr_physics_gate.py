from __future__ import annotations

import numpy as np

from phystta.safety.cxr_physics_gate import (
    extract_cxr_physics_vector,
    inspect_cxr_physics,
)


def _sharp_cxr(size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:size, 0:size]
    # Smooth lung/rib-like structure + realistic fine pleural/vascular detail
    base = 0.5 + 0.25 * np.sin(2 * np.pi * x / 96.0) * np.cos(2 * np.pi * y / 128.0)
    fine = 0.04 * np.sin(2 * np.pi * x / 5.0) * np.cos(2 * np.pi * y / 5.0)
    noise = 0.01 * rng.normal(size=(size, size))
    img = np.clip((base + fine + noise) * 255.0, 0, 255).astype(np.uint8)
    return img


def test_sharp_512_cxr_passes_physics_gate():
    img = _sharp_cxr(512)
    rep = inspect_cxr_physics(img)
    assert rep["status"] == "PASS"
    assert rep["reject"] is False
    vec = extract_cxr_physics_vector(img)
    assert vec.shape == (5,)
    assert np.isfinite(vec).all()


def test_low_resolution_and_blurred_cxr_rejected():
    from PIL import Image

    small = _sharp_cxr(160)
    rep_small = inspect_cxr_physics(small)
    assert rep_small["reject"] is True
    assert any(r.startswith("low_source_resolution") for r in rep_small["reasons"])

    # Downsample to 160x160 and upsample back to 512x512 (exact PhysTTA detail depletion)
    sharp_im = Image.fromarray(_sharp_cxr(512))
    upsampled = np.asarray(
        sharp_im.resize((160, 160), Image.BILINEAR).resize((512, 512), Image.BILINEAR)
    )
    rep_blur = inspect_cxr_physics(upsampled)
    assert rep_blur["reject"] is True
    assert "severe_blur_or_upsampled_detail" in rep_blur["reasons"]
