import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from detail_reliability import (
    calibrate,
    cached,
    ranking,
    soft,
    transform,
    translated_match,
)


def test_fixed_grid_and_identity():
    x = [np.random.default_rng(4).integers(0, 256, (1024, 1024), dtype="uint8")]
    views, energy = transform(x)
    assert all(a.shape == (1, 224, 224) for a in views.values())
    assert not np.array_equal(views["H"], views["L"])
    image = views["L"].numpy()
    assert np.array_equal(image, soft(image, 0))
    assert energy[0] > 0
    np.testing.assert_array_equal(transform(x, head=True)[0]["H"], views["H"])


def test_spatial_match_avoids_annotations_and_score():
    y, x = np.indices((224, 224))
    box = (y >= 32) & (y < 48) & (x >= 32) & (x < 48)
    excluded = box | ((y >= 48) & (y < 64) & (x >= 48) & (x < 64))
    residual = np.ones((224, 224), dtype="f")
    a, b = translated_match(box, excluded, residual)
    assert not (b[excluded] > 0).any()
    assert a.sum() == b.sum() and np.square(a).sum() == np.square(b).sum()
    lo, hi = residual * 0, residual
    np.testing.assert_array_equal(lo + np.zeros_like(a) * (hi - lo), lo)
    np.testing.assert_array_equal(lo + np.ones_like(a) * (hi - lo), hi)


def test_grouped_calibration_and_routes_ignore_evaluation_labels_H_boxes():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(80, 1))
    y = z > 0
    lock, oof = calibrate(z, y, np.arange(80) // 2)
    ids = np.arange(80)
    data = {
        "p_L": oof[:, 0],
        "energy": rng.random(80),
        "p_H": rng.random(80),
        "truth": y.copy(),
        "boxes": rng.normal(size=(80, 4)),
    }
    rule = dict(mean=[0] * 3, scale=[1] * 3, coef=[1, -1, 1])

    def select(d):
        return ranking(d["p_L"], d["energy"], ids, lock["cut"][0], rule)

    a = select(data)
    for key in ("p_H", "truth", "boxes"):
        data[key] = data[key][::-1]
    b = select(data)
    assert all(np.array_equal(a[key], b[key]) and len(b[key]) == 8 for key in a)
    same, _ = calibrate(z, y, np.arange(80) // 2)
    assert same == lock


def test_cache_digest_enforced(tmp_path):
    (tmp_path / "bad.json").write_text('{"sha256":"wrong"}')
    (tmp_path / "bad.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        cached(
            tmp_path, "bad", lambda p: pytest.fail("do not overwrite existing evidence")
        )
