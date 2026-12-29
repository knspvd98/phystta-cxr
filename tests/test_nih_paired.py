import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_metrics import compare, freeze, threshold
from replay_nih import null_check


def test_nonzero_null_change_for_rank_deficient_head():
    rng = np.random.default_rng(7)
    w = rng.normal(size=(3, 12))
    w[2] = w[1]
    check = null_check(rng.normal(size=(32, 12)), w, np.ones(3))
    assert check["max_logit_error"] < 1e-10 and check["rms"] > 0.1


def test_ties_and_patient_pairs(tmp_path):
    p = np.ones((50, 1)) * 0.3
    y = np.arange(50) % 2
    assert threshold(y[:, None], p)[0] > 0.3
    out = compare(np.arange(50) // 2, y, y, 1 - y, 0.5, y > 0, p.ravel())
    assert out["patients"] == 25
    assert out["full"]["ci"] == [100] * 4
    assert out["confidence"]["review"] == out["quality"]["review"] == 5
    assert out["newly_missed"] == 25 and out["candidate"]["fp"] == 25
    path = tmp_path / "lock.json"
    freeze(path, {"method": "raw"})
    with pytest.raises(ValueError):
        freeze(path, {"method": "soft"})


def test_v1_nih_motion_transfer(monkeypatch):
    """Original first NIH shard only. Clinical images and weights stay outside Git."""
    import json
    import os

    if not os.getenv("NIH_PAIRED_ROOT"):
        pytest.skip("Set NIH_PAIRED_ROOT to the v1 paired predictions")
    import replay_nih

    def reject_fit(*args, **kwargs):
        raise AssertionError("Replay must use frozen predictions")

    monkeypatch.setattr(replay_nih, "fit", reject_fit)

    root = Path(os.environ["NIH_PAIRED_ROOT"])
    plan = json.loads((root / "lock.json").read_text())
    assert plan["version"] == 1
    assert plan["rule"]["grid"]["limit"] == pytest.approx(0.00022169847215991467)
    results = replay_nih.replay(root)
    for name in ("resnet18", "densenet121"):
        motion = results[name]["motion"]
        failure = motion["failure"]["affected_only"]
        assert failure["pos"] == 171 and failure["positive_patients"] == 51
        assert not failure["sparse"] and failure["ci"][0] > 0
        assert motion["fix_control"]["full"]["fp_delta"] > 0
        assert results[name]["joint"]["failure"]["affected"] == 1.0
