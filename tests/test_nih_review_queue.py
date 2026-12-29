import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nih_review_queue import review


def test_queue_never_changes_review_workload_and_detects_identical_arms():
    y = np.array([1] * 5 + [0] * 15)
    score = np.arange(20)[::-1]
    result = review(y, np.arange(20), {"H": score, "same": score})
    assert result["slots"] == 2
    assert result["arms"]["same"] == dict(
        found=2, remaining=3, without_disagreement=0, delta_per_100_ci95=[0.0, 0.0]
    )
