import numpy as np
import pandas as pd
import pytest

from phystta.metrics.vindr import outcomes, queue


def test_tied_scores_split_the_last_slots_proportionally():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([1, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0])
    counts = np.ones((2, 10), dtype=int)
    counts[1, 1:3] = [2, 0]
    np.testing.assert_allclose(queue(y, scores, counts), [[0.75, 0.5], [1.0, 1.0]])


def test_duplicate_prediction_cannot_change_the_denominator():
    ids = list(range(3000))
    rows = [{"id": i} for i in ids] + [{"id": ids[0]}]
    with pytest.raises(ValueError, match="Incomplete label join"):
        outcomes(rows, pd.DataFrame({"image_id": ids}), pd.DataFrame())
