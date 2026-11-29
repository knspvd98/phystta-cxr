from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, List

import numpy as np


@dataclass
class MonitorEvent:
    step: int
    alert: bool
    score: float
    threshold: float
    reason: str


class ShiftMonitor:
    """Simple post-market style drift monitor over scalar score streams."""

    def __init__(self, alert_quantile: float = 0.99, min_consecutive_alerts: int = 2):
        if (not 0 < alert_quantile < 1 or isinstance(min_consecutive_alerts, bool)
                or not isinstance(min_consecutive_alerts, Integral) or min_consecutive_alerts < 1):
            raise ValueError("Select a quantile between zero and one and a positive consecutive count")
        self.sample_counts: Dict[str, int] = {}
        self.alert_quantile = float(alert_quantile)
        self.min_consecutive_alerts = int(min_consecutive_alerts)
        self.thresholds: Dict[str, float] = {}
        self._consecutive: Dict[str, int] = {}

    def calibrate(self, baseline_scores: Dict[str, List[float]]) -> Dict[str, float]:
        thresholds, counts = {}, {}
        if not baseline_scores:
            raise ValueError("No calibration streams")
        for key, vals in baseline_scores.items():
            arr = np.asarray(vals, dtype=float)
            if arr.ndim != 1:
                raise ValueError(f"Expected a one-dimensional calibration stream for {key}")
            arr = arr[np.isfinite(arr)]
            if arr.size < 5:
                raise RuntimeError(f"Not enough baseline scores for monitor key={key}")
            thresholds[key] = float(np.quantile(arr, self.alert_quantile))
            counts[key] = int(arr.size)
        self.thresholds, self.sample_counts = thresholds, counts
        self.reset()
        return dict(self.thresholds)

    def reset(self) -> None:
        self._consecutive = dict.fromkeys(self.thresholds, 0)

    def calibration(self) -> dict:
        return {
            "quantile": self.alert_quantile, "consecutive": self.min_consecutive_alerts,
            "thresholds": dict(self.thresholds), "baseline_counts": dict(self.sample_counts),
        }

    def update(self, key: str, score: float, step: int) -> MonitorEvent:
        if key not in self.thresholds:
            raise RuntimeError(f"Monitor key not calibrated: {key}")
        th = self.thresholds[key]
        s = float(score)
        if not np.isfinite(s):
            self._consecutive[key] = 0
            return MonitorEvent(step=step, alert=False, score=s, threshold=th, reason="missing_score")
        if s > th:
            self._consecutive[key] += 1
        else:
            self._consecutive[key] = 0
        alert = self._consecutive[key] >= self.min_consecutive_alerts
        reason = "score_above_threshold" if alert else "ok"
        return MonitorEvent(step=step, alert=bool(alert), score=s, threshold=float(th), reason=reason)


def detection_delay(events: List[MonitorEvent], drift_start_step: int) -> int:
    for ev in events:
        if ev.step >= drift_start_step and ev.alert:
            return int(ev.step - drift_start_step)
    return -1
