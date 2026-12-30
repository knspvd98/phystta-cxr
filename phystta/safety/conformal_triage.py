"""Mondrian Conformal Risk Control & Site Calibration for CXR triage (Urgent / Review / Safe Normal)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import beta as beta_dist


@dataclass
class CXRConformalLock:
    alpha_fnr: float
    min_stratum_positives: int
    temperature: float
    global_normal_cutoff: float
    stratum_normal_cutoffs: dict[str, float]
    stratum_positive_counts: dict[str, int]
    urgent_cutoff: float
    source_fallback_cutoff: float | None = None
    backoff_used: bool = False
    calibration_positive_count: int = 0
    fnr_upper_bound_95: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CXRConformalLock:
        return cls(**payload)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if len(z) == 0 or target.sum() == 0 or target.sum() == len(target):
        return 1.0

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        p = np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(target * np.log(p) + (1.0 - target) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded")
    return float(np.exp(res.x))


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(confidence, k + 1, n - k))


def conformal_fnr_cutoff(
    pos_probs: np.ndarray,
    alpha: float,
    *,
    source_fallback_cutoff: float | None = None,
    min_positives_for_crc: int = 150,
    trim_outliers: bool = True,
) -> tuple[float, bool]:
    """Finite-sample CRC cutoff with hierarchical backoff against single-outlier collapse."""
    p = np.sort(np.asarray(pos_probs, dtype=np.float64))
    n = len(p)
    if n == 0:
        return (
            float(source_fallback_cutoff) if source_fallback_cutoff is not None else 0.0
        ), True

    if n < min_positives_for_crc and source_fallback_cutoff is not None:
        local_q = float(np.quantile(p, max(alpha, 1.0 / n)))
        weight = n / float(n + min_positives_for_crc)
        return float(
            weight * local_q + (1.0 - weight) * float(source_fallback_cutoff)
        ), True

    k_float = (n + 1) * float(alpha) - 1.0
    if k_float < 0.0:
        if source_fallback_cutoff is not None:
            return float(source_fallback_cutoff), True
        if trim_outliers and n >= 25:
            idx = min(max(1, int(np.floor(n * float(alpha)))), n - 1)
            return float(p[idx]), True
        return float(max(0.0, p[0] - 1e-6)), True

    idx = min(int(np.floor(k_float)), n - 1)
    if trim_outliers and idx == 0 and n >= 40:
        if source_fallback_cutoff is not None:
            return float(0.5 * (p[1] + float(source_fallback_cutoff))), True
        idx = 1
    return float(p[idx]), False


def calibrate_cxr_triage(
    abnormal_logits: np.ndarray,
    y_abnormal: np.ndarray,
    strata: np.ndarray | None = None,
    *,
    alpha_fnr: float = 0.02,
    min_stratum_positives: int = 50,
    min_positives_for_crc: int = 150,
    urgent_quantile_neg: float = 0.90,
    source_fallback_cutoff: float | None = None,
) -> CXRConformalLock:
    """Calibrate 3-zone CXR triage: Urgent / Review Required / Safe Normal."""
    z = np.asarray(abnormal_logits, dtype=np.float64)
    target = np.asarray(y_abnormal, dtype=bool)
    temp = fit_temperature(z, target)
    probs = expit(z / temp)
    pos_probs = probs[target]
    n_pos_total = int(len(pos_probs))
    global_cut, backoff_used = conformal_fnr_cutoff(
        pos_probs,
        alpha=alpha_fnr,
        source_fallback_cutoff=source_fallback_cutoff,
        min_positives_for_crc=min_positives_for_crc,
        trim_outliers=True,
    )
    missed = int(np.sum(pos_probs < global_cut)) if n_pos_total > 0 else 0
    fnr_ucb = clopper_pearson_upper(missed, n_pos_total, confidence=0.95)

    stratum_cuts: dict[str, float] = {}
    stratum_counts: dict[str, int] = {}
    if strata is not None:
        s_arr = np.asarray(strata, dtype=str)
        for key in np.unique(s_arr):
            mask = (s_arr == key) & target
            n_pos = int(mask.sum())
            stratum_counts[str(key)] = n_pos
            if n_pos >= min_stratum_positives:
                local_cut, _ = conformal_fnr_cutoff(
                    probs[mask],
                    alpha=alpha_fnr,
                    source_fallback_cutoff=global_cut,
                    min_positives_for_crc=min_positives_for_crc,
                    trim_outliers=True,
                )
                stratum_cuts[str(key)] = float(local_cut)
            else:
                stratum_cuts[str(key)] = float(global_cut)

    neg_probs = probs[~target]
    urgent_cut = (
        float(np.quantile(neg_probs, urgent_quantile_neg)) if len(neg_probs) else 0.80
    )
    urgent_cut = max(urgent_cut, global_cut)

    return CXRConformalLock(
        alpha_fnr=float(alpha_fnr),
        min_stratum_positives=int(min_stratum_positives),
        temperature=float(temp),
        global_normal_cutoff=float(global_cut),
        stratum_normal_cutoffs=stratum_cuts,
        stratum_positive_counts=stratum_counts,
        urgent_cutoff=float(urgent_cut),
        source_fallback_cutoff=None
        if source_fallback_cutoff is None
        else float(source_fallback_cutoff),
        backoff_used=bool(backoff_used),
        calibration_positive_count=n_pos_total,
        fnr_upper_bound_95=float(fnr_ucb),
    )


def route_cxr_triage(
    abnormal_logits: np.ndarray,
    lock: CXRConformalLock,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    probs = expit(np.asarray(abnormal_logits, dtype=np.float64) / lock.temperature)
    if strata is None or not lock.stratum_normal_cutoffs:
        cuts = np.full(len(probs), lock.global_normal_cutoff, dtype=np.float64)
    else:
        cuts = np.array(
            [
                lock.stratum_normal_cutoffs.get(str(s), lock.global_normal_cutoff)
                for s in strata
            ],
            dtype=np.float64,
        )
    routes = np.where(
        probs >= lock.urgent_cutoff,
        "URGENT",
        np.where(probs < cuts, "SAFE_NORMAL", "REVIEW_REQUIRED"),
    )
    return {"probs": probs, "normal_cutoffs": cuts, "routes": routes}
