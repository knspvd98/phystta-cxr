from __future__ import annotations

import numpy as np

from phystta.safety.conformal_triage import calibrate_cxr_triage, route_cxr_triage


def test_conformal_cxr_triage_routes_safely():
    rng = np.random.default_rng(77)
    n_cal = 500
    y_cal = rng.random(n_cal) < 0.30
    z_cal = np.where(y_cal, rng.normal(2.2, 0.8, n_cal), rng.normal(-1.8, 0.9, n_cal))
    strata_cal = np.where(rng.random(n_cal) < 0.7, "PA", "AP")

    lock = calibrate_cxr_triage(
        z_cal, y_cal, strata=strata_cal, alpha_fnr=0.02, min_stratum_positives=20
    )

    n_test = 2000
    y_test = rng.random(n_test) < 0.30
    z_test = np.where(
        y_test, rng.normal(2.2, 0.8, n_test), rng.normal(-1.8, 0.9, n_test)
    )
    strata_test = np.where(rng.random(n_test) < 0.7, "PA", "AP")
    res = route_cxr_triage(z_test, lock, strata=strata_test)

    safe_normal = res["routes"] == "SAFE_NORMAL"
    # Positives missed inside SAFE_NORMAL must respect conformal FNR bound (~2% + finite-sample slack)
    missed_rate = float(np.mean(safe_normal[y_test]))
    assert missed_rate <= 0.045
    assert np.any(res["routes"] == "URGENT")
    assert np.any(safe_normal)


def test_cxr_conformal_avoids_single_outlier_collapse():
    rng = np.random.default_rng(19)
    n_pos = 85
    n_neg = 180
    y_cal = np.array([True] * n_pos + [False] * n_neg)
    pos_logits = rng.normal(2.5, 0.6, n_pos)
    pos_logits[0] = -5.0  # single noisy NLP outlier
    neg_logits = rng.normal(-2.0, 0.6, n_neg)
    logits_cal = np.concatenate([pos_logits, neg_logits])

    lock = calibrate_cxr_triage(
        logits_cal,
        y_cal,
        alpha_fnr=0.02,
        min_positives_for_crc=150,
        source_fallback_cutoff=0.20,
    )
    assert lock.backoff_used is True
    res = route_cxr_triage(logits_cal, lock)
    safe_neg = float(np.mean(res["routes"][~y_cal] == "SAFE_NORMAL"))
    assert safe_neg >= 0.70
