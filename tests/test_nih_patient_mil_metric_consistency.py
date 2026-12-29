from __future__ import annotations

import numpy as np

from scripts.nih_patient_mil import bootstrap, slot_counts


def test_one_image_per_patient_never_exceeds_positive_images_in_detected_patients():
    # Patient 1 has two exams: image 0 is negative (selected as representative) and image 1 is positive.
    # Patient 2 has one positive exam (image 2).
    y = np.array([0, 1, 1], dtype=bool)
    patient = np.array([1, 1, 2], dtype=np.int64)
    ids = np.array(["img0", "img1", "img2"])
    image_scores = np.array([0.9, 0.1, 0.8])
    group_scores = {
        "patient_first": np.array([0.9, 0.8]),
        "patient_mil_max": np.array([0.9, 0.8]),
        "patient_mil_mean": np.array([0.9, 0.8]),
        "patient_mil_top2": np.array([0.9, 0.8]),
    }
    representative = {
        "patient_first": np.array([0, 2], dtype=np.int64),
        "patient_mil_max": np.array([0, 2], dtype=np.int64),
        "patient_mil_mean": np.array([0, 2], dtype=np.int64),
        "patient_mil_top2": np.array([0, 2], dtype=np.int64),
    }

    counts = slot_counts(
        y, patient, image_scores, group_scores, representative, ids, capacity=2
    )
    pf = counts["one_image_per_patient"]["patient_first"]
    assert pf["positive_images"] == 1
    # Previously reported 2 (counting patient 1 via group_y even though img0 was negative).
    assert pf["positive_patients"] == 1
    assert pf["positive_patients"] <= pf["positive_images"]
    assert pf["positive_patients_any_exam_label"] == 2

    # Bootstrap cap2 vs patient_first should be consistent when comparing detected positive patients.
    unique = np.array([1, 2], dtype=np.int64)
    group_y = np.array([1, 1], dtype=np.int8)
    patient_rows = [np.array([0, 1]), np.array([2])]
    boot = bootstrap(
        y,
        group_y,
        group_scores,
        representative,
        np.array([0.9, 0.5, 0.8]),
        patient_rows,
        unique,
        capacity=2,
        ids=ids,
    )
    assert (
        boot["patient_mil_cap2_minus_patient_first"]["positive_patients_median"] >= 0.0
    )
