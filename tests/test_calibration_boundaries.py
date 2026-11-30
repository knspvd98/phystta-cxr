import numpy as np
import pytest

from phystta.metrics.calibration import (
    brier_score, expected_calibration_error, maximum_calibration_error, reliability_curve,
)


def test_empty_cohort_has_undefined_scores():
    for metric in (expected_calibration_error, maximum_calibration_error, brier_score):
        assert np.isnan(metric([], []))


def test_binary_confidence_and_endpoints():
    p = np.array([0, 1, 0.75, 0.25])
    y = np.array([0, 1, 0, 1])
    assert reliability_curve(p, y, 8)["count"].sum() == 4
    assert expected_calibration_error(p, y, 8) == pytest.approx(0.375)
    assert maximum_calibration_error(p, y, 8) == pytest.approx(0.75)
    assert brier_score(p[:, None], y) == pytest.approx(0.28125)
    with pytest.raises(ValueError):
        expected_calibration_error([1, np.nan], [1, 0])


def test_risk_curve_excludes_missing_observations_and_keeps_patient_indices():
    from phystta.metrics.risk import risk_coverage_inputs_multilabel, risk_coverage_curve

    errors, confidence = risk_coverage_inputs_multilabel(
        [[0.8, 0.2], [0.99, 0.99], [0.1, 0.4]], [[1, -1], [-1, -1], [1, 0]]
    )
    np.testing.assert_allclose(errors, [0, np.nan, 0.5], equal_nan=True)
    np.testing.assert_allclose(confidence, [0.8, np.nan, 0.75], equal_nan=True)
    curve = risk_coverage_curve(errors, confidence, points=2)
    np.testing.assert_allclose(curve["risk"], [0.25, 0])
    np.testing.assert_allclose(curve["coverage"], [1, 0.5])
    assert np.isnan(risk_coverage_curve(errors[1:2], confidence[1:2])["risk"]).all()


def test_report_uses_json_null_and_domain_counts_only_observed_labels():
    import json
    import pandas as pd
    from phystta.metrics.aggregation import aggregate_by_domain
    from phystta.utils.io import metric_report_json

    frame = pd.DataFrame({"source": ["a", "a", "b"], "prob": [0.75, 0.4, 0.2], "label": [1, -1, -1]})
    table = aggregate_by_domain(frame)
    assert table["count"].tolist() == [1]
    assert table["ece"].tolist() == [0.25]
    assert aggregate_by_domain(frame.iloc[1:]).columns.tolist() == table.columns.tolist()
    result = metric_report_json({"scores": [expected_calibration_error([], []), table["ece"].iat[0]]})
    assert "NaN" not in result
    assert json.loads(result) == {"scores": [None, 0.25]}


def test_missing_comparison_is_omitted_from_calibration_figure():
    import matplotlib.pyplot as plt
    import pandas as pd
    from phystta.viz.figures import _plot_grouped_bars

    frame = pd.DataFrame({"method": ["no_eraser", "eraser", "eraser"],
                          "scenario_id": ["first", "first", "second"], "ece": [0.0, 0.2, 0.3]})
    fig, ax = plt.subplots()
    try:
        _plot_grouped_bars(ax, frame, "ece", "Calibration")
        baseline = ax.containers[0]
        assert baseline[0].get_height() == 0.0
        assert np.isnan(baseline[1].get_height())
    finally:
        plt.close(fig)


def test_patient_split_rejects_missing_identifiers_and_negative_fractions():
    import pandas as pd
    from phystta.data.split import patient_level_split
    df = pd.DataFrame({"patient_id":["p1","p2"]})
    for fractions in ((-0.1,0.5,0.6), (float("nan"),0.5,0.5)):
        with pytest.raises(ValueError):
            patient_level_split(df,[],42,*fractions)
    df.loc[0,"patient_id"] = None
    with pytest.raises(ValueError):
        patient_level_split(df,[],42,0.5,0.25,0.25)


def test_steering_adaptors_under_inference_mode():
    import torch
    from phystta.intervention.eraser import SteeringEraser
    from phystta.intervention.online import EntropySteeringAdaptor, FastSteeringAdaptor

    head = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1., 2.], [2., -1.]]))
    eraser = SteeringEraser(torch.eye(2), torch.nn.Identity())
    fast = FastSteeringAdaptor(eraser, torch.tensor([1., 0.]), head.weight, guard_eps=0.01)
    entropy = EntropySteeringAdaptor(eraser, head, steps=3)
    with torch.inference_mode():
        samples = torch.tensor([[4., -3.], [0., 0.]])
        output = fast(samples)
        assert (head(output) - head(samples)).abs().max() <= 0.010001
        edited = entropy(samples)
        torch.testing.assert_close(edited, entropy(samples))
        assert torch.isfinite(edited).all()
    assert all(parameter.grad is None for parameter in entropy.parameters())


def test_unobserved_erasure_outcomes_preserve_row_alignment():
    import numpy as np
    from scripts.run_erasure_eval import _sample_multilabel_error

    values = _sample_multilabel_error(
        np.array([[.8, .5], [.3, .4], [.9, np.nan]]),
        np.array([[1, -1], [-1, np.nan], [0, 1]]),
    )
    np.testing.assert_allclose(values, [0, np.nan, 1], equal_nan=True)
