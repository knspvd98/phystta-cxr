import base64
import json
import re

import numpy as np
import pytest
import torch

from phystta.cli.benchmark import main, memo_view_probabilities
from phystta.intervention.eraser import BiasSubspaceFitter, MatrixProjectionEraser, load_eraser


def test_cpu_benchmark_exports_aligned_held_out_artifacts(tmp_path):
    out = tmp_path / "run"
    args = ["--profile", "cpu", "--out", str(out), "--shift", "motion_blur", "--resamples", "20"]
    main(args)
    artifact = json.loads((out / "experiment.json").read_text())
    manifest = json.loads((out / "artifact_manifest.json").read_text())
    assert artifact["cohorts"]["test"]["clusters"] * 2 == artifact["cohorts"]["test"]["rows"]
    assert manifest["compatibility"] == artifact["compatibility"]
    assert len(artifact["rows"]) == 5 * 6
    html = (out / "index.html").read_text()
    embedded = html.split('<script id="experiment-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == artifact
    font_data = re.findall(r"data:font/woff2;base64,([A-Za-z0-9+/=]+)", html)
    assert len(font_data) == 2
    assert all(base64.b64decode(face).startswith(b"wOF2") for face in font_data)
    assert 'font-family:"Inter";font-style:normal;font-weight:400 500' in html
    assert 'font-family:"JetBrains Mono";font-style:normal;font-weight:400 500' in html
    with np.load(out / "predictions.npz", allow_pickle=False) as predictions:
        case_ids = predictions["case_ids"].tolist()
        indices = [case_ids.index(i) for i in artifact["cases"]]
        assert artifact["case_labels"] == predictions["labels"][indices].tolist()
        for row in artifact["rows"]:
            values = predictions[row["key"]]
            np.testing.assert_allclose(row["example_predictions"], values[indices])
            assert len(values) == row["support"]["rows"] == len(predictions["group_ids"])
            assert np.isclose(((predictions["labels"] - values) ** 2).mean(), row["metrics"]["brier"]["value"])
            if row["level"] == 0:
                assert row["nuisance"] is None
    with pytest.raises(SystemExit):
        main(args)
    assert artifact == json.loads((out / "experiment.json").read_text())


def test_memo_uses_an_independent_marginal_entropy_update_for_each_image():
    rng = np.random.default_rng(12)
    views = torch.tensor(rng.normal(size=(3, 5, 4)), dtype=torch.float64)
    weights = torch.tensor(rng.normal(size=(4,)), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    actual = memo_view_probabilities(views.numpy(), weights.detach().numpy(), bias.item())
    for i, sample in enumerate(views):
        marginal = torch.sigmoid(sample @ weights + bias).mean()
        entropy = -marginal * marginal.log() - (1 - marginal) * (1 - marginal).log()
        dw, db = torch.autograd.grad(entropy, (weights, bias))
        want = torch.sigmoid(sample @ (weights - .05 * dw) + bias - .05 * db)
        np.testing.assert_allclose(actual[i], want.detach().numpy())


def test_leace_erases_linear_cross_covariance_and_round_trips_affine_center():
    rng = np.random.default_rng(17)
    clean = rng.normal(size=(60, 4)) + 2
    shifted = clean + np.array([.2, .1, .7, 1.2])
    matrix, meta = BiasSubspaceFitter().fit_leace(clean, shifted, np.ones(len(clean)))
    eraser = MatrixProjectionEraser(torch.tensor(matrix), meta=meta)
    inputs = torch.tensor(np.concatenate((clean, shifted)), dtype=torch.float32)
    result = eraser(inputs)
    torch.testing.assert_close(result[:60].mean(dim=0), result[60:].mean(dim=0))
    torch.testing.assert_close(result.mean(dim=0), inputs.mean(dim=0))
    torch.testing.assert_close(load_eraser(eraser.to_state())(inputs), result)
