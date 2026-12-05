from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from phystta.config.loader import load_config
from phystta.models.encoder_factory import (
    EncoderFactory,
    _extract_checkpoint_state_dict,
    _normalize_state_dict_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


class _TinyFoundationEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, 8))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def test_published_vestnik_kazatk_snapshot_integrity() -> None:
    snap_dir = REPO_ROOT / "results" / "published_vestnik_kazatk_2026"
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["doi"] == "10.52167/1609-1817-2026-144-3-300-312"
    assert manifest["provenance"] == "published_paper_snapshot"
    for rel in manifest["files"]:
        assert (snap_dir / rel).exists(), f"Missing snapshot artifact: {rel}"


def test_unified_vestnik_kazatk_repro_config_validates() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "vestnik_kazatk_2026_repro.yaml")
    assert cfg.data.prebuilt_index_csv is None
    assert cfg.data.split_group_key == "global_patient_id"
    assert len(cfg.intervention.intensity_grid) >= 3
    assert max(cfg.intervention.intensity_grid) > 0.0
    assert set(cfg.intervention.shift_types) >= {"heel", "scatter", "exposure", "poisson", "motion_blur", "mixed"}
    assert cfg.eraser.task_preserve == "head_subspace_soft"
    assert cfg.safety_policy.policy_variant == "expected_risk_v2"
    profile_names = {p.name for p in cfg.model.encoder_profiles}
    assert profile_names == {
        "baseline_cnn_resnet50",
        "baseline_cnn",
        "hf_vit",
        "hf_vit_large",
        "hf_clip_or_vit",
        "hf_clip_large_patch14",
        "biomedclip_openclip",
        "eva_x_local",
        "chexfound_local",
    }


def test_figure_scripts_require_input_or_snapshot_and_render_dynamic_data(tmp_path: Path) -> None:
    # 1. Reliability shift figure from custom dynamic CSV using native pipeline column aliases
    shift_csv = tmp_path / "custom_shifts.csv"
    shift_csv.write_text(
        "shift_type,auroc_macro,mean_expected_harm\n"
        "Clean,0.910,0.050\n"
        "Heel-like,0.880,0.065\n"
        "Scatter-like,0.840,0.088\n"
        "Mixed stress,0.770,0.125\n",
        encoding="utf-8",
    )
    out_shift = tmp_path / "fig_shift"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "build_reliability_shift_figure.py"),
            "--input",
            str(shift_csv),
            "--output-dir",
            str(out_shift),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert (out_shift / "reliability_shift_degradation.png").exists()

    # Must fail cleanly if neither --input nor --published-snapshot is supplied
    missing_arg = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "build_reliability_shift_figure.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_arg.returncode != 0

    # 2. Intervention progression figure from --published-snapshot
    out_interv = tmp_path / "fig_interv"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "build_intervention_progression_figure.py"),
            "--published-snapshot",
            "--output-dir",
            str(out_interv),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_interv / "intervention_progression.png").exists()

    # 3. Policy harm-coverage figure from custom dynamic JSON using native pipeline aliases
    policy_json = tmp_path / "custom_policy.json"
    policy_json.write_text(
        json.dumps(
            [
                {"policy_variant": "Static inference", "coverage_realized": 0.90, "expected_harm": 0.140, "role": "static"},
                {"policy_variant": "Legacy selective rule", "coverage_realized": 0.70, "expected_harm": 0.120, "role": "sequence"},
                {"policy_variant": "Expected-harm-aware line", "coverage_realized": 0.85, "expected_harm": 0.092, "role": "final"},
                {"policy_variant": "Oracle-like upper bound", "coverage_realized": 0.86, "expected_harm": 0.089, "role": "oracle"},
            ]
        ),
        encoding="utf-8",
    )
    out_policy = tmp_path / "fig_policy"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "build_policy_harm_coverage_figure.py"),
            "--input",
            str(policy_json),
            "--output-dir",
            str(out_policy),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_policy / "policy_harm_coverage.png").exists()


def test_foundation_state_dict_unwrapping_and_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = {"teacher": {"module.backbone.weight": torch.ones(4, 3), "encoder.bias": torch.zeros(4)}}
    extracted = _extract_checkpoint_state_dict(raw)
    assert extracted is not None
    normalized = _normalize_state_dict_keys(extracted)
    assert "weight" in normalized
    assert "bias" in normalized

    # Test nn.Module checkpoint path for eva_x
    ckpt_module = tmp_path / "eva_x_module.pt"
    torch.save({"model": _TinyFoundationEncoder()}, ckpt_module)
    cfg_stub = SimpleNamespace(
        data=SimpleNamespace(preprocess=SimpleNamespace(normalize_mean=0.0, normalize_std=1.0)),
        runtime=SimpleNamespace(allow_download=False),
        model=SimpleNamespace(
            use_medical_pretrain=False,
            architecture="eva02_base_patch14_224",
            encoder_profiles=[],
            encoder=SimpleNamespace(
                encoder_source="eva_x",
                architecture="eva02_base_patch14_224",
                encoder_path=ckpt_module,
                input_adapter=None,
                pretrained=False,
            ),
        ),
    )
    wrapper = EncoderFactory.from_config(cfg_stub)
    feats = wrapper.encode(torch.zeros(2, 3, 16, 16))
    assert feats.shape == (2, 8)

    # Test state_dict checkpoint path for chexfound via stubbed timm
    sd_model = _TinyFoundationEncoder()
    ckpt_sd = tmp_path / "chexfound_sd.pt"
    torch.save({"state_dict": sd_model.state_dict()}, ckpt_sd)
    fake_timm = SimpleNamespace(create_model=lambda arch, pretrained=False, num_classes=0: _TinyFoundationEncoder())
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    cfg_stub.model.encoder.encoder_source = "chexfound"
    cfg_stub.model.encoder.encoder_path = ckpt_sd
    wrapper_sd = EncoderFactory.from_config(cfg_stub)
    feats_sd = wrapper_sd.encode(torch.zeros(2, 3, 16, 16))
    assert feats_sd.shape == (2, 8)


def test_label_schema_missing_policy_and_realism_clean_anchor() -> None:
    import numpy as np

    from phystta.data.schema import LabelSchema
    from phystta.shifts.realism import RealismCalibrator

    zero_schema = LabelSchema(labels=["No Finding", "Edema"], missing_policy="zero")
    assert zero_schema.normalize_label(1.0) == 1.0
    assert zero_schema.normalize_label(0.0) == 0.0
    assert zero_schema.normalize_label(float("nan")) == 0.0
    assert zero_schema.normalize_label(None) == 0.0
    assert zero_schema.normalize_label("") == 0.0
    assert zero_schema.normalize_label(-1.0) == -1.0

    ignore_schema = LabelSchema(labels=["No Finding", "Edema"], missing_policy="ignore")
    assert ignore_schema.normalize_label(float("nan")) == -1.0
    assert ignore_schema.normalize_label(None) == -1.0

    calib = RealismCalibrator()
    mapping = calib.fit(
        "heel",
        real_dists=np.array([0.15, 0.25, 0.35, 0.50]),
        synth_dists_by_intensity={
            0.0: np.array([0.0, 0.01]),
            0.3: np.array([0.20, 0.22]),
            0.6: np.array([0.45, 0.48]),
        },
        realism_levels=[0.0, 0.5, 1.0],
    )
    assert mapping.intensities[0] == 0.0
    assert mapping.intensities[1] > 0.0
    assert mapping.intensities[2] >= mapping.intensities[1]


def test_encoder_wrapper_unwraps_hf_model_output_objects() -> None:
    from phystta.models.encoder_factory import EncoderWrapper

    class _FakeHFClipV5(nn.Module):
        def get_image_features(self, pixel_values: torch.Tensor):
            bsz = pixel_values.shape[0]
            return SimpleNamespace(
                pooler_output=torch.ones(bsz, 512),
                last_hidden_state=torch.zeros(bsz, 50, 768),
            )

    wrapper = EncoderWrapper(_FakeHFClipV5())
    z = wrapper.encode(torch.zeros(3, 3, 224, 224))
    assert z.shape == (3, 512)
    assert wrapper.dim == 512


def test_probe_meta_uses_canonical_sorted_label_cols() -> None:
    from phystta.intervention.probes import _canonical_label_cols

    cfg_stub = SimpleNamespace(
        data=SimpleNamespace(
            label_cols=None,
            sources=[SimpleNamespace(label_cols=["No Finding", "Atelectasis", "Edema"])],
        )
    )
    assert _canonical_label_cols(cfg_stub) == ["Atelectasis", "Edema", "No Finding"]

    cfg_explicit = SimpleNamespace(
        data=SimpleNamespace(
            label_cols=["No Finding", "Edema"],
            sources=[SimpleNamespace(label_cols=["Edema", "No Finding"])],
        )
    )
    assert _canonical_label_cols(cfg_explicit) == ["No Finding", "Edema"]


def test_shift_id_pairwise_metrics_low_memory_equivalence() -> None:
    import numpy as np

    from phystta.safety.shift_id import energy_distance, rbf_mmd

    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 64))
    y = rng.normal(loc=0.5, size=(32, 64))
    mmd = rbf_mmd(x, y)
    ed = energy_distance(x, y)
    assert np.isfinite(mmd) and mmd > 0.0
    assert np.isfinite(ed) and ed > 0.0
    assert abs(rbf_mmd(x, x)) < 1e-10
    assert abs(energy_distance(x, x)) < 1e-10




