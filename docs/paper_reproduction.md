# Reproducing the Published Vestnik KazATK (2026) Study

This guide maps the published study — *Reliability and Decision Support of Artificial Intelligence in Chest Radiography under Technical Image Shifts* (*Vestnik KazATK*, vol. 144, no. 3, pp. 300–312, 2026, [DOI 10.52167/1609-1817-2026-144-3-300-312](https://doi.org/10.52167/1609-1817-2026-144-3-300-312)) — to the scripts, configs, and archived table snapshots in this repository.

## Reproducibility boundary

- **Runs offline out-of-the-box:** the portable CPU phantom and deduplicated 621-image `PneumoniaMNIST` paired benchmark (`phystta run public-mainline -- --profile cpu` or `--profile pneumoniamnist`), plus all unit tests (`pytest`). See [bounded_benchmark.md](bounded_benchmark.md).
- **Requires credentialed datasets and GPU:** reproducing the MIMIC-CXR internal contour (14-label head) and external continuations (CheXpert, NIH ChestXray14, VinDr-CXR) requires obtaining those datasets under their respective access agreements and staging model weights. See [canonical_public_mimic_experiment_contract.md](canonical_public_mimic_experiment_contract.md).
- **Archived published tables:** machine-readable CSV/JSON snapshots of Tables 2–6 and external continuation summaries from the published article live under [`results/published_vestnik_kazatk_2026/`](../results/published_vestnik_kazatk_2026/manifest.json).

## Table-to-artifact map

| Paper element | Archived snapshot | Reproduction config / command | Notes & prerequisites |
|---|---|---|---|
| **Table 2** — Model-family comparison (9 families) | `results/published_vestnik_kazatk_2026/table_2_model_family_comparison.csv` | `configs/model_family_matrix.yaml` + `scripts/run_architecture_matrix_full.py` | CNN (`ResNet50`, `DenseNet121`), `ViT-base/large`, and `CLIP-base/large` use pinned HuggingFace/torchvision contracts. `BiomedCLIP` (OpenCLIP), `EVA-X`, and `CheXFound` support `openclip` / `timm` `state_dict` loading in `phystta/models/encoder_factory.py` once local weights are staged and enabled in `configs/model_family_matrix.yaml`. |
| **Table 3 & Fig. 3** — Robustness under 7 technical shifts | `results/published_vestnik_kazatk_2026/table_3_technical_shift_robustness.csv` | `configs/vestnik_kazatk_2026_repro.yaml` + `scripts/run_broader_shift_family_suite.py` + `scripts/run_mixed_stress_suite.py` | Render Figure 3 from a real run via `python scripts/build_reliability_shift_figure.py --input <run_shifts.csv>` (or `--published-snapshot`). |
| **Table 4 & Fig. 4** — Intervention progression | `results/published_vestnik_kazatk_2026/table_4_intervention_progression.csv` | `configs/vestnik_kazatk_2026_repro.yaml` + `scripts/fit_eraser.py` + `scripts/run_erasure_eval.py` | Render Figure 4 from a real run via `python scripts/build_intervention_progression_figure.py --input <run_interventions.csv>` (or `--published-snapshot`). |
| **Table 5** — Shift identification quality | `results/published_vestnik_kazatk_2026/table_5_shift_identification.json` | `configs/vestnik_kazatk_2026_repro.yaml` + `scripts/run_shift_id_from_cache.py` | Evaluates shift-family AUROC, mixed-vs-clean AUROC, macro-F1, ECE, Brier, and shift-aware routing harm delta. |
| **Table 6 & Fig. 5** — Safety-policy outcomes | `results/published_vestnik_kazatk_2026/table_6_safety_policy_outcomes.csv` | `configs/vestnik_kazatk_2026_repro.yaml` + `scripts/run_safety_policy_eval.py` + `scripts/decompose_oracle_policy_gap.py` | Render Figure 5 from a real run via `python scripts/build_policy_harm_coverage_figure.py --input <run_policies.csv>` (or `--published-snapshot`). |
| **External continuations** — CheXpert, NIH ChestXray14, VinDr-CXR | `results/published_vestnik_kazatk_2026/external_and_breadth_summary.json` | `configs/external_eval_chexpert_nih.yaml`, `configs/vindr_external_localization.yaml`, `scripts/run_external_policy_eval.py` | Keeps internal thresholds, calibrator, shift-ID model, and eraser frozen. |

## Re-running the unified internal contour

After preparing MIMIC-CXR-JPG metadata and training (or staging) the CLIP-ViT-B/32 linear head per [canonical_public_mimic_experiment_contract.md](canonical_public_mimic_experiment_contract.md):

```bash
phystta run public-mainline -- --config configs/vestnik_kazatk_2026_repro.yaml \
  --out_dir outputs/vestnik_kazatk_2026_repro/preflight --dry_run

phystta run public-mainline -- --config configs/vestnik_kazatk_2026_repro.yaml \
  --out_dir outputs/vestnik_kazatk_2026_repro/run
```

## Rendering Figures 3–5 from run outputs

The figure builders read CSV or JSON artifacts directly rather than embedding hard-coded paper metrics:

```bash
python scripts/build_reliability_shift_figure.py --input path/to/shift_metrics.csv
python scripts/build_intervention_progression_figure.py --input path/to/intervention_metrics.csv
python scripts/build_policy_harm_coverage_figure.py --input path/to/policy_outcomes.csv
```

To regenerate the publication figures from the archived table snapshots explicitly, pass `--published-snapshot`:

```bash
python scripts/build_reliability_shift_figure.py --published-snapshot
python scripts/build_intervention_progression_figure.py --published-snapshot
python scripts/build_policy_harm_coverage_figure.py --published-snapshot
```
