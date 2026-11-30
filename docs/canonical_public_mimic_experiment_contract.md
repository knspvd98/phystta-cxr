# MIMIC-CXR acquisition-context workflow

This workflow requires credentialed [MIMIC-CXR-JPG v2.0.0](https://physionet.org/content/mimic-cxr-jpg/2.0.0/), an attributable source encoder and head, and access to the required local image and metadata files. Keep source data, indexes and per-exam artifacts in the approved environment.

## Prepare the cohort

Install from the repository checkout with `python -m pip install -e ".[full]"`. Set `MIMIC_ROOT` to the dataset directory containing `files/` and the official CSV archives. Set `RUN_ROOT` to a new local working directory using an absolute path.

```bash
mkdir -p "$RUN_ROOT"
python scripts/prepare_mimic_smoke_metadata.py \
  --root "$MIMIC_ROOT" \
  --split_csv "$MIMIC_ROOT/mimic-cxr-2.0.0-split.csv.gz" \
  --out "$RUN_ROOT/mimic-image-metadata.csv"
cp configs/mimic_public_acquisition_atomic.yaml "$RUN_ROOT/experiment.yaml"
```

The preparation command uses the official image-to-study crosswalk, joins CheXpert labels by patient and study, and joins acquisition metadata by DICOM identifier. It retains only images present under the supplied root. The source partition is recorded as `official_split`. The framework creates new disjoint patient cohorts from the prepared rows using its configured seed and fractions. Only use a source model whose training, threshold and calibration cohorts can be reconciled with this evaluation split.

In the copied config, set the source `root` and `image_root` to `MIMIC_ROOT`, and `metadata_csv` to the prepared CSV. Remove `extra_metadata_csv` and `extra_metadata_join_cols` because both tables are already joined. Set `data.index_dir` and `data.cache_dir` to writable locations under `RUN_ROOT`. Configure the source encoder, weights revision, head path and matching head metadata, and record the preprocessing settings used to fit that head. Keep the head, intervention, calibration and evaluation splits disjoint as specified by the base config.

If fitting a new linear head, set the source encoder and use the same configuration and split seed throughout. This command trains on the head split and uses the designated development split for validation.

```bash
python scripts/train_linear_head.py \
  --config "$RUN_ROOT/experiment.yaml" \
  --out_head "$RUN_ROOT/head.pt" --out_meta "$RUN_ROOT/head.meta.json"
```

Set the config's `model.encoder.head_path` and `head_meta_path` to the resulting files if you use this head. Review the source model's provenance before selecting it. For pretrained TorchXRayVision weights, consult the training dataset list for that exact variant. A dataset match creates a potential overlap and should be resolved using the model's training cohort or a genuinely independent evaluation source. [TorchXRayVision paper](https://proceedings.mlr.press/v172/cohen22a.html)

## Run the stages

```bash
phystta run public-mainline -- --config "$RUN_ROOT/experiment.yaml" \
  --out_dir "$RUN_ROOT/preflight" --dry_run
phystta run public-mainline -- --config "$RUN_ROOT/experiment.yaml" \
  --out_dir "$RUN_ROOT/experiment"
```

Read `public_mainline_preflight.json` before starting the experiment. It records paths, pair capabilities, head compatibility and split counts. The launcher then runs real-pair calibration, representation collection, intervention fitting, confounding analysis, held-out erasure evaluation, policy replay and summary generation. `launcher_logs/` records progress by stage. Resume a partial run with the same command and `--resume`. The launcher checks its run contract and each completed stage's recorded hashes before reusing outputs.

Pair quality and acquisition context are part of the interpretation. Temporal same-view pairs may still carry clinical change, differing acquisition conditions and patient-level confounding. Real-pair calibration measures proxy validity for an image-space transformation. An image-space perturbation does not establish real device response.

## Frozen external evaluation

Prepare eligible CheXpert and NIH metadata using the corresponding commands in the [dataset guide](public_dataset_capabilities.md). Configure the accessible dataset paths, approved label harmonization and the exact encoder/head used internally. Use the frozen eraser, shift classifier and policy artifacts from the completed internal run.

```bash
python scripts/run_external_policy_eval.py \
  --config "$RUN_ROOT/external.yaml" \
  --eraser "$FROZEN_ERASER" \
  --shift_id_model "$FROZEN_SHIFT_ID" \
  --policy_json "$FROZEN_POLICY" \
  --eval_sources "$EXTERNAL_SOURCES" --out_dir "$RUN_ROOT/external"
```

Use `configs/external_eval_chexpert_nih.yaml` as the config template and comma-separated configured source names for `EXTERNAL_SOURCES`. Report label support using the [harmonization manifest](external_label_harmonization.md) and distinguish approximate mappings from exact mappings. Keep input paths and artifacts under the original access terms. The portable workbench reads the CPU and PneumoniaMNIST benchmark schema. The acquisition and frozen external pipelines write their native CSV, figure and summary bundles.

The current release exercised MIMIC preflight and tested the official-table join on a fixture. Full MIMIC-CXR-JPG evaluation requires credentialed images, matching metadata and attributable model weights. No external transfer estimate is available from this release.
