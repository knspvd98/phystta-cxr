# Chest X-ray ranking experiments

The [published study](../published_vestnik_kazatk_2026/manifest.json) used a different model and cohort. These experiments use NIH ChestX-ray14 for training and [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) for external evaluation. The tables describe retrospective rankings of images. No patient outcomes or reading times were measured.

## VinDr-CXR

[Model comparison](vindr_v4_v5.json) and [backbone comparison](frozen_lora.json) contain aggregate results. The v4 model combines pooled RAD-DINO patches and BiomedCLIP features. The v5 model uses 37 × 37 patches, per-class attention and rank-16 LoRA in the last six RAD-DINO blocks. Both use NIH validation data for Platt calibration.

For Nodule/Mass, rank by the larger of the Nodule and Mass probabilities. The target is the presence of at least one Nodule/Mass annotation. For Abnormal, use the complement of No finding. Pleural effusion and Pneumothorax use the corresponding annotations. Each target has its own queue. The control ranks by the v4 Abnormal score. Recall is the fraction of positives in the first 600 or 300 slots, with fractional credit for ties at the cutoff.

The image quality check flagged 1,540 images and rejected none. A warning leaves the score in place. The queue with and without the check therefore had identical recall. The paired bootstrap used 20,000 draws grouped by decoded pixel hash (3,000 distinct hashes). Repeated patients across images could not be identified. The test split combines two hospitals.

The backbone comparison reused this split after inspecting the v4 and v5 results. It used the same initial head, training order and augmentation seed for both arms. The 10,000 paired image resamples quantify sampling uncertainty for one training seed. In the original run, persistent workers reused first-epoch augmentations. The current script restarts workers each epoch. The archived results refer to the original run. A new training run is needed to measure the effect of that change.

## NIH expert panels

[Paired results](nih_paired.json) use 4,000 patient-cluster bootstrap draws. The all-findings panel includes 810 images from 532 patients. The four-finding test panel contributes 740 images from 328 other patients after excluding overlap and missing pneumothorax labels. The historical key `exp609` refers to this second panel. The [v4](nih_v4.json) and [v5](nih_v5.json) reports retain the original evaluations, including the missing v5 result for the second panel. The paired comparison used a later replay.

For Abnormal on the first panel, AUROC increased by 0.0353 (95% interval 0.0220 to 0.0496). The difference in recall at 20% capacity was 0.17 percentage points. The reference boxes were used to evaluate the highest-scoring patch. Training manifests and pretraining data would be needed to establish independence from all images used to fit the models.

## Local use

Install the package from the repository root. Keep data, checkpoints, predictions and output directories outside the checkout. Obtain the data and model permissions independently. The repository license covers the code.

```sh
python -m pip install -e '.[research]'
python scripts/evaluate_vindr_queue.py --predictions "$PREDICTIONS" \
  --sha256 476f76739c4a7504e436a650040dba76166a18d2e87ccbd10c609e21c61db97a \
  --labels "$VINDR/annotations/image_labels_test.csv" \
  --boxes "$VINDR/annotations/annotations_test.csv"

python scripts/paired_v4_vs_v5_eval.py --expert-all "$ALL_FINDINGS" \
  --expert-four "$FOUR_FINDINGS" --v4 "$V4_SCORES" --v5 "$V5_SCORES" \
  --output "$OUT/nih_paired.json"
```

The NIH replay expects two NPZ files with `classes`, `sorted_ids_sha256` and `v4_proba` or `v5_proba` in sorted image order. The script checks the panel hash and class order. For new predictions, supply the two local checkpoints and a VinDr-CXR directory with `SHA256SUMS.txt`, `test/` and `annotations/`. The batched runner checks the checkpoint digests and reads the annotation files after saving the predictions. It requires CUDA and local copies of RAD-DINO and BiomedCLIP in the Hugging Face cache.

```sh
python scripts/run_vindr_batched.py --vindr-root "$VINDR" --models "$MODELS" \
  --output "$OUT/vindr"
python scripts/runpod_step3_ablation.py --vindr-root "$VINDR" \
  --expert-all-csv "$ALL_FINDINGS" --expert-four-csv "$FOUR_FINDINGS" \
  --bbox-csv "$BOXES" --output-dir "$OUT/ablation"
```

The training scripts download the pinned NIH shards and base model from Hugging Face. The historical prediction files and private checkpoints are required to reproduce the archived numbers exactly.
