# Paired image-shift benchmark

PhysTTA is a research instrument and is unsuitable for clinical diagnosis. These experiments extend the original [chest radiography reliability study](https://doi.org/10.52167/1609-1817-2026-144-3-300-312).

## Run the benchmark

From a checkout with Python 3.10 or newer, create an environment and install the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
phystta run public-mainline -- --profile cpu --out outputs/cpu
phystta run public-mainline -- --profile cpu --preserve-strength 0.50 --out outputs/cpu-ablation
```

For the bounded radiograph experiment, obtain the 28-pixel `pneumoniamnist.npz` from [MedMNIST+ on Zenodo](https://doi.org/10.5281/zenodo.10519652). The command verifies the official archive checksum before opening it.

```bash
phystta run public-mainline -- --profile pneumoniamnist \
  --archive /data/pneumoniamnist.npz --out outputs/pneumoniamnist --include-examples \
  --reference-archive /data/pneumoniamnist_224.npz --evidence-dir results/external_validation
```

Pass `--shift motion_blur` or `--shift glare` to run a single family. The default tests both families at five intensities. Each output directory must be new. `--include-examples` exports the six evenly spaced examples and selected errors and threshold crossings with attribution. CPU phantoms are included by default.

The optional `--reference-archive` uses the official 224 × 224 file from the same [MedMNIST+ release](https://doi.org/10.5281/zenodo.10519652). The export checks the archive digest, split size and labels before matching rows by original test index. The larger image is for inspection. Both scored inputs remain 28 × 28. The filters operate on the exported examples, not the entire test set. Each method and condition contributes the highest-confidence error and the largest threshold crossing when available.

The optional `--evidence-dir` embeds the aggregate reports from the [NIH and VinDr-CXR experiments](../results/external_validation/README.md). Open **Experiments** for paired estimates and **Reliability** for review counts. These reports are separate from the PneumoniaMNIST experiment. The HTML contains no private predictions or model weights.

Open the generated `index.html` directly in a browser. Add another run's `experiment.json` in **Experiments** to compare compatible runs. The compatibility key binds dataset and cohort fingerprints, target, transform grid, feature pipeline and metric protocol. The two CPU commands above use a compatible cohort, and their only experimental difference is the preservation weight. The comparison table reports aggregate Brier-score differences. Within-run effects have paired intervals.

`metrics.csv` and `report.md` contain aggregate measurements. `predictions.npz` and `representations.npz` share ordered test case IDs. `artifact_manifest.json` links output hashes, model identity and cohort fingerprints. The workbench exports SVG charts and links to vector PDF dose-response figures.

## Protocol

- CPU verification uses 360 simulated patients with two views each. Patient-level stratification assigns 216/72/72 to train, validation and test. The 144 test rows are resampled in 72 patient clusters.
- The radiograph protocol uses the published train, validation and test partitions of the 28 × 28 pediatric archive. Exact-pixel duplicates are kept once. Test has priority, then training, then validation. The resulting counts are 4,690/516/621 images with 387 positives in test. The archive omits patient and site IDs. Its 95% intervals resample unique test images and cannot account for repeated patients or support site or demographic subgroup analysis.
- The source classifier is logistic regression on row/column profile dispersion for phantoms and on 2 × 2 pooled pixels for PneumoniaMNIST. It is fitted on the training split from scratch. The validation Brier score selects regularization. Pretrained-model overlap is therefore inapplicable to these two profiles.
- Each shift uses validation pairs at intensity 0.50 to fit the representation edits. The unprotected ablation removes the first paired feature-difference direction. Soft projection blends that edit with its head-orthogonal version. The random control uses a seeded basis of the same dimension, the same clean centering and the same preservation weight. The concept-erasure control uses the upstream affine [LEACE implementation](https://github.com/EleutherAI/concept-erasure) with covariance shrinkage. Independent linear and RBF nuisance probes are fitted on development training pairs and evaluated on held-out clean/shifted pairs. The training subsample for probes is capped at 768 images.
- The adaptation comparator applies one independent gradient step on the logistic head using marginal entropy over five deterministic image translations, then scores the original input. This follows the [MEMO objective](https://arxiv.org/abs/2110.09506) with a compact augmentation set. The weights start from the frozen source for every test image. The model has no batch normalization for a [TENT](https://github.com/DequanWang/tent) baseline.
- The reliability view reports confidence calibration, selective error at a threshold of 0.5, deterministic predictive entropy, and probability dispersion over the five translations. Dispersion measures sensitivity to those views. The benchmark has no model-based epistemic uncertainty estimate.
- AUROC and Brier include paired percentile bootstrap intervals (300 draws by default). Method deltas compare the same shifted examples and labels. Intensity zero measures changes on clean inputs. The comparisons are exploratory, with pointwise intervals and no multiple-comparison correction.

## Results

On the 621-image PneumoniaMNIST test set, maximum horizontal blur reduced frozen-source AUROC from 0.925 to 0.816 and raised Brier score from 0.124 to 0.363. Soft projection reduced Brier by 0.007 under maximum blur (paired 95% CI −0.0084 to −0.0056) and raised it by 0.004 on clean images (0.0021 to 0.0058). The unprotected projection traded larger gains under some shifts for larger clean-task damage. At intensity 0.50, soft projection reduced linear blur decodability from 0.988 to 0.731 AUC, while the RBF probe still reached 0.957. Reduced linear decodability leaves room for nonlinear nuisance information.

Maximum veiling glare raised frozen-source Brier from 0.124 to 0.246. Soft projection reduced the shifted score by 0.028 (−0.0318 to −0.0247). The compact MEMO comparator increased Brier under both maximum transforms. Calibration and discrimination can respond differently to the same edit.

The CPU monitor calibrated a 95th-percentile threshold and required consecutive exceedances on independent Gaussian score windows. It raised 39 false alert windows in 16,000 null windows. A one-standard-deviation step was detected in 182 of 200 streams within 40 windows, with median delay 11 windows among detections. Two- and three-standard-deviation steps were detected in 200 of 200 streams, with median delays of two and one windows.

These results characterize controlled image-space shifts for one source architecture on one pediatric archive and an engineering fixture. Confirmation on real technical pairs, cross-dataset transfer and a full research campaign require separate evidence. The older 624-image blur preview in the repository used the original, unfiltered image partition and is retained as a historical snapshot. See the [MIMIC and external protocol](canonical_public_mimic_experiment_contract.md) for access and execution requirements.
