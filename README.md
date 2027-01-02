<p align="center">
  <img src="docs/assets/phystta-header.jpg" width="100%" alt="PhysTTA-CXR — Chest X-ray reliability under acquisition and image shifts">
</p>

<p align="center">
  <a href="#vindr-cxr-results">Results</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-vindr-cxr-comparison">Reproduce</a> &nbsp;·&nbsp;
  <a href="https://knspvd98.github.io/phystta-cxr/">Live workbench</a> &nbsp;·&nbsp;
  <a href="#what-it-evaluates">Evaluation scope</a> &nbsp;·&nbsp;
  <a href="#getting-started">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/dataflow_map.md">Pipeline</a> &nbsp;·&nbsp;
  <a href="CITATION.cff">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-a34e39?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch">
  <a href="https://doi.org/10.52167/1609-1817-2026-144-3-300-312"><img src="https://img.shields.io/badge/Paper-DOI-75658f?style=flat-square&amp;logo=doi&amp;logoColor=white" alt="Published study DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-687a87?style=flat-square" alt="MIT License"></a>
</p>

PhysTTA studies how chest X-ray models behave when acquisition or image processing changes. It applies controlled image shifts, measures how much acquisition information the model retains, and checks whether reducing that information changes performance on the clinical task.

## VinDr-CXR results

On the [VinDr-CXR test split](https://physionet.org/content/vindr-cxr/1.0.0/), v5 ranked **152 of 176** images with a Nodule/Mass annotation in the first 600 of 3,000 reviews. That is **86.4% recall** at 20% capacity, compared with 74.4% for v4. The paired difference was **+11.9 percentage points** (95% bootstrap interval +5.9 to +18.3).

| Model | AUROC | Average precision | Positives in first 600 |
| --- | ---: | ---: | ---: |
| v4 | 0.8842 | 0.4418 | 131 |
| v5 | **0.9334** | **0.5439** | **152** |
| Frozen backbone, 37 × 37 patches | 0.9121 | 0.4589 | 151 |
| LoRA, 37 × 37 patches | 0.9165 | 0.4857 | 148 |

The last two rows are from a separate single-seed experiment. LoRA changed recall by −1.7 percentage points relative to the frozen backbone (95% interval −5.4 to +2.6). For pneumothorax, v5 ranked 17 of 18 positives in the first 600, compared with 18 for v4. The bootstrap groups images by pixel hash because patient IDs were unavailable.

[VinDr-CXR metrics](results/external_validation/vindr_v4_v5.json) · [NIH comparison on 1,550 images](results/external_validation/nih_paired.json) · [Protocol and limitations](results/external_validation/README.md)

## Reproduce the VinDr-CXR comparison

With the original prediction file and the two VinDr-CXR test annotation files, run this from the repository root. Set `PREDICTIONS` to the local JSON file and `VINDR` to the dataset root. This calculation needs no GPU.

```sh
python -m pip install -e .
python scripts/evaluate_vindr_queue.py \
  --predictions "$PREDICTIONS" \
  --sha256 476f76739c4a7504e436a650040dba76166a18d2e87ccbd10c609e21c61db97a \
  --labels "$VINDR/annotations/image_labels_test.csv" \
  --boxes "$VINDR/annotations/annotations_test.csv"
```

For fresh predictions, use CUDA, the local RAD-DINO and BiomedCLIP caches, and a `MODELS` directory containing `cxr_v4_perclass_dual_head.pt` and `cxr_v5_lora37_best.pt`. The runner checks both checkpoints and the dataset checksums before scoring. The repository contains aggregate results. The original predictions, images and weights require separate access.

```sh
python -m pip install -e '.[research]'
python scripts/run_vindr_batched.py --vindr-root "$VINDR" \
  --models "$MODELS" --output "$OUT/vindr"
```

## Research workbench

[![Technical shifts workbench with paired chest radiographs, score differences, and AUROC by intensity](docs/assets/technical-shifts.png)](docs/assets/technical-shifts.png)

This repository extends the published [chest radiography reliability study](https://doi.org/10.52167/1609-1817-2026-144-3-300-312). Archived snapshots of the published tables live in [`results/published_vestnik_kazatk_2026/`](results/published_vestnik_kazatk_2026/manifest.json), and [the paper reproduction guide](docs/paper_reproduction.md) maps Tables 2–6 and Figures 2–5 to exact configs and data/weight prerequisites. The portable workbench and bounded benchmark postdate the publication.

| Representations & CI whiskers | Calibration & reliability |
| :---: | :---: |
| [![Representation comparisons with confidence-interval whiskers, nuisance probes, and Brier curves](docs/assets/representations.png)](docs/assets/representations.png) | [![Reliability with calibration, risk–coverage, view sensitivity, and held-out metrics](docs/assets/reliability.png)](docs/assets/reliability.png) |

The workbench views show the deduplicated 621-image PneumoniaMNIST evaluation. The local build can show 224 × 224 references alongside the 28 × 28 model inputs, filter errors and threshold crossings, and display the NIH and VinDr-CXR reports. [Paired benchmark guide](docs/bounded_benchmark.md) · [Design specification](docs/DESIGN_SPEC.md)

## What it evaluates

| Question | Evaluation |
| :--- | :--- |
| How does the image change? | Controlled image-space shifts and quality checks on matched image pairs. |
| What does the representation retain? | Linear, kernel, steering and task-preserving interventions on acquisition information. |
| How reliable are predictions? | Discrimination, calibration, underdiagnosis across groups, uncertainty and selective prediction. |
| How does the decision policy transfer? | Shift-aware policies and frozen external evaluation. |

[![PneumoniaMNIST baseline response to horizontal blur: AUROC and change in Brier score](docs/assets/blur-response.png)](docs/assets/blur-response.png)

The historical PneumoniaMNIST baseline preview used 624 paired test images, pooled-pixel logistic regression and horizontal blur. [Saved metrics](docs/assets/blur-response.json) · [Dataset source](https://doi.org/10.5281/zenodo.10519652).

<details>
<summary>Study architecture</summary>

[![Study diagram showing the technical shift, model evaluation, and decision-policy paths](docs/assets/architecture.png)](docs/assets/architecture.png)

</details>

The transformations approximate image-space changes. Real technical pairs and external cohorts require their own evaluation. PhysTTA is for research use only and is unsuitable for clinical diagnosis.

## Getting started

From a repository checkout, use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
phystta list
phystta run public-mainline -- --help
```

Run the complete CPU benchmark and open its offline workbench.

```bash
phystta run public-mainline -- --profile cpu --out outputs/cpu
open outputs/cpu/index.html
```

The portable workflow fits a frozen source model, evaluates four representation edits or controls and a test-time adaptation baseline, and generates held-out reliability and probe reports. The [paired benchmark guide](docs/bounded_benchmark.md) covers the real-image profile, results, run comparison and artifacts.

The [MIMIC-CXR acquisition-context workflow](docs/canonical_public_mimic_experiment_contract.md) prepares credentialed source data, validates the frozen model and runs the native experiment stages. Install with `python -m pip install -e ".[full]"` for optional model integrations and multilabel stratification.

Obtain datasets under their own access terms. For supported datasets and the fields needed for each evaluation, see the [dataset guide](docs/public_dataset_capabilities.md) and [label harmonization rules](docs/external_label_harmonization.md).

For example, from the checkout, prepare CheXpert metadata and build an index with:

```bash
python scripts/prepare_open_cxr_metadata.py chexpert \
  --root /data/chexpert \
  --out /data/chexpert/metadata/chexpert_metadata.csv

python scripts/build_data_index.py \
  --config configs/representation_surgery_open.yaml \
  --out_csv data_indexes/open_cxr_index.csv \
  --set_config
```

## Reproducibility

Splits are grouped by patient. The pipeline records fingerprints for the model, preprocessing, configuration, index, and eraser. External evaluation keeps thresholds and policies fixed.

- [Paper reproduction guide](docs/paper_reproduction.md)
- [Pipeline data flow](docs/dataflow_map.md)
- [Technical shift definitions](docs/shift_physics_semantics.md)
- [Artifact and provenance checks](docs/reprovenance_contract.md)

## Citation and license

Dias Konyspayev, Batyrkhan Kuzenbayev, Nurlybay Abatov, and Dinara Alippayeva. “Reliability and Decision Support of Artificial Intelligence in Chest Radiography under Technical Image Shifts.” *Vestnik KazATK*, 2026. [DOI](https://doi.org/10.52167/1609-1817-2026-144-3-300-312) · [Citation file](CITATION.cff)

Code is available under the [MIT License](LICENSE). Datasets, weights, and third-party assets follow their original licenses and access agreements.
