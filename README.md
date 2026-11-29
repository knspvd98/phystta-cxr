# PhysTTA

PhysTTA studies how chest X-ray models behave when acquisition or image processing changes. It applies controlled image shifts, measures how much acquisition information the model retains, and checks whether reducing that information changes performance on the clinical task.

This repository extends the published [chest radiography reliability study](https://doi.org/10.52167/1609-1817-2026-144-3-300-312). The current experiments and configurations postdate the publication.

## What it evaluates

- Sensitivity to simulated technical shifts and the quality of matched image pairs.
- Linear, kernel, steering, and task-preserving methods for removing acquisition information from model representations.
- Discrimination, calibration, and underdiagnosis across groups, along with uncertainty and selective prediction.
- Shift-aware decision policies and frozen external evaluation.

[![Study diagram showing the technical shift, model evaluation, and decision-policy paths](docs/assets/architecture.png)](docs/assets/architecture.png)

The simulated shifts approximate changes in image space. Compare them with real acquisition variability before drawing conclusions about robustness. PhysTTA is for research use only.

## Getting started

From a repository checkout, use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
phystta list
phystta run public-mainline -- --help
```

The CLI lists the available pipelines. The `public-mainline` entry point runs the bounded public MIMIC-CXR acquisition-context workflow. For a small synthetic fixture, use `python scripts/make_minicxr_dataset.py --out_dir data/minicxr --n_patients 32`. Install with `python -m pip install -e ".[full]"` for the optional model integrations.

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

- [Pipeline data flow](docs/dataflow_map.md)
- [Technical shift definitions](docs/shift_physics_semantics.md)
- [Artifact and provenance checks](docs/reprovenance_contract.md)

## Citation and license

Dias Konyspayev, Batyrkhan Kuzenbayev, Nurlybay Abatov, and Dinara Alippayeva. “Reliability and Decision Support of Artificial Intelligence in Chest Radiography under Technical Image Shifts.” *Vestnik KazATK*, 2026. [DOI](https://doi.org/10.52167/1609-1817-2026-144-3-300-312) · [Citation file](CITATION.cff)

Code is available under the [MIT License](LICENSE). Datasets, weights, and third-party assets follow their original licenses and access agreements.
