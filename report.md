# PneumoniaMNIST · pneumoniamnist-1ba811a84654

Bounded real-data evaluation

Test cohort: 621 observations. Intervals use paired unique image resampling.

Source: 2 × 2 pooled-pixel logistic regression. Development data fit the interventions and select source regularization.

| Shift at maximum severity | Method | AUROC | Brier | Δ Brier vs shifted source (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Horizontal blur | Frozen source | 0.816 | 0.363 | +0.000 (+0.000, +0.000) |
| Horizontal blur | Soft task-preserving | 0.817 | 0.356 | -0.007 (-0.008, -0.006) |
| Horizontal blur | Unprotected projection | 0.812 | 0.317 | -0.046 (-0.054, -0.037) |
| Horizontal blur | Matched random | 0.814 | 0.364 | +0.001 (+0.001, +0.001) |
| Horizontal blur | LEACE | 0.824 | 0.357 | -0.006 (-0.007, -0.005) |
| Horizontal blur | MEMO (linear head) | 0.816 | 0.366 | +0.003 (+0.003, +0.004) |
| Veiling glare | Frozen source | 0.924 | 0.246 | +0.000 (+0.000, +0.000) |
| Veiling glare | Soft task-preserving | 0.923 | 0.218 | -0.028 (-0.032, -0.025) |
| Veiling glare | Unprotected projection | 0.916 | 0.142 | -0.105 (-0.120, -0.092) |
| Veiling glare | Matched random | 0.924 | 0.245 | -0.001 (-0.001, -0.001) |
| Veiling glare | LEACE | 0.923 | 0.169 | -0.078 (-0.088, -0.068) |
| Veiling glare | MEMO (linear head) | 0.924 | 0.257 | +0.011 (+0.009, +0.012) |

Shaded bands show pointwise 95% intervals for the frozen source and soft projection.
Comparisons are exploratory and have no multiplicity correction.

## Scope

- The archive omits patient and site IDs. Patient overlap and subgroup effects cannot be audited. Intervals resample paired unique images.
- This single pediatric archive has 28 × 28 processed images and a binary label.
- The source head was trained from scratch. No pretrained weights were used.
- The shifts are controlled image-space transformations.
- Probe AUROC measures decodability under the fitted probe family.
- View sensitivity is the dispersion under five fixed views.

See experiment.json for nuisance probes, distortion, calibration and selective prediction.
