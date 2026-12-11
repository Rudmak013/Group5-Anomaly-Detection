# Extension results (recall at target FPR = 10%)


## padim - shift: none

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 66.8 ± 0.0 | 12.4 | 90.2 |
| k=0 fusion | 67.2 ± 0.0 | 31.8 | 92.1 |
| k=5 | 75.4 ± 3.1 | 32.2 | 92.5 |
| k=10 | 73.1 ± 1.1 | 31.9 | 92.6 |
| k=20 | 72.4 ± 1.0 | 32.0 | 92.6 |

## padim - shift: lighting

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 69.8 ± 0.0 | 15.7 | 89.1 |
| k=0 fusion | 73.3 ± 0.0 | 30.7 | 89.9 |
| k=5 | 78.5 ± 0.5 | 30.8 | 90.3 |
| k=10 | 77.4 ± 0.4 | 30.4 | 90.5 |
| k=20 | 77.6 ± 0.7 | 30.5 | 90.5 |

## padim - shift: viewpoint

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 94.5 ± 0.0 | 91.2 | 64.6 |
| k=0 fusion | 96.3 ± 0.0 | 96.3 | 63.9 |
| k=5 | 96.4 ± 0.7 | 97.9 | 63.8 |
| k=10 | 96.6 ± 0.3 | 97.7 | 64.0 |
| k=20 | 96.7 ± 0.2 | 98.0 | 64.0 |

## patchcore - shift: none

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 98.6 ± 0.0 | 29.8 | 99.0 |
| k=0 fusion | 97.5 ± 0.0 | 36.8 | 98.7 |
| k=5 | 98.1 ± 0.2 | 36.3 | 98.9 |
| k=10 | 98.2 ± 0.2 | 35.4 | 99.0 |
| k=20 | 98.4 ± 0.1 | 34.5 | 99.0 |

## patchcore - shift: lighting

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 99.4 ± 0.0 | 51.8 | 94.8 |
| k=0 fusion | 99.5 ± 0.0 | 57.5 | 93.2 |
| k=5 | 99.4 ± 0.1 | 57.9 | 93.9 |
| k=10 | 99.5 ± 0.0 | 57.4 | 93.9 |
| k=20 | 99.5 ± 0.1 | 56.8 | 94.2 |

## patchcore - shift: viewpoint

| setting | recall | realised test FPR | image AUROC |
|---|---|---|---|
| k=0 native | 100.0 ± 0.0 | 97.2 | 74.6 |
| k=0 fusion | 100.0 ± 0.0 | 97.2 | 78.1 |
| k=5 | 100.0 ± 0.0 | 98.5 | 77.4 |
| k=10 | 100.0 ± 0.0 | 98.7 | 76.9 |
| k=20 | 100.0 ± 0.0 | 98.3 | 76.7 |

## Novel defect type (type held out of calibration), no shift

| method | setting | recall on unseen type | test FPR |
|---|---|---|---|
| padim | fewshot k=5 | 70.2 | 29.6 |
| padim | fewshot k=10 | 68.6 | 29.5 |
| padim | fewshot k=20 | 68.8 | 29.6 |
| padim | native k=0 | 62.8 | 11.7 |
| patchcore | fewshot k=5 | 98.5 | 34.3 |
| patchcore | fewshot k=10 | 98.4 | 33.7 |
| patchcore | fewshot k=20 | 98.5 | 33.0 |
| patchcore | native k=0 | 98.7 | 28.7 |

## Localisation (independent of k)

| method | shift | pixel AUROC | PRO |
|---|---|---|---|
| padim | lighting | 96.5 | 87.9 |
| padim | none | 97.7 | 92.3 |
| padim | viewpoint | 88.8 | 68.6 |
| patchcore | lighting | 95.7 | 83.2 |
| patchcore | none | 99.0 | 94.9 |
| patchcore | viewpoint | 97.1 | 87.5 |
