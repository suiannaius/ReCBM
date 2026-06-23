# Recommended ReCBM Case Studies (new four-dataset runs)

Generated on 2026-06-08 from:
- `case_study/results_h2_new4_seed0`
- `case_study/results_h2_new4_seed1`
- `case_study/results_h2_chexpert_seed1`
- `case_study/results_h2_skin_seed1`

## Best Overall

| Dataset | Experiment | Case | Concept F1 | GT task prob | Task correction | Notes |
|---|---|---:|---:|---:|---|---|
| WBC | flip | `case_study/results_h2_new4_seed0/flip/01_wbc_idx1987/case.png` | 0.261 -> 0.783 (+0.522) | 0.063 -> 0.855 (+0.792) | 3 -> 1, GT=1 | 12 repaired, 17 improved, balanced 6 false positives removed and 6 false negatives recovered. |
| WBC | random_uncertainty_recovery | `case_study/results_h2_new4_seed1/random_uncertainty_recovery/03_wbc_idx2300/case.png` | 0.143 -> 0.769 (+0.626) | 0.107 -> 0.498 (+0.391) | 4 -> 2, GT=2 | Strongest F1 gain among WBC cases. |
| CUB112 | flip | `case_study/results_h2_new4_seed1/flip/02_cub112_idx3673/case.png` | 0.404 -> 0.701 (+0.297) | 0.010 -> 0.123 (+0.113) | 33 -> 128, GT=128 | 30 repaired, 53 improved; good bird-attribute recovery example. |
| Skin | flip | `case_study/results_h2_skin_seed1/flip/06_skin_idx3/case.png` | 0.160 -> 0.500 (+0.340) | 0.474 -> 0.632 (+0.158) | 0 -> 1, GT=1 | Best Skin positive-F1 case found. |
| CheXpert | random_uncertainty_recovery | `case_study/results_h2_chexpert_seed1/random_uncertainty_recovery/05_chexpert_idx13676/case.png` | 0.000 -> 1.000 (+1.000) | 0.106 -> 0.599 (+0.493) | 0 -> 1, GT=1 | Best CheXpert case; flip/missing/uncertainty-only had no strict candidates. |

## Useful Alternates

| Dataset | Experiment | Case | Concept F1 | GT task prob | Task correction |
|---|---|---:|---:|---:|---|
| WBC | flip | `case_study/results_h2_new4_seed1/flip/01_wbc_idx854/case.png` | 0.381 -> 0.857 (+0.476) | 0.141 -> 0.523 (+0.382) | 4 -> 1, GT=1 |
| WBC | flip | `case_study/results_h2_new4_seed1/flip/05_wbc_idx186/case.png` | 0.348 -> 0.783 (+0.435) | 0.003 -> 0.357 (+0.354) | 3 -> 1, GT=1 |
| CUB112 | flip | `case_study/results_h2_new4_seed1/flip/03_cub112_idx5107/case.png` | 0.292 -> 0.500 (+0.208) | 0.000 -> 0.035 (+0.035) | 195 -> 176, GT=176 |
| Skin | flip | `case_study/results_h2_skin_seed1/flip/04_skin_idx95/case.png` | 0.160 -> 0.364 (+0.204) | 0.206 -> 0.523 (+0.317) | 0 -> 1, GT=1 |
| CheXpert | random_uncertainty_recovery | `case_study/results_h2_chexpert_seed1/random_uncertainty_recovery/06_chexpert_idx12809/case.png` | 0.000 -> 1.000 (+1.000) | 0.120 -> 0.593 (+0.473) | 0 -> 1, GT=1 |

## Negative/Weak Findings

- Missing cases found by the strict task-correction selector often improve task probability but do not improve Concept F1; I would not use them as primary qualitative evidence.
- CheXpert produced no strict `flip`, `missing`, or `uncertainty_recovery` candidates under the current selector; its usable qualitative examples are from `random_uncertainty_recovery`.
