# CUB112 OOD ReCBM Evaluation

This folder evaluates whether image-level OOD corruptions create uncertainty-localized concept errors that ReCBM can repair with relation refinement.

The evaluator does not retrain the model and does not write corrupted images to disk. It wraps the CUB112 eval transform as:

```text
CenterCrop -> OODCorruption -> ToTensor -> Normalize
```

Labels and concept annotations are unchanged, so clean and OOD results are directly comparable.

## Recommended Run

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=4 python OOD_experiments/eval_ood_recbm.py \
  --configs configs/cub_112.yaml \
  --ckpt checkpoints/cub112/last.pt \
  --save-dir OOD_experiments/results/cub112_ood_last \
  --split test \
  --corruptions gaussian_blur,brightness_down,contrast_down,jpeg,center_occlusion \
  --severities 1,2,3,4,5 \
  --wilson-confidence 0.95 \
  --uncertainty-intervention-mode high_to_one \
  --high-risk-alpha 0.60 \
  --high-coverage-max 0.02 \
  --high-clamp-value 0.8 \
  --seed 42
```

Sanity run:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=4 python OOD_experiments/eval_ood_recbm.py \
  --configs configs/cub_112.yaml \
  --ckpt checkpoints/cub112/last.pt \
  --save-dir OOD_experiments/results/cub112_ood_sanity \
  --split test \
  --corruptions gaussian_blur \
  --severities 1 \
  --num-batches 2 \
  --wilson-confidence 0.95 \
  --uncertainty-intervention-mode high_to_one \
  --high-risk-alpha 0.60 \
  --high-coverage-max 0.02 \
  --high-clamp-value 0.8 \
  --seed 42
```

Clean consistency check:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=4 python OOD_experiments/eval_ood_recbm.py \
  --configs configs/cub_112.yaml \
  --ckpt checkpoints/cub112/last.pt \
  --save-dir OOD_experiments/results/cub112_ood_clean_check \
  --split test \
  --corruptions clean \
  --severities 0 \
  --wilson-confidence 0.95 \
  --uncertainty-intervention-mode high_to_one \
  --high-risk-alpha 0.60 \
  --high-coverage-max 0.02 \
  --high-clamp-value 0.8 \
  --seed 42
```

## Outputs

For each corruption/severity:

```text
eval_results/cub112/ood_last/{corruption}_s{severity}/summary.json
eval_results/cub112/ood_last/{corruption}_s{severity}/summary.tsv
```

Aggregate tables:

```text
OOD_experiments/results/cub112_ood_last/ood_summary.tsv
OOD_experiments/results/cub112_ood_last/ood_group_summary.tsv
OOD_experiments/results/cub112_ood_last/ood_summary.json
```

## Compact Metrics

- `c_raw_acc`: raw concept accuracy on OOD images.
- `c_selective_refined_acc`: concept accuracy after selective high-uncertainty refinement.
- `delta_c_acc`: concept gain from selective refinement.
- `y_raw_h1_acc`: task accuracy from raw concepts and the raw task head.
- `y_selective_refined_h2_acc`: task accuracy from selectively refined concepts and the refined task head.
- `delta_y_acc`: task gain from selective refinement.
- `ood_uncertainty_error_auroc`: whether uncertainty ranks wrong concepts above correct concepts on OOD images.
- `high_u_coverage`: fraction of concept entries selected as high uncertainty.
- `high_u_raw_error_rate`: raw error rate inside the selected high-uncertainty set.
- `selective_net_correct_gain_count`: wrong-to-correct count minus correct-to-wrong count after selective replacement.

The main paper table should prioritize concept repair:

```text
corruption, severity,
c_raw_acc, c_selective_refined_acc, delta_c_acc,
ood_uncertainty_error_auroc,
high_u_raw_error_rate,
selective_net_correct_gain_count
```

## Top-Uncertainty Ratio Diagnostic

`coverage` means selected ratio:

```text
coverage = selected sample-concept entries / all sample-concept entries
```

For CUB112 test, there are about `5794 x 112 = 648,928` sample-concept entries. A `0.01` selected ratio means selecting about `6,489` entries.

For a more intuitive diagnostic sweep, use:

```bash
--top-uncertainty-ratio 0.01
```

This selects the top 1% most uncertain concept entries in the current OOD split as high-u targets. Their uncertainty is set to `--high-clamp-value`, not necessarily to `1.0`. For example, with `--high-clamp-value 0.8`, selected entries get uncertainty `0.8`.

Recommended diagnostic run:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=4 python OOD_experiments/eval_ood_recbm.py \
  --configs configs/cub_112.yaml \
  --ckpt checkpoints/cub112/last.pt \
  --save-dir OOD_experiments/results/cub112_ood_topu_005 \
  --split test \
  --corruptions brightness_down,contrast_down,jpeg,center_occlusion \
  --severities 3,4,5 \
  --uncertainty-intervention-mode high_to_one \
  --top-uncertainty-ratio 0.005 \
  --high-clamp-value 0.8 \
  --seed 42
```

Then repeat with:

```bash
--top-uncertainty-ratio 0.01
--top-uncertainty-ratio 0.02
```

This mode is diagnostic because it selects the top uncertainty entries from the OOD test split itself. Use it to study the precision-coverage trade-off, not as a fully deployment-ready thresholding method.

## Concept Group Metrics

The evaluator also writes group-level results:

```text
ood_group_summary.tsv
{corruption}_s{severity}/group_summary.tsv
```

Groups are derived from CUB112 concept names:

- `color`: concepts containing `_color` or `primary_color`
- `pattern`: concepts containing `_pattern`
- `shape_size`: shape, size, and length concepts
- `bill`, `wing`, `tail`, `head_face`, `body`: part-focused concepts
- `all`: all 112 concepts

Important group columns:

- `group_c_raw_acc`: raw accuracy inside the concept group.
- `group_c_selective_refined_acc`: selective refined accuracy inside the group.
- `group_delta_c_acc`: group-level repair gain.
- `group_high_u_coverage`: selected high-u ratio within that group.
- `group_high_u_raw_error_rate`: error rate among selected high-u entries in that group.
- `group_high_u_net_correct_gain_count`: wrong-to-correct minus correct-to-wrong inside selected high-u entries.

Use `is_relevant_group=1` to focus on the concept groups most related to a corruption. For example, `brightness_down` targets `color`, while `center_occlusion` targets part and shape groups.

