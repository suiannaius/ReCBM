# Soft Concept Leakage Diagnostics

This folder contains diagnostics for checking whether a task head relies on
continuous soft concept geometry beyond the intended binary concept semantics.

The main script is:

```bash
python leakage_diagnostics/eval_soft_concept_leakage.py
```

## Zero-corruption diagnostic

This is the most direct test for the phenomenon where relation refinement
barely changes binary concept metrics but strongly changes task accuracy.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=2 python leakage_diagnostics/eval_soft_concept_leakage.py \
  --configs configs/wbc.yaml \
  --methods recbm,cbm,jcbm,indcbm,cem,probcbm,ecbm \
  --baseline-exp-name wbc \
  --recbm-ckpt checkpoints/wbc/last.ckpt \
  --relation-ckpt checkpoints/wbc/last.ckpt \
  --split test \
  --corruption none \
  --corruption-ratio 0.0 \
  --seed 42
```

Results are saved under:

```text
leakage_diagnostics/results/<exp_name>/<method>/zero_corruption/
```

## Corruption sweep diagnostic

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=2 python leakage_diagnostics/eval_soft_concept_leakage.py \
  --configs configs/wbc.yaml \
  --methods all \
  --baseline-exp-name wbc \
  --recbm-ckpt checkpoints/wbc/last.ckpt \
  --relation-ckpt checkpoints/wbc/last.ckpt \
  --split test \
  --corruption hard_flip \
  --sweep-ratios 0.0,0.1,0.2,0.3,0.4,0.5 \
  --uncertainty-target 0.95 \
  --seed 42
```

## Key fields

- `base_*`: concept state before relation refinement. For `--corruption none`,
  this is the original model output.
- `refined_soft_*`: continuous relation-refined concept probabilities.
- `refined_binary_*`: thresholded refined concepts passed to the same task head.
- `refined_masked_only_*`: only corrupted positions use refined values; uncorrupted
  positions are restored to the original concept vector.
- `base_to_refined_soft_c_l1_mean`: average continuous concept movement.
- `base_to_refined_soft_c_binary_flip_rate`: binary concept change rate.
- `base_to_refined_soft_task_acc_delta`: task accuracy change after soft refinement.
- `soft_leakage_probe_score_vs_binary_flip`: diagnostic ranking score, not a proof.

Interpretation: if `refined_soft` causes a large task drop while concept binary
flip rate and concept metrics change little, the task head may be relying on
soft concept probability geometry beyond binary concept semantics.
