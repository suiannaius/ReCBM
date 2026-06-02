# Case Study

This folder contains a standalone ReCBM case-study selector. It does not modify training, evaluation, or plotting code.

Use the `cbm` environment. The default `SEL` environment in this workspace may not have PyYAML.

Run:

```bash
/home/suian/miniconda3/envs/cbm/bin/python case_study/select_and_plot_cases.py \
  --datasets skin,wbc,chexpert,cub112 \
  --experiments flip,missing,uncertainty_recovery \
  --max-cases-per-experiment 3 \
  --output-dir case_study/results \
  --device 1 \
  --seed 0
```

Selection criteria:

- `flip` and `missing`: task prediction must change from wrong to correct. The selected concepts either cross the binary threshold from wrong to correct, or move closer to the ground truth by at least `--min-l1-improvement`.
- `missing_positive`: generated automatically when `missing` is requested. It highlights GT-positive concepts that move from missing value 0.5 closer to 1 while the task prediction changes from wrong to correct.
- `uncertainty_recovery`: raw concept values are not directly replaced. Only uncertainty is intervened before refinement. A case is kept when task prediction changes from wrong to correct and selected concepts either become correct or move closer to GT.

Plot format:

- The figure does not plot concept probabilities and does not use a table. It shows the original image, metric cards, and concept chips with colored digits.
- Metric cards report per-case Concept F1, Concept Acc, Concept L1-to-GT, and GT task probability before/after refinement.
- Each chip shows `GT`, `before`, and `after` as binary digits. Red means wrong, green means correct, and yellow means missing/closer to GT.
- Concept chips are balanced when possible: up to five `1 -> 0` corrections and five `0 -> 1` corrections are shown. If one direction has fewer than five, the plot fills with the best remaining corrected/improved concepts.
- Exact probabilities and uncertainty values are kept in each `metadata.json`. The plot no longer prints `u up`/`u down`; those mean uncertainty was increased/decreased before refinement.

Each selected case contains:

- `case.png`: original image plus metric cards and binary concept chips.
- `original.*`: copied source image.
- `metadata.json`: labels, predictions, repaired/improved concept names, values, and uncertainty changes.
