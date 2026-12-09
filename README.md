# ReCBM

Implementation of **ReCBM: Uncertainty-Gated Relational Reasoning for Concept Bottleneck Models** (AAAI 2027). ReCBM uses concept uncertainty and learned co-occurrence, implication, and exclusion relations to refine concept predictions before classification.

## Install

Use Python 3.10 and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Train and evaluate on Synthetic

```bash
python data/generate_synthetic.py --seed 42
python tools/precompute_A_init.py --configs configs/synthetic.yaml \
    --save_pt A_inits/synthetic_Ainit.pt
python main.py --configs configs/synthetic.yaml
python eval_experiments/eval_random_flip.py --dataset synthetic --exp-name synthetic \
    --split test --flip-mode hard --uncertainty-target 1.0 --seed 42 \
    --sweep-ratios 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1
python eval_experiments/eval_concept_missing.py --dataset synthetic --exp-name synthetic \
    --split test --missing-value 0.5 --uncertainty-target 1.0 --seed 42 \
    --sweep-ratios 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1
```

Training defaults to CUDA device 0. Pass `--device cpu` to train on a CPU. Training produces `last.pt` and the validation-selected `best.pt` under `checkpoints/<experiment>/`. The commands above evaluate `last.pt`. Use `--ckpt` to select another checkpoint.

## Image datasets

| Dataset | Preparation | Config |
| --- | --- | --- |
| [CUB-200-2011](https://caltechvisionlab.github.io/datasets/cub_200_2011/) | Extract the image archive and run the preprocessing command below to create the 112-concept splits. | `configs/cub_112.yaml` |
| [WBCAtt](https://rose1.ntu.edu.sg/dataset/WBCAtt/) | Unpack the PBC images into `Datasets/PBC/raw_data/`, with the class folders directly inside it. Place the [original WBCAtt CSV splits](https://github.com/apple2373/wbcatt/tree/main/submission) in `Datasets/PBC/meta_data/` as `train.csv`, `valid.csv`, and `test.csv`. | `configs/wbc.yaml` |

```bash
python data/preprocess_cub_112.py --cub_root Datasets/CUB_200_2011 \
    --save_dir Datasets/CUB_processed_112 --seed 42
```

Use the corresponding config for relation initialization and training. For `--save_pt`, use the config's `model.A_init_path` (`A_inits/cub112_Ainit.pt` or `A_inits/wbc_Ainit.pt`). The image encoder loads ImageNet weights from torchvision.

## ReCBM analyses

- `eval_experiments/eval_intervention_recovery_uncertainty.py` evaluates uncertainty-only recovery. For the paper protocol, use hard flips with `--corruption-ratio 0.3 --intervention-mode both`.
- `counterfactual_experiments/eval_counterfactual.py` compares matching counterfactual edits at two uncertainty levels.
- `minset_extraction/` implements global and class-specific sufficient concept set evaluation.
- `ablation_study/run_ablation.py` runs the relation and gating ablations. For example, run `python ablation_study/run_ablation.py --dataset synthetic --ablation no_gating --seed 0` after preparing the synthetic data and relation initialization.

The code is available under the [MIT License](LICENSE).
