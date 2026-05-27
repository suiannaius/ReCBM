import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from callbacks import ComputeMetric
from configs import get_configs
from data import get_datamodules
from models.crf import ReCBM


def build_configs(config_argv):
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]] + config_argv
        return get_configs()
    finally:
        sys.argv = old_argv


def resolve_checkpoint(configs, ckpt_arg):
    ckpt_dir = Path(configs.ckpt.save_dir) / configs.exp_name
    if ckpt_arg == "last":
        return ckpt_dir / "last.ckpt", "last"
    if ckpt_arg == "best":
        matches = sorted(ckpt_dir.glob("best-*.ckpt"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly one best checkpoint in {ckpt_dir}, found {len(matches)}.")
        return matches[0], "best"

    ckpt_path = Path(ckpt_arg)
    label = ckpt_path.stem
    if label.startswith("best-"):
        label = "best"
    return ckpt_path, label


def main():
    parser = argparse.ArgumentParser("Retest an existing ReCBM checkpoint and rewrite eval_results/*/test_metrics_*.json")
    parser.add_argument("--configs", required=True)
    parser.add_argument("--ckpt", default="last", help="'last', 'best', or an explicit .ckpt path.")
    parser.add_argument("--label", default=None, help="Output label, e.g. last or best. Defaults from --ckpt.")
    parser.add_argument("--device", type=int, default=None, help="Override configs.device for this test run.")
    args, config_overrides = parser.parse_known_args()

    configs = build_configs(["--configs", args.configs] + config_overrides)
    if args.device is not None:
        configs.device = args.device

    ckpt_path, default_label = resolve_checkpoint(configs, args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(str(ckpt_path))

    model = ReCBM(configs)
    datamodule = get_datamodules(configs)
    trainer = pl.Trainer(
        devices=[configs.device],
        logger=False,
        callbacks=[ComputeMetric(exp_name=configs.exp_name)],
        num_sanity_val_steps=0,
    )
    trainer._test_checkpoint_label = args.label or default_label
    trainer.test(model, ckpt_path=str(ckpt_path), datamodule=datamodule)


if __name__ == "__main__":
    main()
