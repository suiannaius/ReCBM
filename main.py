"""Train ReCBM with the two stages described in the main paper and Appendix E.

Stage 1 trains the encoder, evidential concept predictor, and task predictor.
The callback switches to Stage 2, freezes the encoder and concept predictor,
initializes the task predictor from Stage 1, and optimizes relational
refinement. The final ``last.pt`` checkpoint is used by the reported standard
evaluation and analysis scripts.
"""

import pytorch_lightning as pl
from models.crf import ReCBM
from utils import setup_logger
from configs import get_configs
from data import get_datamodules
from callbacks import get_callbacks


def main(configs):
    logger = setup_logger(configs)
    model = ReCBM(configs)
    datamodule = get_datamodules(configs)
    callbacks = get_callbacks(configs)

    use_cpu = configs.device == "cpu"
    trainer = pl.Trainer(
        accelerator="cpu" if use_cpu else "auto",
        devices=1 if use_cpu else [configs.device],
        logger=logger,
        max_epochs=configs.opt.max_epochs,
        log_every_n_steps=configs.log.log_every_n_steps,
        callbacks=callbacks,
        check_val_every_n_epoch=configs.log.val_every_n_epoch,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, datamodule=datamodule)
    # Evaluate both the final checkpoint and the validation-selected best checkpoint.
    trainer._test_checkpoint_label = "last"
    trainer.test(ckpt_path="last", datamodule=datamodule)
    trainer._test_checkpoint_label = "best"
    trainer.test(ckpt_path="best", datamodule=datamodule)

    # extract rules
    trainer.predict(model, datamodule=datamodule)


if __name__ == "__main__":
    configs = get_configs()
    main(configs)
