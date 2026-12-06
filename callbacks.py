import json
import torch
import os
import pandas as pd
import pytorch_lightning as pl
from pathlib import Path
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from metrics import compute_metric

def _json_safe_config(obj):
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(obj):
            return OmegaConf.to_container(obj, resolve=True)
    except Exception:
        pass

    if isinstance(obj, dict):
        return {str(k): _json_safe_config(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_config(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "items"):
        return {str(k): _json_safe_config(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {
            str(k): _json_safe_config(v)
            for k, v in vars(obj).items()
            if not str(k).startswith("_")
        }
    return str(obj)


def _get_model_config(pl_module):
    if hasattr(pl_module, "hparams") and "cfgs" in pl_module.hparams:
        return _json_safe_config(pl_module.hparams["cfgs"])
    for attr in ["cfgs", "configs"]:
        if hasattr(pl_module, attr):
            return _json_safe_config(getattr(pl_module, attr))
    return None


def _nested_get(obj, path, default=None):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
        else:
            if not hasattr(cur, part):
                return default
            cur = getattr(cur, part)
    return cur


def _key_hparams(config):
    if config is None:
        return {}
    keys = [
        "exp_name",
        "seed",
        "device",
        "model.backbone",
        "model.A_init_path",
        "model.oracle_task_head_init_path",
        "model.refined_concept_loss_balanced",
        "model.train_time_denoising",
        "model.denoising_balance_corruption_by_label",
        "model.denoising_balance_clean_uncertain_by_label",
        "model.denoising_corruption_ratio",
        "model.denoising_gt_ratio",
        "model.denoising_clean_uncertain_ratio",
        "model.denoising_corrupt_uncertainty_value",
        "model.denoising_gt_uncertainty_value",
        "model.denoising_clean_uncertain_value",
        "model.denoising_false_negative_value",
        "model.denoising_false_positive_value",
        "model.denoising_corruption_mode",
        "model.init_update_scale",
        "model.num_refine_steps",
        "model.stage1_epochs",
        "model.trainable_A",
        "model.learnable_update_scale",
        "model.freeze_pre_concept_model",
        "model.coef_kl",
        "model.coef_raw_task_stage2",
        "model.coef_refined_h1_task",
        "model.coef_denoising_refined_task",
        "model.coef_denoising_refined_h1_task",
        "model.coef_denoising_refined_concept",
        "model.coef_denoising_repair",
        "model.coef_denoising_clean_uncertain",
        "model.coef_denoising_direction",
        "model.denoising_direction_margin",
        "model.denoising_clean_direction_margin",
        "model.coef_task_loss",
        "model.coef_concept_loss",
        "model.coef_refined_concept_bce",
        "model.coef_refined_concept_aug_bce",
        "model.coef_refinement_direction",
        "model.coef_relation_direction",
        "model.coef_logic",
        "model.coef_au",
        "model.coef_uncertainty_error",
        "model.coef_uncertainty_rank",
        "model.uncertainty_rank_margin",
        "model.coef_uncertainty_tail_rank",
        "model.uncertainty_tail_rank_margin",
        "model.uncertainty_tail_rank_fraction",
        "data.dataset",
        "data.batch_size",
        "data.img_size",
        "data.n_concepts",
        "data.n_classes",
        "data.label_col",
        "opt.lr_f",
        "opt.lr_g",
        "opt.max_epochs",
    ]
    out = {}
    for key in keys:
        value = _nested_get(config, key)
        if value is not None:
            out[key] = value
    return out


class ComputeMetric(Callback):

    def __init__(self, exp_name=None, save_root="eval_results"):
        self.exp_name = exp_name
        self.save_root = save_root
        self.reset()

    def reset(self):
        self.y_raw_pred = []
        self.y_refined_pred = []
        self.y_true = []
        self.c_raw_pred = []
        self.c_refined_pred = []
        self.c_true = []

    def _unpack_batch(self, batch):
        if len(batch) == 4:
            _, y, c, _ = batch
        else:
            _, y, c = batch
        return y, c

    # ========== VALIDATION ==========
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        y, c = self._unpack_batch(batch)
        self.y_raw_pred.append(outputs["y_raw"].detach().cpu())
        self.y_refined_pred.append(outputs["y_refined"].detach().cpu())
        self.c_raw_pred.append(outputs["c_raw"].detach().cpu())
        self.c_refined_pred.append(outputs["c_refined"].detach().cpu())
        self.y_true.append(y.detach().cpu())
        self.c_true.append(c.detach().cpu())

    def on_validation_epoch_end(self, trainer, pl_module):
        self._compute_and_log(pl_module, stage="validation")

    # ========== TEST ==========
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        y, c = self._unpack_batch(batch)
        self.y_raw_pred.append(outputs["y_raw"].detach().cpu())
        self.y_refined_pred.append(outputs["y_refined"].detach().cpu())
        self.c_raw_pred.append(outputs["c_raw"].detach().cpu())
        self.c_refined_pred.append(outputs["c_refined"].detach().cpu())
        self.y_true.append(y.detach().cpu())
        self.c_true.append(c.detach().cpu())

    def on_test_epoch_end(self, trainer, pl_module):
        metrics = self._compute_and_log(pl_module, stage="test")
        checkpoint_label = getattr(trainer, "_test_checkpoint_label", "unknown")
        self._save_test_metrics(trainer, pl_module, metrics, checkpoint_label=checkpoint_label)

    # ========== SHARED ==========
    def _compute_and_log(self, pl_module, stage):
        y_raw = torch.cat(self.y_raw_pred, dim=0)
        y_refined = torch.cat(self.y_refined_pred, dim=0)
        c_raw = torch.cat(self.c_raw_pred, dim=0)
        c_refined = torch.cat(self.c_refined_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        c_true = torch.cat(self.c_true, dim=0)

        # Compute metrics
        (c_raw_acc, c_raw_f1), (y_raw_acc, y_raw_f1) = compute_metric(c_raw, y_raw, c_true, y_true)
        (c_refined_acc, c_refined_f1), (y_refined_acc, y_refined_f1) = compute_metric(c_refined, y_refined, c_true, y_true)

        # ========== Logger ==========
        pl_module.log(f"{stage}/c_raw_acc", c_raw_acc, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/c_raw_f1", c_raw_f1, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/c_refined_acc", c_refined_acc, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/c_refined_f1", c_refined_f1, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/y_raw_acc", y_raw_acc, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/y_raw_f1", y_raw_f1, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/y_refined_acc", y_refined_acc, on_epoch=True, prog_bar=False, logger=True)
        pl_module.log(f"{stage}/y_refined_f1", y_refined_f1, on_epoch=True, prog_bar=False, logger=True)

        # ========== Progress Bar ==========
        pl_module.log("c_raw_acc", c_raw_acc, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("c_refined_acc", c_refined_acc, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("c_raw_f1", c_raw_f1, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("c_refined_f1", c_refined_f1, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("y_raw_acc", y_raw_acc, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("y_refined_acc", y_refined_acc, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("y_raw_f1", y_raw_f1, on_epoch=True, prog_bar=True, logger=False)
        pl_module.log("y_refined_f1", y_refined_f1, on_epoch=True, prog_bar=True, logger=False)

        self.reset()
        return {
            f"{stage}/c_raw_acc": float(c_raw_acc),
            f"{stage}/c_raw_f1": float(c_raw_f1),
            f"{stage}/c_refined_acc": float(c_refined_acc),
            f"{stage}/c_refined_f1": float(c_refined_f1),
            f"{stage}/y_raw_acc": float(y_raw_acc),
            f"{stage}/y_raw_f1": float(y_raw_f1),
            f"{stage}/y_refined_acc": float(y_refined_acc),
            f"{stage}/y_refined_f1": float(y_refined_f1),
        }

    def _save_test_metrics(self, trainer, pl_module, metrics, checkpoint_label="unknown"):
        exp_name = self.exp_name
        if exp_name is None:
            exp_name = getattr(getattr(trainer, "datamodule", None), "exp_name", None)
        if exp_name is None:
            exp_name = "experiment"

        out_dir = Path(self.save_root) / str(exp_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"test_metrics_{checkpoint_label}.json"
        # Public test-report contract: compare the concept path only.
        # For our model, the reported path is the refined concept / refined task path.
        report_metrics = {
            "c_acc": metrics["test/c_refined_acc"],
            "c_f1": metrics["test/c_refined_f1"],
            "y_acc": metrics["test/y_refined_acc"],
            "y_f1": metrics["test/y_refined_f1"],
            "c_raw_acc": metrics["test/c_raw_acc"],
            "c_raw_f1": metrics["test/c_raw_f1"],
            "y_raw_acc": metrics["test/y_raw_acc"],
            "y_raw_f1": metrics["test/y_raw_f1"],
        }
        config = _get_model_config(pl_module)
        payload = {
            "exp_name": str(exp_name),
            "checkpoint": str(checkpoint_label),
            "key_hparams": _key_hparams(config),
            "config": config,
            "metrics": report_metrics,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        pass


class RelationMonitor(Callback):
    """Monitor statistics of refined relation matrices."""
    def on_validation_epoch_end(self, trainer, pl_module):
        gnn = pl_module.concept_relation_net
        with torch.no_grad():
            A_co, A_imp, A_exc = gnn.get_A()
            pl_module.log("relation_refined/A_co_mean", A_co.mean(), on_epoch=True)
            pl_module.log("relation_refined/A_imp_mean", A_imp.mean(), on_epoch=True)
            pl_module.log("relation_refined/A_exc_mean", A_exc.mean(), on_epoch=True)
            pl_module.log("relation_refined/A_co_std", A_co.std(), on_epoch=True)
            pl_module.log("relation_refined/A_imp_std", A_imp.std(), on_epoch=True)
            pl_module.log("relation_refined/A_exc_std", A_exc.std(), on_epoch=True)


class ExportConceptRelations(Callback):
    """Export refined relation matrices to Excel."""
    def __init__(self, save_dir: str, filename: str = "concept_relations_refined.xlsx", export_on_test_end: bool = True):
        super().__init__()
        self.save_dir = save_dir
        self.filename = filename
        self.export_on_test_end = export_on_test_end

    def _get_concept_names(self, trainer):
        dm = trainer.datamodule
        if dm is None or not hasattr(dm, "concept_list"):
            raise RuntimeError("datamodule missing concept_list")
        return list(dm.concept_list)

    @staticmethod
    def _to_df(mat, names):
        mat = mat.detach().float().cpu().numpy()
        return pd.DataFrame(mat, index=names, columns=names)

    def _export(self, trainer, pl_module, suffix=""):
        os.makedirs(self.save_dir, exist_ok=True)
        names = self._get_concept_names(trainer)
        A_co, A_imp, A_exc = pl_module.concept_relation_net.get_A()
        dfs = {
            "A_co_refined": self._to_df(A_co, names),
            "A_imp_refined": self._to_df(A_imp, names),
            "A_exc_refined": self._to_df(A_exc, names),
        }
        base, ext = os.path.splitext(self.filename)
        out_path = os.path.join(self.save_dir, f"{base}{suffix}{ext}")
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            for sheet_name, df in dfs.items():
                df.to_excel(writer, sheet_name=sheet_name)
        pass

    def on_test_end(self, trainer, pl_module):
        if self.export_on_test_end:
            self._export(trainer, pl_module, suffix="_test")


class ExtractRelations(Callback):
    """Extract refined concept relations to txt file."""
    def __init__(self, exp_name, threshold=0.7, save_dir="./relations"):
        self.threshold = threshold
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.save_path = save_dir / f"{exp_name}_relations_refined.txt"
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

    def on_predict_end(self, trainer, pl_module):
        gnn = pl_module.concept_relation_net
        with torch.no_grad():
            A_co, A_imp, A_exc = gnn.get_A()
            A_co, A_imp, A_exc = A_co.cpu(), A_imp.cpu(), A_exc.cpu()

        C = A_co.shape[0]
        if hasattr(trainer.datamodule, "concept_list"):
            concept_names = trainer.datamodule.concept_list
        else:
            concept_names = [f"C{i}" for i in range(C)]

        relations = []
        for i in range(C):
            for j in range(i + 1, C):
                if A_co[i, j] > self.threshold:
                    relations.append(f"[CO] {concept_names[i]} <-> {concept_names[j]} (w={A_co[i,j]:.3f})")
        for i in range(C):
            for j in range(C):
                if i != j and A_imp[i, j] > self.threshold:
                    relations.append(f"[IMP] {concept_names[i]} -> {concept_names[j]} (w={A_imp[i,j]:.3f})")
        for i in range(C):
            for j in range(i + 1, C):
                if A_exc[i, j] > self.threshold:
                    relations.append(f"[EXC] {concept_names[i]} x {concept_names[j]} (w={A_exc[i,j]:.3f})")

        with open(self.save_path, "w") as f:
            for r in relations:
                f.write(r + "\n")
        pass


class FixedCheckpointCleanup(Callback):
    def __init__(self, dirpath):
        self.dirpath = Path(dirpath)

    def on_fit_start(self, trainer, pl_module):
        self.dirpath.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.ckpt", "*.pt"):
            for path in self.dirpath.glob(pattern):
                path.unlink()


class FixedPtModelCheckpoint(ModelCheckpoint):
    FILE_EXTENSION = ".pt"


class FixedLastCheckpoint(Callback):
    def __init__(self, dirpath, filename="last.pt"):
        self.dirpath = Path(dirpath)
        self.filename = filename
        self.last_model_path = str(self.dirpath / self.filename)

    def _save(self, trainer):
        self.dirpath.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(self.last_model_path, weights_only=True)

    def on_train_epoch_end(self, trainer, pl_module):
        self._save(trainer)

    def on_train_end(self, trainer, pl_module):
        self._save(trainer)


def get_callbacks(cfgs):
    eval_save_dir = getattr(getattr(cfgs, "eval", {}), "save_dir", "eval_results")
    relations_save_dir = getattr(getattr(cfgs, "relations", {}), "save_dir", "./relations")
    callbacks = [
        ComputeMetric(exp_name=cfgs.exp_name, save_root=eval_save_dir),
        RelationMonitor(),
        ExtractRelations(cfgs.exp_name, threshold=0.5, save_dir=relations_save_dir),
        ExportConceptRelations(
            save_dir=f"{cfgs.xlxs.save_dir}/{cfgs.exp_name}",
            filename="concept_relations_refined.xlsx",
            export_on_test_end=True,
        )
    ]

    if cfgs.log.logger:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    if cfgs.ckpt.saving:
        ckpt_dir = f"{cfgs.ckpt.save_dir}/{cfgs.exp_name}"
        callbacks.append(FixedCheckpointCleanup(ckpt_dir))
        callbacks.append(FixedPtModelCheckpoint(
            dirpath=ckpt_dir,
            monitor="validation/y_refined_acc",
            mode="max",
            save_top_k=1,
            save_last=False,
            save_weights_only=True,
            filename="best",
            enable_version_counter=False,
        ))
        callbacks.append(FixedLastCheckpoint(ckpt_dir))

    return callbacks
