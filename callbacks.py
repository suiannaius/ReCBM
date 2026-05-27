# callbacks_final.py
import json
import torch
import os
import pandas as pd
import pytorch_lightning as pl
from pathlib import Path
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from metrics import compute_metric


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

    # ========== VALIDATION ==========
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        _, y, c = batch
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
        _, y, c = batch
        self.y_raw_pred.append(outputs["y_raw"].detach().cpu())
        self.y_refined_pred.append(outputs["y_refined"].detach().cpu())
        self.c_raw_pred.append(outputs["c_raw"].detach().cpu())
        self.c_refined_pred.append(outputs["c_refined"].detach().cpu())
        self.y_true.append(y.detach().cpu())
        self.c_true.append(c.detach().cpu())

    def on_test_epoch_end(self, trainer, pl_module):
        metrics = self._compute_and_log(pl_module, stage="test")
        checkpoint_label = getattr(trainer, "_test_checkpoint_label", "unknown")
        self._save_test_metrics(trainer, metrics, checkpoint_label=checkpoint_label)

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

    def _save_test_metrics(self, trainer, metrics, checkpoint_label="unknown"):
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
        payload = {
            "exp_name": str(exp_name),
            "checkpoint": str(checkpoint_label),
            "metrics": report_metrics,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[saved] {out_path}")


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
        print(f"[ExportConceptRelations] Saved: {out_path}")

    def on_test_end(self, trainer, pl_module):
        if self.export_on_test_end:
            self._export(trainer, pl_module, suffix="_test")


class ExtractRelations(Callback):
    """Extract refined concept relations to txt file."""
    def __init__(self, exp_name, threshold=0.7):
        self.threshold = threshold
        save_dir = Path("./relations")
        save_dir.mkdir(exist_ok=True)
        self.save_path = save_dir / f"{exp_name}_relations_refined.txt"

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
        print(f"[ExtractRelations] Saved {len(relations)} relations to {self.save_path}")


def get_callbacks(cfgs):
    callbacks = [
        ComputeMetric(exp_name=cfgs.exp_name),
        RelationMonitor(),
        ExtractRelations(cfgs.exp_name, threshold=0.5),
        ExportConceptRelations(
            save_dir=f"{cfgs.xlxs.save_dir}/{cfgs.exp_name}",
            filename="concept_relations_refined.xlsx",
            export_on_test_end=True,
        )
    ]

    if cfgs.log.logger:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    if cfgs.ckpt.saving:
        # Save checkpoint for both refined and raw path task heads
        callbacks.append(ModelCheckpoint(
            dirpath=f"{cfgs.ckpt.save_dir}/{cfgs.exp_name}",
            monitor="validation/y_refined_acc",
            mode="max",
            save_top_k=1,
            save_last=True,
            save_weights_only=True,
            filename="best-{epoch:02d}-{validation/y_refined_acc:.4f}",
        ))
        # callbacks.append(ModelCheckpoint(
        #     dirpath=f"{cfgs.ckpt.save_dir}/{cfgs.exp_name}",
        #     monitor="validation/y_raw_acc",
        #     mode="max",
        #     save_top_k=1,
        #     save_last=True,
        #     save_weights_only=True,
        #     filename="best_raw-{epoch:02d}-{validation/y_raw_acc:.4f}",
        # ))

    return callbacks