import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from utils import get_backbones
# from metrics import compute_metric
from metrics import compute_concept_metric, compute_task_metric_from_pred
from losses import (
    loss_concept,
    kl_loss_c,
    co_occurrence_loss,
    implication_loss,
    exclusion_loss,
    concept_consistency_loss,
    concept_logic_loss,
    concept_au_loss,
)


def compute_A(A_raw, symmetric=False):
    """
    Map raw matrix to (0,1), optionally enforce symmetry.
    Diagonal is cleared later in get_A().
    """
    A = torch.sigmoid(A_raw)
    if symmetric:
        A = 0.5 * (A + A.t())
    return A


class ConceptRelationNet(nn.Module):
    """
    Probability-space message passing for concept refinement.

    Design:
      - coexistence:      p_i should approach p_j       -> signed residual (p_i - p_j)
      - implication i->j: p_i <= p_j                   -> one-sided violation relu(p_i - p_j)
      - exclusion:        p_i + p_j <= 1               -> one-sided violation relu(p_i + p_j)

    Uncertainty roles are disentangled:
      - source reliability:   1 - u_i   (more certain source sends stronger message)
      - receiver update gate: u_j       (more uncertain receiver is easier to modify)
      - receiver anchor gate: 1 - u_j   (more certain receiver stays closer to p_raw)
    """
    def __init__(
        self,
        n_concepts,
        init_update_scale=0.1,
        num_refine_steps=5,
        eps=1e-6,
        learnable_update_scale=True,
    ):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.num_refine_steps = int(num_refine_steps)
        self.eps = float(eps)
        self.learnable_update_scale = bool(learnable_update_scale)

        self.A_co_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_imp_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_exc_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))

        self.log_update_scale = nn.Parameter(torch.log(torch.tensor(float(init_update_scale))))
        self.log_lambda_co = nn.Parameter(torch.tensor(0.0))
        self.log_lambda_imp = nn.Parameter(torch.tensor(0.0))
        self.log_lambda_exc = nn.Parameter(torch.tensor(0.0))

        self.register_buffer("eye", torch.eye(n_concepts))

    def get_A(self):
        A_co = compute_A(self.A_co_raw, symmetric=True)
        A_imp = compute_A(self.A_imp_raw, symmetric=False)
        A_exc = compute_A(self.A_exc_raw, symmetric=True)

        eye = self.eye.to(device=A_co.device, dtype=A_co.dtype)
        A_co = A_co * (1.0 - eye)
        A_imp = A_imp * (1.0 - eye)
        A_exc = A_exc * (1.0 - eye)
        return A_co, A_imp, A_exc

    def _positive_lambdas(self):
        return {
            "co": torch.exp(self.log_lambda_co),
            "imp": torch.exp(self.log_lambda_imp),
            "exc": torch.exp(self.log_lambda_exc),
        }

    def _positive_update_scale(self):
        return torch.exp(self.log_update_scale)

    def _normalize_message(self, msg, weight, dim):
        return msg.sum(dim=dim) / (weight.sum(dim=dim) + self.eps)

    def _get_uncertainty_gates(self, u):
        """
        u: [B, C] in [0,1]
        source_gate:    certain source sends stronger message
        receiver_gate:   uncertain receiver is easier to update
        anchor_gate: certain receiver stays closer to p_raw
        """
        source_gate = (1.0 - u).clamp(0.0, 1.0)
        receiver_gate = u.clamp(0.0, 1.0)
        anchor_gate = (1.0 - u).clamp(0.0, 1.0)
        return source_gate, receiver_gate, anchor_gate

    def _single_step(self, p, u, A_co, A_imp, A_exc):
        """
        p, p_raw, u: [B, C]
        A_*: [C, C]
        Returns p_next and stats.
        """
        lambdas = self._positive_lambdas()
        if self.learnable_update_scale:
            update_scale = self._positive_update_scale()
        else:
            update_scale = p.new_tensor(1.0)

        source_gate, receiver_gate, _ = self._get_uncertainty_gates(u)

        # pair tensor convention: [B, source_i, target_j]
        p_source = p.unsqueeze(2)                  # [B, C, 1]
        p_target = p.unsqueeze(1)                  # [B, 1, C]
        source_gate_ij = source_gate.unsqueeze(2)     # [B, C, 1]

        # 1) Coexistence: push target toward reliable neighbors.
        W_co = A_co.unsqueeze(0) * source_gate_ij
        co_msg = W_co * (p_source - p_target)
        delta_co = self._normalize_message(co_msg, W_co, dim=1)  # aggregate incoming source_i -> target_j

        # 2) Implication i -> j: if p_i > p_j, lift j upward.
        imp_violation = F.relu(p_source - p_target)
        W_imp = A_imp.unsqueeze(0) * source_gate_ij
        imp_msg = W_imp * imp_violation
        delta_imp = self._normalize_message(imp_msg, W_imp, dim=1)

        # 3) Exclusion: if p_i + p_j > 1, suppress target j.
        exc_violation = F.relu(p_source + p_target - 1.0)
        W_exc = A_exc.unsqueeze(0) * source_gate_ij
        exc_msg = -W_exc * exc_violation
        delta_exc = self._normalize_message(exc_msg, W_exc, dim=1)

        delta_total = (
            lambdas["co"] * delta_co
            + lambdas["imp"] * delta_imp
            + lambdas["exc"] * delta_exc
        )

        p_next = (p + update_scale * receiver_gate * delta_total).clamp(self.eps, 1.0 - self.eps)

        stats = {
            "update_scale": update_scale.detach(),
            "lambda_co": lambdas["co"].detach(),
            "lambda_imp": lambdas["imp"].detach(),
            "lambda_exc": lambdas["exc"].detach(),
            "delta_co_abs": delta_co.abs().mean().detach(),
            "delta_imp_abs": delta_imp.abs().mean().detach(),
            "delta_exc_abs": delta_exc.abs().mean().detach(),
            "delta_total_abs": delta_total.abs().mean().detach(),
            "receiver_gate_mean": receiver_gate.mean().detach(),
            "source_gate_mean": source_gate.mean().detach(),
        }
        return p_next, stats

    def forward(self, p_raw, u):
        A_co, A_imp, A_exc = self.get_A()
        stats_per_step = []

        p = p_raw
        for _ in range(self.num_refine_steps):
            p, step_stats = self._single_step(p, u, A_co, A_imp, A_exc)
            stats_per_step.append(step_stats)

        _, _, anchor_gate = self._get_uncertainty_gates(u)
        p_refined = anchor_gate * p_raw + (1.0 - anchor_gate) * p
        p_refined = p_refined.clamp(self.eps, 1.0 - self.eps)

        if len(stats_per_step) > 0:
            final_stats = stats_per_step[-1]
        else:
            final_stats = {
                "update_scale": self._positive_update_scale().detach(),
                "lambda_co": torch.exp(self.log_lambda_co).detach(),
                "lambda_imp": torch.exp(self.log_lambda_imp).detach(),
                "lambda_exc": torch.exp(self.log_lambda_exc).detach(),
                "delta_co_abs": torch.zeros((), device=p.device),
                "delta_imp_abs": torch.zeros((), device=p.device),
                "delta_exc_abs": torch.zeros((), device=p.device),
                "delta_total_abs": torch.zeros((), device=p.device),
                "receiver_gate_mean": u.mean().detach(),
                "source_gate_mean": (1.0 - u).mean().detach(),
            }

        return {
            "p_raw": p_raw,
            "p_refined": p_refined,
            "u": u,
            "A_co": A_co,
            "A_imp": A_imp,
            "A_exc": A_exc,
            "refine_stats": stats_per_step,
            **final_stats,
        }


class TaskHeadFromConceptProb(nn.Module):
    def __init__(self, n_concepts, n_classes, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            self.fc = nn.Linear(n_concepts, n_classes)
        else:
            self.fc = nn.Sequential(
                nn.Linear(n_concepts, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, n_classes),
            )

    def forward(self, p_concept):
        return self.fc(p_concept)


class EGCBM(pl.LightningModule):
    def __init__(self, cfgs):
        super().__init__()
        self.save_hyperparameters()

        self.opt_cfgs = cfgs.opt
        self.n_concepts = cfgs.data.n_concepts
        self.n_classes = cfgs.data.n_classes

        self.concept_weight = cfgs.model.coef_cocnept_loss
        self.task_weight = cfgs.model.coef_task_loss
        self.l2_weight = cfgs.model.l2_weight
        self.relation_weight = cfgs.model.relation_weight
        self.coef_refined_concept = cfgs.model.coef_refined_concept
        self.coef_consistency = cfgs.model.coef_consistency
        self.coef_kl = cfgs.model.coef_kl
        self.coef_au = cfgs.model.coef_au
        self.trainable_A = cfgs.model.trainable_A
        self.freeze_pre_concept_model = cfgs.model.freeze_pre_concept_model
        if self.trainable_A:
            self.coef_logic = cfgs.model.coef_logic
        else:
            self.coef_logic = 0.0

        self.annealing_steps = 10

        self.loss_concept = loss_concept
        self.loss_kl_c = kl_loss_c

        self.pre_concept_model, n_features = get_backbones(cfgs.model.backbone)

        self.concept_context_generators = nn.ModuleList()
        for _ in range(self.n_concepts):
            layer = nn.Linear(n_features, 2)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
            self.concept_context_generators.append(layer)

        self.concept_gnn = ConceptRelationNet(
            n_concepts=self.n_concepts,
            init_update_scale=getattr(cfgs.model, "init_update_scale", 0.1),
            num_refine_steps=getattr(cfgs.model, "num_refine_steps", 5),
            learnable_update_scale=getattr(cfgs.model, "learnable_update_scale", True),
        )
        self.task_head = TaskHeadFromConceptProb(self.n_concepts, self.n_classes, hidden_dim=None)

        self.A_init_path = getattr(cfgs.model, "A_init_path", None)

        self.automatic_optimization = False
        self.stage1_epochs = getattr(cfgs.model, "stage1_epochs", 20)
        self._stepped_f = False
        self._stepped_g = False
        self.use_refined_c_for_pred = cfgs.model.use_refined_c_for_pred
        self.train_y_true = []
        self.train_y_pred = []
        self.train_c_true = []
        self.train_c_pred_raw = []
        self.train_c_pred_refined = []

    def _set_requires_grad(self, module, flag: bool):
        if isinstance(module, (nn.ModuleList, list, tuple)):
            for m in module:
                for p in m.parameters():
                    p.requires_grad = flag
        else:
            for p in module.parameters():
                p.requires_grad = flag

    def _freeze_bn(self, module):
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    def _ramp(self, t, T=10):
        return min(1.0, max(0.0, t / float(T)))

    def forward(self, x):
        feature = self.pre_concept_model(x)

        alpha, beta = [], []
        for context_generator in self.concept_context_generators:
            context = context_generator(feature)
            alpha.append(F.softplus(context[:, 0]) + 1.0)
            beta.append(F.softplus(context[:, 1]) + 1.0)

        alpha = torch.stack(alpha, dim=1)
        beta = torch.stack(beta, dim=1)

        eps = 1e-6
        p_raw = (alpha / (alpha + beta)).clamp(eps, 1.0 - eps)
        u = (2.0 / (alpha + beta)).clamp(0.0, 1.0)

        gnn_out = self.concept_gnn(p_raw, u)
        p_refined = gnn_out["p_refined"]
        
        if self.use_refined_c_for_pred:
            logits_y = self.task_head(p_refined)
        else:
            logits_y = self.task_head(p_raw)

        return alpha, beta, p_raw, p_refined, u, logits_y, gnn_out

    def _run_step(self, batch):
        x, y, c = batch
        alpha, beta, p_raw, p_refined, u, logits_y, gnn_out = self.forward(x)
        A_co, A_imp, A_exc = gnn_out["A_co"], gnn_out["A_imp"], gnn_out["A_exc"]

        y_pred = torch.argmax(logits_y, dim=-1)
        concept_loss = self.loss_concept(alpha, beta, c)
        kl_weight = self._ramp(self.current_epoch, self.annealing_steps) * self.coef_kl
        kl_loss = self.loss_kl_c(alpha, beta, c)
        concept_total = concept_loss + kl_weight * kl_loss

        task_loss = F.cross_entropy(logits_y, y)

        L_co = co_occurrence_loss(p_refined, A_co)
        L_imp = implication_loss(p_refined, A_imp)
        L_exc = exclusion_loss(p_refined, A_exc)
        relation_core = L_co + L_imp + L_exc

        refined_concept_loss = F.binary_cross_entropy(p_refined, c.float())
        consistency_loss = concept_consistency_loss(p_raw, p_refined)
        logic_loss, conflict1, conflict2, conflict3 = concept_logic_loss(A_co, A_imp, A_exc)
        au_loss = concept_au_loss(
            p_raw=p_raw,
            u_raw=u,
            c_true=c,
            current_epoch=self.current_epoch,
            total_epoch=self.opt_cfgs.max_epochs,
            annealing_start=0.01,
        )

        result = {
            "kl_loss_c": kl_loss.detach(),
            "concept_loss": concept_loss.detach(),
            "refined_concept_loss": refined_concept_loss.detach(),
            "consistency_loss": consistency_loss.detach(),
            "conflict1_loss": conflict1.detach(),
            "conflict2_loss": conflict2.detach(),
            "conflict3_loss": conflict3.detach(),
            "task_loss": task_loss.detach(),
            "au_loss": au_loss.detach(),
            "L_co": L_co.detach(),
            "L_imp": L_imp.detach(),
            "L_exc": L_exc.detach(),
            "update_scale": gnn_out["update_scale"],
            "lambda_co": gnn_out["lambda_co"],
            "lambda_imp": gnn_out["lambda_imp"],
            "lambda_exc": gnn_out["lambda_exc"],
            "delta_co_abs": gnn_out["delta_co_abs"],
            "delta_imp_abs": gnn_out["delta_imp_abs"],
            "delta_exc_abs": gnn_out["delta_exc_abs"],
            "delta_total_abs": gnn_out["delta_total_abs"],
            "receiver_gate_mean": gnn_out["receiver_gate_mean"],
            "source_gate_mean": gnn_out["source_gate_mean"],
        }

        losses = {
            "concept_total": concept_total,
            "refined_concept_loss": refined_concept_loss,
            "task": task_loss,
            "relation_core": relation_core,
            "logic": logic_loss,
            "au": au_loss,
            "consistency": consistency_loss,
        }
        return losses, result, y.detach(), y_pred.detach(), c.detach(), p_raw.detach(), p_refined.detach()

    def training_step(self, batch, batch_idx):
        opt_f, opt_g = self.optimizers()
        # losses, result = self._run_step(batch)
        losses, result, y_true_batch, y_pred_batch, c_true_batch, p_raw_batch, p_refined_batch = self._run_step(batch)
        
        self.train_y_true.append(y_true_batch.cpu())
        self.train_y_pred.append(y_pred_batch.cpu())
        self.train_c_true.append(c_true_batch.cpu())
        self.train_c_pred_raw.append(p_raw_batch.cpu())
        self.train_c_pred_refined.append(p_refined_batch.cpu())

        e = self.current_epoch
        if e < self.stage1_epochs:
            loss = self.concept_weight * losses["concept_total"] + self.coef_au * losses["au"]
            opt_f.zero_grad()
            self.manual_backward(loss)
            opt_f.step()
            self._stepped_f = True
        else:
            if self.use_refined_c_for_pred:
                if self.freeze_pre_concept_model:
                    loss = (
                        self.task_weight * losses["task"]
                        + self.coef_refined_concept * losses["refined_concept_loss"]
                        + self.relation_weight * losses["relation_core"]
                        + self.coef_consistency * losses["consistency"]
                        + self.coef_logic * losses["logic"]
                    )
                else:
                    loss = (
                        self.task_weight * losses["task"]
                        + self.concept_weight * losses["concept_total"]
                        + self.coef_refined_concept * losses["refined_concept_loss"]
                        + self.relation_weight * losses["relation_core"]
                        + self.coef_consistency * losses["consistency"]
                        + self.coef_logic * losses["logic"]
                        + self.coef_au * losses["au"]
                    )
            else:
                if self.freeze_pre_concept_model:
                    loss = self.task_weight * losses["task"]
                else:
                    loss = (
                        self.task_weight * losses["task"]
                        + self.concept_weight * losses["concept_total"]
                    )

            if not self.freeze_pre_concept_model:
                opt_f.zero_grad()
            opt_g.zero_grad()
            self.manual_backward(loss)
            
            if not self.freeze_pre_concept_model:
                opt_f.step()
                self._stepped_f = True
            opt_g.step()
            self._stepped_g = True

        self.log("lr/f", opt_f.param_groups[0]["lr"], prog_bar=False, on_step=False, on_epoch=True)
        self.log("lr/g", opt_g.param_groups[0]["lr"], prog_bar=False, on_step=False, on_epoch=True)
        for name, val in result.items():
            if "loss" in name:
                self.log(f"loss (train)/{name}", val, prog_bar=False)
            else:
                self.log(f"metric (train)/{name}", val, prog_bar=False)
        self.log("loss (train)/total_loss", loss.detach(), prog_bar=True)
        return loss.detach()

    def validation_step(self, batch):
        x, _, _ = batch
        _, _, p_raw, p_refined_c, _, logits_y, _ = self.forward(x)
        c_prob = p_raw
        y_prob = torch.softmax(logits_y, dim=1)
        return {'y': y_prob.detach(), 'c': c_prob.detach(), 'c_refined': p_refined_c.detach()}

    def test_step(self, batch):
        return self.validation_step(batch)

    def predict_step(self, batch):
        return None

    def on_fit_start(self):
        if self.A_init_path is None or str(self.A_init_path).strip() == "":
            self.print("[A_init] no init path provided -> using default zero raw init")
            return
        if not os.path.exists(self.A_init_path):
            raise FileNotFoundError(f"A_init_path not found: {self.A_init_path}")

        ckpt = torch.load(self.A_init_path, map_location="cpu")
        dm = self.trainer.datamodule
        if ckpt.get("concept_names") is not None and hasattr(dm, "concept_list"):
            assert ckpt["concept_names"] == dm.concept_list, "Concept order mismatch!"

        with torch.no_grad():
            self.concept_gnn.A_co_raw.copy_(ckpt["A_co_raw_init"].to(self.concept_gnn.A_co_raw.device))
            self.concept_gnn.A_imp_raw.copy_(ckpt["A_imp_raw_init"].to(self.concept_gnn.A_imp_raw.device))
            self.concept_gnn.A_exc_raw.copy_(ckpt["A_exc_raw_init"].to(self.concept_gnn.A_exc_raw.device))
        print(f"[A_init] loaded from {self.A_init_path}", flush=True)

    def on_train_epoch_start(self):
        e = self.current_epoch
        s1 = self.stage1_epochs
        self._stepped_f = False
        self._stepped_g = False

        if e < s1:
            self._set_requires_grad(self.pre_concept_model, True)
            self._set_requires_grad(self.concept_context_generators, True)
            self._set_requires_grad(self.concept_gnn, False)
            self._set_requires_grad(self.task_head, False)
        
        else:
            self._set_requires_grad(self.pre_concept_model, self.freeze_pre_concept_model == False)
            self._set_requires_grad(self.concept_context_generators, self.freeze_pre_concept_model == False)
            self._set_requires_grad(self.concept_gnn, True)
            self._set_requires_grad(self.task_head, True)
            
            if self.freeze_pre_concept_model:
                self._freeze_bn(self.pre_concept_model)
                self.pre_concept_model.eval()
                for layer in self.concept_context_generators:
                    layer.eval()
            
            if not self.trainable_A:
                self.concept_gnn.A_co_raw.requires_grad = False
                self.concept_gnn.A_imp_raw.requires_grad = False
                self.concept_gnn.A_exc_raw.requires_grad = False

        self.train_y_true = []
        self.train_y_pred = []
        self.train_c_true = []
        self.train_c_pred_raw = []
        self.train_c_pred_refined = []

    def on_train_epoch_end(self):
        if len(self.train_y_true) > 0:
            y_true = torch.cat(self.train_y_true, dim=0)
            y_pred = torch.cat(self.train_y_pred, dim=0)
            y_acc, y_f1 = compute_task_metric_from_pred(y_pred, y_true)
            self.log("metric (train)/y_acc_epoch", y_acc, prog_bar=True)
            self.log("metric (train)/y_f1_epoch", y_f1, prog_bar=False)

        if len(self.train_c_true) > 0:
            c_true = torch.cat(self.train_c_true, dim=0)
            p_raw = torch.cat(self.train_c_pred_raw, dim=0)
            p_refined = torch.cat(self.train_c_pred_refined, dim=0)
            c_acc_raw, c_f1_raw = compute_concept_metric(p_raw, c_true)
            c_acc_refined, c_f1_refined = compute_concept_metric(p_refined, c_true)
            self.log("metric (train)/c_acc_epoch", c_acc_raw, prog_bar=False)
            self.log("metric (train)/c_f1_epoch", c_f1_raw, prog_bar=False)
            self.log("metric (train)/c_refined_acc_epoch", c_acc_refined, prog_bar=False)
            self.log("metric (train)/c_refined_f1_epoch", c_f1_refined, prog_bar=False)

        if self._stepped_f:
            self.sch_f.step()
        if self._stepped_g:
            self.sch_g.step()

    def configure_optimizers(self):
        params_f = list(self.pre_concept_model.parameters()) + list(self.concept_context_generators.parameters())
        opt_f = torch.optim.AdamW(params_f, lr=self.opt_cfgs.lr_f, weight_decay=self.l2_weight)
        
        if self.trainable_A:
            params_g = (list(self.concept_gnn.parameters()) + list(self.task_head.parameters()))
        else:
            frozen_A_names = {"A_co_raw", "A_imp_raw", "A_exc_raw"}
            gnn_params = [
                p for name, p in self.concept_gnn.named_parameters()
                if name not in frozen_A_names
            ]
            params_g = gnn_params + list(self.task_head.parameters())

        opt_g = torch.optim.AdamW(params_g, lr=self.opt_cfgs.lr_g, weight_decay=self.l2_weight)

        self.sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=self.opt_cfgs.max_epochs)
        self.sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=self.opt_cfgs.max_epochs)

        return [opt_f, opt_g]
