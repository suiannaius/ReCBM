import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from utils import get_backbones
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
    A = torch.sigmoid(A_raw)
    if symmetric:
        A = 0.5 * (A + A.t())
    return A


class ConceptRelationNet(nn.Module):
    def __init__(
        self,
        n_concepts,
        init_update_scale,
        num_refine_steps,
        eps=1e-6,
        learnable_update_scale=True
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
        source_gate = (1.0 - u).clamp(0.0, 1.0)
        receiver_gate = u.clamp(0.0, 1.0)
        anchor_gate = source_gate
        return source_gate, receiver_gate, anchor_gate

    def _single_step(self, p, u, A_co, A_imp, A_exc):
        lambdas = self._positive_lambdas()
        update_scale = self._positive_update_scale() if self.learnable_update_scale else p.new_tensor(1.0)

        source_gate, receiver_gate, _ = self._get_uncertainty_gates(u)

        p_source = p.unsqueeze(2)
        p_target = p.unsqueeze(1)
        source_gate_ij = source_gate.unsqueeze(2)

        W_co = A_co.unsqueeze(0) * source_gate_ij
        co_msg = W_co * (p_source - p_target)
        delta_co = self._normalize_message(co_msg, W_co, dim=1)

        imp_violation = F.relu(p_source - p_target)
        W_imp = A_imp.unsqueeze(0) * source_gate_ij
        imp_msg = W_imp * imp_violation
        delta_imp = self._normalize_message(imp_msg, W_imp, dim=1)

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

    def forward(self, p_input, u_input):
        A_co, A_imp, A_exc = self.get_A()
        stats_per_step = []

        p = p_input
        for _ in range(self.num_refine_steps):
            p, step_stats = self._single_step(p, u_input, A_co, A_imp, A_exc)
            stats_per_step.append(step_stats)

        _, _, anchor_gate = self._get_uncertainty_gates(u_input)
        p_refined = anchor_gate * p_input + (1.0 - anchor_gate) * p
        p_refined = p_refined.clamp(self.eps, 1.0 - self.eps)

        if len(stats_per_step) > 0:
            final_stats = stats_per_step[-1]
        else:
            final_stats = {
                "update_scale": self._positive_update_scale().detach(),
                "lambda_co": torch.exp(self.log_lambda_co).detach(),
                "lambda_imp": torch.exp(self.log_lambda_imp).detach(),
                "lambda_exc": torch.exp(self.log_lambda_exc).detach(),
                "delta_co_abs": torch.zeros((), device=p_input.device),
                "delta_imp_abs": torch.zeros((), device=p_input.device),
                "delta_exc_abs": torch.zeros((), device=p_input.device),
                "delta_total_abs": torch.zeros((), device=p_input.device),
                "receiver_gate_mean": u_input.mean().detach(),
                "source_gate_mean": (1.0 - u_input).mean().detach(),
            }

        return {
            "p_input": p_input,
            "p_refined": p_refined,
            "u_input": u_input,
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
            self.net = nn.Linear(n_concepts, n_classes)
        else:
            self.net = nn.Sequential(
                nn.Linear(n_concepts, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, n_classes),
            )

    def forward(self, p_concept):
        return self.net(p_concept)


class ReCBM(pl.LightningModule):
    """
    Two-stage, two-head CBM.

    Stage 1:
      x -> concept predictor -> p_raw
      p_raw -> task_head_raw -> logits_y_raw

    Stage 2:
      x -> concept predictor -> p_raw
      p_raw, u_raw -> concept_relation_net -> p_refined
      p_refined -> task_head_refined -> logits_y_refined

    task_head_refined is initialized from task_head_raw once, at the Stage-1/Stage-2 boundary.
    """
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
        self.coef_logic = cfgs.model.coef_logic if self.trainable_A else 0.0

        self.stage1_epochs = cfgs.model.stage1_epochs
        self.annealing_steps = cfgs.model.annealing_steps
        self.freeze_relation_network_stage2 = cfgs.model.freeze_relation_network_stage2
        self.freeze_raw_task_head_stage2 = cfgs.model.freeze_raw_task_head_stage2
        self.train_raw_task_loss_stage2 = cfgs.model.train_raw_task_loss_stage2
        self.coef_raw_task_stage2 = cfgs.model.coef_raw_task_stage2
        self.initialize_refined_head_from_raw_head = cfgs.model.initialize_refined_head_from_raw_head
        self.train_time_intervention = bool(
            cfgs.model.get(
                "train_time_intervention",
                cfgs.model.get("train-time-intervention", False),
            )
        )
        self.p_int = float(getattr(cfgs.model, "p_int", 0.0))
        if not 0.0 <= self.p_int <= 1.0:
            raise ValueError(f"model.p_int must be in [0, 1], got {self.p_int}")
        self.intervention_uncertainty_value = float(
            cfgs.model.get(
                "intervention_uncertainty_value",
                cfgs.model.get("intervention-uncertainty-value", 0.01),
            )
        )
        if not 0.0 <= self.intervention_uncertainty_value <= 1.0:
            raise ValueError(
                "model.intervention_uncertainty_value must be in [0, 1], "
                f"got {self.intervention_uncertainty_value}"
            )

        self.loss_concept = loss_concept
        self.loss_kl_c = kl_loss_c

        self.pre_concept_model, n_features = get_backbones(cfgs.model.backbone)

        self.concept_context_generators = nn.ModuleList()
        for _ in range(self.n_concepts):
            layer = nn.Linear(n_features, 2)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
            self.concept_context_generators.append(layer)

        self.concept_relation_net = ConceptRelationNet(
            n_concepts=self.n_concepts,
            init_update_scale=cfgs.model.init_update_scale,
            num_refine_steps=cfgs.model.num_refine_steps,
            learnable_update_scale=cfgs.model.learnable_update_scale
        )

        task_head_hidden_dim = getattr(cfgs.model, "task_head_hidden_dim", None)
        self.task_head_raw = TaskHeadFromConceptProb(self.n_concepts, self.n_classes, hidden_dim=task_head_hidden_dim)
        self.task_head_refined = TaskHeadFromConceptProb(self.n_concepts, self.n_classes, hidden_dim=task_head_hidden_dim)

        self.A_init_path = getattr(cfgs.model, "A_init_path", None)
        self.oracle_task_head_init_path = getattr(cfgs.model, "oracle_task_head_init_path", None)
        self.automatic_optimization = False
        self._refined_head_initialized_from_raw = False

        self._stepped_concept = False
        self._stepped_raw_head = False
        self._stepped_refine = False

        self.train_y_true = []
        self.train_y_pred_raw = []
        self.train_y_pred_refined = []
        self.train_c_true = []
        self.train_c_pred_raw = []
        self.train_c_pred_refined = []

    def _set_requires_grad(self, module, flag: bool):
        for p in module.parameters():
            p.requires_grad = flag

    def _freeze_bn(self, module):
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    def _ramp(self, t, T=10):
        return min(1.0, max(0.0, t / float(T)))

    def _copy_raw_task_head_to_refined_task_head(self):
        if not self.initialize_refined_head_from_raw_head:
            self._refined_head_initialized_from_raw = True
            return
        if self._refined_head_initialized_from_raw:
            return
        self.task_head_refined.load_state_dict(self.task_head_raw.state_dict())
        self._refined_head_initialized_from_raw = True
        self.print("[stage switch] initialized task_head_refined from task_head_raw")

    def _load_oracle_task_head_init(self):
        if self.oracle_task_head_init_path is None or str(self.oracle_task_head_init_path).strip() == "":
            return
        init_path = str(self.oracle_task_head_init_path).strip()
        if not os.path.exists(init_path):
            raise FileNotFoundError(
                f"oracle_task_head_init_path not found: {init_path}"
            )

        print(f"[oracle_task_head_init] loading from {init_path}", flush=True)
        ckpt = torch.load(init_path, map_location="cpu")
        state_dict = ckpt.get("task_head_state_dict", ckpt.get("state_dict", ckpt))
        metadata = ckpt.get("metadata", {})
        if metadata.get("n_concepts") is not None and int(metadata["n_concepts"]) != int(self.n_concepts):
            raise ValueError(
                "Oracle task head n_concepts mismatch: "
                f"ckpt={metadata['n_concepts']}, model={self.n_concepts}"
            )
        if metadata.get("n_classes") is not None and int(metadata["n_classes"]) != int(self.n_classes):
            raise ValueError(
                "Oracle task head n_classes mismatch: "
                f"ckpt={metadata['n_classes']}, model={self.n_classes}"
            )
        self.task_head_raw.load_state_dict(state_dict, strict=True)
        print(f"[oracle_task_head_init] loaded task_head_raw from {init_path}", flush=True)

    def extract_raw_concepts(self, x):
        feature = self.pre_concept_model(x)
        alpha_list, beta_list = [], []
        for concept_context_generator in self.concept_context_generators:
            context = concept_context_generator(feature)
            alpha_list.append(F.softplus(context[:, 0]) + 1.0)
            beta_list.append(F.softplus(context[:, 1]) + 1.0)

        alpha = torch.stack(alpha_list, dim=1)
        beta = torch.stack(beta_list, dim=1)
        eps = 1e-6
        p_raw = (alpha / (alpha + beta)).clamp(eps, 1.0 - eps)
        u_raw = (2.0 / (alpha + beta)).clamp(0.0, 1.0)
        return alpha, beta, p_raw, u_raw

    def refine_concepts(self, p_input, u_input):
        relation_out = self.concept_relation_net(p_input, u_input)
        return relation_out["p_refined"], relation_out

    def _apply_train_time_intervention(self, p_concept, u_concept, c_true):
        if (not self.train_time_intervention) or self.p_int <= 0.0:
            return p_concept, u_concept, torch.zeros_like(p_concept)
        if self.p_int >= 1.0:
            intervention_mask = torch.ones_like(p_concept, dtype=torch.bool)
        else:
            intervention_mask = torch.rand_like(p_concept) < self.p_int

        intervention_mask_float = intervention_mask.float()
        p_intervened = (
            intervention_mask_float * c_true
            + (1.0 - intervention_mask_float) * p_concept
        )
        u_target = torch.full_like(u_concept, self.intervention_uncertainty_value)
        u_intervened = torch.where(intervention_mask, u_target, u_concept).clamp(0.0, 1.0)
        return p_intervened, u_intervened, intervention_mask_float

    def forward(self, x):
        alpha, beta, p_raw, u_raw = self.extract_raw_concepts(x)
        logits_y_raw = self.task_head_raw(p_raw)

        p_refined, relation_out = self.refine_concepts(p_raw, u_raw)
        logits_y_refined = self.task_head_refined(p_refined)

        return {
            "alpha": alpha,
            "beta": beta,
            "p_raw": p_raw,
            "u_raw": u_raw,
            "p_refined": p_refined,
            "logits_y_raw": logits_y_raw,
            "logits_y_refined": logits_y_refined,
            "relation_out": relation_out,
        }

    def _compute_losses(self, batch):
        x, y, c = batch
        c_float = c.float()
        out = self.forward(x)

        alpha = out["alpha"]
        beta = out["beta"]
        p_raw = out["p_raw"]
        u_raw = out["u_raw"]
        p_refined = out["p_refined"]
        logits_y_raw = out["logits_y_raw"]
        logits_y_refined = out["logits_y_refined"]
        relation_out = out["relation_out"]

        A_co = relation_out["A_co"]
        A_imp = relation_out["A_imp"]
        A_exc = relation_out["A_exc"]

        concept_loss = self.loss_concept(alpha, beta, c_float)
        kl_weight = self._ramp(self.current_epoch, self.annealing_steps) * self.coef_kl
        kl_loss = self.loss_kl_c(alpha, beta, c_float)
        concept_total_loss = concept_loss + kl_weight * kl_loss

        if self.train_time_intervention and self.p_int > 0.0:
            p_raw_for_task_loss, u_raw_for_task_loss, train_intervention_mask = (
                self._apply_train_time_intervention(p_raw, u_raw, c_float)
            )
            logits_y_raw_for_loss = self.task_head_raw(p_raw_for_task_loss)
            p_refined_for_task_loss, _ = self.refine_concepts(
                p_raw_for_task_loss, u_raw_for_task_loss
            )
            logits_y_refined_for_loss = self.task_head_refined(p_refined_for_task_loss)
        else:
            train_intervention_mask = torch.zeros_like(p_raw)
            logits_y_raw_for_loss = logits_y_raw
            logits_y_refined_for_loss = logits_y_refined

        raw_task_loss = F.cross_entropy(logits_y_raw_for_loss, y)
        refined_task_loss = F.cross_entropy(logits_y_refined_for_loss, y)

        refined_concept_loss = F.binary_cross_entropy(p_refined, c_float)
        consistency_loss = concept_consistency_loss(p_raw, p_refined)

        L_co = co_occurrence_loss(p_refined, A_co)
        L_imp = implication_loss(p_refined, A_imp)
        L_exc = exclusion_loss(p_refined, A_exc)
        relation_core_loss = L_co + L_imp + L_exc

        logic_loss, conflict1, conflict2, conflict3 = concept_logic_loss(A_co, A_imp, A_exc)
        au_loss = concept_au_loss(
            p_raw=p_raw,
            u_raw=u_raw,
            c_true=c_float,
            current_epoch=self.current_epoch,
            total_epoch=self.opt_cfgs.max_epochs,
            annealing_start=0.01,
        )

        losses = {
            "concept_total_loss": concept_total_loss,
            "concept_loss": concept_loss,
            "kl_loss": kl_loss,
            "raw_task_loss": raw_task_loss,
            "refined_task_loss": refined_task_loss,
            "refined_concept_loss": refined_concept_loss,
            "consistency_loss": consistency_loss,
            "relation_core_loss": relation_core_loss,
            "logic_loss": logic_loss,
            "au_loss": au_loss,
            "L_co": L_co,
            "L_imp": L_imp,
            "L_exc": L_exc,
            "conflict1_loss": conflict1,
            "conflict2_loss": conflict2,
            "conflict3_loss": conflict3,
        }

        logs = {
            "concept_loss": concept_loss.detach(),
            "kl_loss_c": kl_loss.detach(),
            "raw_task_loss": raw_task_loss.detach(),
            "refined_task_loss": refined_task_loss.detach(),
            "refined_concept_loss": refined_concept_loss.detach(),
            "consistency_loss": consistency_loss.detach(),
            "relation_core_loss": relation_core_loss.detach(),
            "logic_loss": logic_loss.detach(),
            "au_loss": au_loss.detach(),
            "L_co": L_co.detach(),
            "L_imp": L_imp.detach(),
            "L_exc": L_exc.detach(),
            "conflict1_loss": conflict1.detach(),
            "conflict2_loss": conflict2.detach(),
            "conflict3_loss": conflict3.detach(),
            "update_scale": relation_out["update_scale"],
            "lambda_co": relation_out["lambda_co"],
            "lambda_imp": relation_out["lambda_imp"],
            "lambda_exc": relation_out["lambda_exc"],
            "delta_co_abs": relation_out["delta_co_abs"],
            "delta_imp_abs": relation_out["delta_imp_abs"],
            "delta_exc_abs": relation_out["delta_exc_abs"],
            "delta_total_abs": relation_out["delta_total_abs"],
            "receiver_gate_mean": relation_out["receiver_gate_mean"],
            "source_gate_mean": relation_out["source_gate_mean"],
            "train_intervention_ratio": train_intervention_mask.detach().mean(),
        }
        return losses, logs, y.detach(), c_float.detach(), out

    def training_step(self, batch, batch_idx):
        opt_concept, opt_raw_task_head, opt_refine_path = self.optimizers()
        losses, logs, y_true, c_true, out = self._compute_losses(batch)

        self.train_y_true.append(y_true.cpu())
        self.train_y_pred_raw.append(torch.argmax(out["logits_y_raw"].detach(), dim=-1).cpu())
        self.train_y_pred_refined.append(torch.argmax(out["logits_y_refined"].detach(), dim=-1).cpu())
        self.train_c_true.append(c_true.cpu())
        self.train_c_pred_raw.append(out["p_raw"].detach().cpu())
        self.train_c_pred_refined.append(out["p_refined"].detach().cpu())

        self._stepped_concept = False
        self._stepped_raw_head = False
        self._stepped_refine = False

        if self.current_epoch < self.stage1_epochs:
            total_loss = (
                self.concept_weight * losses["concept_total_loss"]
                + self.task_weight * losses["raw_task_loss"]
                + self.coef_au * losses["au_loss"]
            )
            opt_concept.zero_grad()
            opt_raw_task_head.zero_grad()
            self.manual_backward(total_loss)
            opt_concept.step()
            opt_raw_task_head.step()
            self._stepped_concept = True
            self._stepped_raw_head = True
        else:
            stage2_loss_terms = [
                self.task_weight * losses["refined_task_loss"],
                self.coef_refined_concept * losses["refined_concept_loss"],
                self.relation_weight * losses["relation_core_loss"],
                self.coef_consistency * losses["consistency_loss"],
                self.coef_logic * losses["logic_loss"],
            ]
            if not self.freeze_pre_concept_model:
                stage2_loss_terms.extend([
                    self.concept_weight * losses["concept_total_loss"],
                    self.coef_au * losses["au_loss"],
                ])
            if self.train_raw_task_loss_stage2 and self.coef_raw_task_stage2 > 0:
                stage2_loss_terms.append(self.coef_raw_task_stage2 * losses["raw_task_loss"])

            total_loss = sum(stage2_loss_terms)

            if not self.freeze_pre_concept_model:
                opt_concept.zero_grad()
            if self.train_raw_task_loss_stage2 and not self.freeze_raw_task_head_stage2:
                opt_raw_task_head.zero_grad()
            opt_refine_path.zero_grad()

            self.manual_backward(total_loss)

            if not self.freeze_pre_concept_model:
                opt_concept.step()
                self._stepped_concept = True
            if self.train_raw_task_loss_stage2 and not self.freeze_raw_task_head_stage2:
                opt_raw_task_head.step()
                self._stepped_raw_head = True
            if not self.freeze_relation_network_stage2 or any(p.requires_grad for p in self.task_head_refined.parameters()):
                opt_refine_path.step()
                self._stepped_refine = True

        self.log("lr/concept", opt_concept.param_groups[0]["lr"], prog_bar=False, on_step=False, on_epoch=True)
        self.log("lr/raw_task_head", opt_raw_task_head.param_groups[0]["lr"], prog_bar=False, on_step=False, on_epoch=True)
        self.log("lr/refine_path", opt_refine_path.param_groups[0]["lr"], prog_bar=False, on_step=False, on_epoch=True)

        for name, val in logs.items():
            group = "loss" if "loss" in name else "metric"
            self.log(f"{group} (train)/{name}", val, prog_bar=False)
        self.log("loss (train)/total_loss", total_loss.detach(), prog_bar=False)
        return total_loss.detach()

    def validation_step(self, batch):
        x, _, _ = batch
        out = self.forward(x)
        return {
            "y_raw": torch.softmax(out["logits_y_raw"], dim=1).detach(),
            "y_refined": torch.softmax(out["logits_y_refined"], dim=1).detach(),
            "c_raw": out["p_raw"].detach(),
            "c_refined": out["p_refined"].detach(),
        }

    def test_step(self, batch):
        return self.validation_step(batch)

    def predict_step(self, batch):
        return None

    def on_fit_start(self):
        self._load_oracle_task_head_init()

        if self.A_init_path is None or str(self.A_init_path).strip() == "":
            self.print("[A_init] no init path provided -> using default raw A init")
            return
        if not os.path.exists(self.A_init_path):
            raise FileNotFoundError(f"A_init_path not found: {self.A_init_path}")

        ckpt = torch.load(self.A_init_path, map_location="cpu")
        dm = self.trainer.datamodule
        if ckpt.get("concept_names") is not None and hasattr(dm, "concept_list"):
            assert ckpt["concept_names"] == dm.concept_list, "Concept order mismatch!"

        with torch.no_grad():
            self.concept_relation_net.A_co_raw.copy_(ckpt["A_co_raw_init"].to(self.concept_relation_net.A_co_raw.device))
            self.concept_relation_net.A_imp_raw.copy_(ckpt["A_imp_raw_init"].to(self.concept_relation_net.A_imp_raw.device))
            self.concept_relation_net.A_exc_raw.copy_(ckpt["A_exc_raw_init"].to(self.concept_relation_net.A_exc_raw.device))
        print(f"[A_init] loaded from {self.A_init_path}", flush=True)

    def on_train_epoch_start(self):
        if self.current_epoch >= self.stage1_epochs:
            self._copy_raw_task_head_to_refined_task_head()

        self._stepped_concept = False
        self._stepped_raw_head = False
        self._stepped_refine = False

        if self.current_epoch < self.stage1_epochs:
            self._set_requires_grad(self.pre_concept_model, True)
            self._set_requires_grad(self.concept_context_generators, True)
            self._set_requires_grad(self.task_head_raw, True)
            self._set_requires_grad(self.concept_relation_net, False)
            self._set_requires_grad(self.task_head_refined, False)
        else:
            self._set_requires_grad(self.pre_concept_model, not self.freeze_pre_concept_model)
            self._set_requires_grad(self.concept_context_generators, not self.freeze_pre_concept_model)
            self._set_requires_grad(self.task_head_raw, self.train_raw_task_loss_stage2 and not self.freeze_raw_task_head_stage2)
            self._set_requires_grad(self.concept_relation_net, not self.freeze_relation_network_stage2)
            self._set_requires_grad(self.task_head_refined, True)

            if self.freeze_pre_concept_model:
                self._freeze_bn(self.pre_concept_model)
                self.pre_concept_model.eval()
                for layer in self.concept_context_generators:
                    layer.eval()

            if not self.trainable_A:
                self.concept_relation_net.A_co_raw.requires_grad = False
                self.concept_relation_net.A_imp_raw.requires_grad = False
                self.concept_relation_net.A_exc_raw.requires_grad = False

        self.train_y_true = []
        self.train_y_pred_raw = []
        self.train_y_pred_refined = []
        self.train_c_true = []
        self.train_c_pred_raw = []
        self.train_c_pred_refined = []

    def on_train_epoch_end(self):
        if len(self.train_y_true) > 0:
            y_true = torch.cat(self.train_y_true, dim=0)
            y_pred_raw = torch.cat(self.train_y_pred_raw, dim=0)
            y_pred_refined = torch.cat(self.train_y_pred_refined, dim=0)
            y_raw_acc, y_raw_f1 = compute_task_metric_from_pred(y_pred_raw, y_true)
            y_refined_acc, y_refined_f1 = compute_task_metric_from_pred(y_pred_refined, y_true)
            self.log("metric (train)/y_raw_acc", y_raw_acc, prog_bar=False)
            self.log("metric (train)/y_raw_f1", y_raw_f1, prog_bar=False)
            self.log("metric (train)/y_refined_acc", y_refined_acc, prog_bar=False)
            self.log("metric (train)/y_refined_f1", y_refined_f1, prog_bar=False)

        if len(self.train_c_true) > 0:
            c_true = torch.cat(self.train_c_true, dim=0)
            p_raw = torch.cat(self.train_c_pred_raw, dim=0)
            p_refined = torch.cat(self.train_c_pred_refined, dim=0)
            c_raw_acc, c_raw_f1 = compute_concept_metric(p_raw, c_true)
            c_refined_acc, c_refined_f1 = compute_concept_metric(p_refined, c_true)
            self.log("metric (train)/c_raw_acc", c_raw_acc, prog_bar=False)
            self.log("metric (train)/c_raw_f1", c_raw_f1, prog_bar=False)
            self.log("metric (train)/c_refined_acc", c_refined_acc, prog_bar=False)
            self.log("metric (train)/c_refined_f1", c_refined_f1, prog_bar=False)

        if self._stepped_concept:
            self.sch_concept.step()
        if self._stepped_raw_head:
            self.sch_raw_task_head.step()
        if self._stepped_refine:
            self.sch_refine_path.step()

    def configure_optimizers(self):
        # ==============================
        # Stage1: concept predictor + raw task head
        # ==============================
        concept_predictor_params = list(self.pre_concept_model.parameters()) + list(self.concept_context_generators.parameters())
        opt_concept = torch.optim.AdamW(
            concept_predictor_params,
            lr=self.opt_cfgs.lr_f,
            weight_decay=self.l2_weight
        )

        opt_raw_task_head = torch.optim.AdamW(
            self.task_head_raw.parameters(),
            lr=self.opt_cfgs.lr_g,
            weight_decay=self.l2_weight
        )

        # ==============================
        # Stage2: refined task head + relation network
        # ==============================
        if self.trainable_A:
            relation_params = list(self.concept_relation_net.parameters())
        else:
            frozen_A_names = {"A_co_raw", "A_imp_raw", "A_exc_raw"}
            relation_params = [
                p for name, p in self.concept_relation_net.named_parameters()
                if name not in frozen_A_names
            ]
        refine_path_params = relation_params + list(self.task_head_refined.parameters())
        opt_refine_path = torch.optim.AdamW(
            refine_path_params,
            lr=self.opt_cfgs.lr_g * 0.5,  # 可以考虑 Stage2 lr 比 Stage1 小，例如 lr_g_stage2 = lr_g * 0.5
            weight_decay=self.l2_weight
        )

        # ==============================
        # Scheduler
        # ==============================
        # Stage1 scheduler
        self.sch_concept = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_concept,
            T_max=self.stage1_epochs
        )
        self.sch_raw_task_head = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_raw_task_head,
            T_max=self.stage1_epochs
        )

        # Stage2 scheduler
        # Stage2 lr 可以独立控制，初始值可以设置为较小，T_max = max_epochs - stage1_epochs
        self.sch_refine_path = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_refine_path,
            T_max=self.opt_cfgs.max_epochs - self.stage1_epochs
        )

        return [opt_concept, opt_raw_task_head, opt_refine_path]
