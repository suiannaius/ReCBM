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
    """
    Probability-space concept refinement with uncertainty- and conflict-aware gating.

    Receiver gate:
      sigmoid(a_u * u + b_v * reliable_incoming_violation + c)
      - uncertain concepts are easier to move
      - reliable incoming violation says whether trustworthy source neighbors
        want to correct this target

    Source gate:
      (1-u) * sigmoid(-b_s * reliable_outgoing_violation + c)
      - uncertainty is a hard reliability ceiling: high-u sources cannot speak loudly
      - among sufficiently certain sources, concepts that conflict with reliable
        neighbors speak less strongly

    Anchor gate:
      sigmoid(a_c * (1-u) - a_d * initial_disagreement
              + a_s * low_support - a_r * final_receiver_gate + b)
      - low uncertainty and low initial disagreement preserve the input more strongly
      - weak reliable relation support softly increases fallback anchoring
      - releases concepts that the receiver path still wants to move otherwise

    Relation strengths are per-target vectors, so each target concept can learn
    how receptive it should be to each relation family.
    """
    def __init__(
        self,
        n_concepts,
        init_update_scale,
        num_refine_steps,
        eps=1e-6,
        learnable_update_scale=True,
        anchor_low_support_threshold=0.2,
    ):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.num_refine_steps = int(num_refine_steps)
        self.eps = float(eps)
        self.learnable_update_scale = bool(learnable_update_scale)
        self.anchor_low_support_threshold = float(anchor_low_support_threshold)
        if not 0.0 < self.anchor_low_support_threshold <= 1.0:
            raise ValueError(
                "anchor_low_support_threshold must be in (0, 1], "
                f"got {self.anchor_low_support_threshold}"
            )
        self.A_co_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_imp_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_exc_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))

        self.log_update_scale = nn.Parameter(torch.log(torch.tensor(float(init_update_scale))))

        # Per-target relation strengths. Shape: [target_concept].
        self.log_lambda_co = nn.Parameter(torch.zeros(n_concepts))
        self.log_lambda_imp = nn.Parameter(torch.zeros(n_concepts))
        self.log_lambda_exc = nn.Parameter(torch.zeros(n_concepts))

        # Positive slopes keep the semantics stable; biases are unconstrained.
        # receiver: open for high uncertainty and/or strong reliable incoming violation
        self.log_receiver_uncertainty_coef = nn.Parameter(torch.tensor(0.0))
        self.log_receiver_violation_coef = nn.Parameter(torch.tensor(0.0))
        self.receiver_bias = nn.Parameter(torch.tensor(-0.5))

        # source: raw certainty is a hard reliability ceiling; reliable-neighbor
        # violation can further reduce influence among otherwise certain sources.
        self.log_source_reliable_violation_coef = nn.Parameter(torch.tensor(0.0))
        self.source_bias = nn.Parameter(torch.tensor(0.5))

        # anchor: final fallback that softly combines confidence, initial
        # neighborhood agreement, weak reliable relation coverage, and receiver release.
        self.log_anchor_certainty_coef = nn.Parameter(torch.tensor(0.0))
        self.log_anchor_disagreement_coef = nn.Parameter(torch.tensor(0.0))
        self.log_anchor_low_support_coef = nn.Parameter(torch.tensor(0.0))
        self.log_anchor_receiver_release_coef = nn.Parameter(torch.tensor(0.0))
        self.anchor_bias = nn.Parameter(torch.tensor(0.5))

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

    def _positive_gate_coefficients(self):
        return {
            "receiver_uncertainty": torch.exp(self.log_receiver_uncertainty_coef),
            "receiver_violation": torch.exp(self.log_receiver_violation_coef),
            "source_reliable_violation": torch.exp(self.log_source_reliable_violation_coef),
            "anchor_certainty": torch.exp(self.log_anchor_certainty_coef),
            "anchor_disagreement": torch.exp(self.log_anchor_disagreement_coef),
            "anchor_low_support": torch.exp(self.log_anchor_low_support_coef),
            "anchor_receiver_release": torch.exp(self.log_anchor_receiver_release_coef),
        }

    def _normalize_message(self, msg, weight, dim):
        return msg.sum(dim=dim) / (weight.sum(dim=dim) + self.eps)

    def _compute_pairwise_violations(self, p):
        p_source = p.unsqueeze(2)  # [B, source_i, 1]
        p_target = p.unsqueeze(1)  # [B, 1, target_j]

        co_residual = p_source - p_target
        imp_violation = F.relu(p_source - p_target)
        exc_violation = F.relu(p_source + p_target - 1.0)
        return p_source, p_target, co_residual, imp_violation, exc_violation

    def _get_source_gate(self, u, co_residual, imp_violation, exc_violation, A_co, A_imp, A_exc):
        coefficients = self._positive_gate_coefficients()
        certainty = (1.0 - u).clamp(0.0, 1.0)

        # Reliable-neighbor outgoing violation: a source is penalized only when it
        # conflicts with neighbors that are themselves certain enough to be trusted.
        reliable_neighbor = certainty.unsqueeze(1)  # [B, 1, target_j]
        outgoing_weight = (A_co + A_imp + A_exc).unsqueeze(0) * reliable_neighbor
        outgoing_violation = reliable_neighbor * (
            A_co.unsqueeze(0) * co_residual.abs()
            + A_imp.unsqueeze(0) * imp_violation
            + A_exc.unsqueeze(0) * exc_violation
        )
        source_reliable_violation = self._normalize_message(
            outgoing_violation,
            outgoing_weight.expand_as(outgoing_violation),
            dim=2,
        )

        # Certainty is multiplicative rather than just another logit term: if a
        # source was externally marked uncertain (e.g. after a corruption), it
        # should not regain a loud voice merely because the bias is positive.
        source_logits = (
            - coefficients["source_reliable_violation"] * source_reliable_violation
            + self.source_bias
        )
        source_gate = certainty * torch.sigmoid(source_logits)
        return source_gate, source_reliable_violation

    def _compute_neighbor_disagreement(self, p, W_co, W_imp, W_exc, p_source):
        """
        Build target-side neighbor beliefs before comparing them with the target.

        co:  reliable neighbors vote for target_j ~= p_i
        imp: reliable incoming sources vote for target_j >= p_i
        exc: reliable incoming sources vote for target_j <= 1 - p_i

        The important distinction from violation_score is aggregation order:
        beliefs are first aggregated over neighbors, then compared with the target.
        This measures target-vs-neighborhood disagreement rather than the mean
        magnitude of individual pairwise rule violations.
        """
        co_belief = self._normalize_message(W_co * p_source, W_co, dim=1)
        imp_lower_belief = self._normalize_message(W_imp * p_source, W_imp, dim=1)
        exc_upper_belief = self._normalize_message(W_exc * (1.0 - p_source), W_exc, dim=1)

        co_disagreement = (p - co_belief).abs()
        imp_disagreement = F.relu(imp_lower_belief - p)
        exc_disagreement = F.relu(p - exc_upper_belief)
        disagreement_score = co_disagreement + imp_disagreement + exc_disagreement
        return disagreement_score, co_disagreement, imp_disagreement, exc_disagreement

    def _compute_reliable_incoming_violation(
        self,
        source_gate_ij,
        co_residual,
        imp_violation,
        exc_violation,
        A_co,
        A_imp,
        A_exc,
    ):
        incoming_weight = (A_co + A_imp + A_exc).unsqueeze(0) * source_gate_ij
        incoming_violation = source_gate_ij * (
            A_co.unsqueeze(0) * co_residual.abs()
            + A_imp.unsqueeze(0) * imp_violation
            + A_exc.unsqueeze(0) * exc_violation
        )
        return self._normalize_message(
            incoming_violation,
            incoming_weight.expand_as(incoming_violation),
            dim=1,
        )

    def _get_receiver_gate(self, u, reliable_incoming_violation):
        coefficients = self._positive_gate_coefficients()
        receiver_logits = (
            coefficients["receiver_uncertainty"] * u
            + coefficients["receiver_violation"] * reliable_incoming_violation
            + self.receiver_bias
        )
        return torch.sigmoid(receiver_logits)


    def _get_anchor_gate(
        self,
        u,
        initial_disagreement_score,
        initial_neighbor_support,
        final_receiver_gate,
    ):
        coefficients = self._positive_gate_coefficients()
        certainty = (1.0 - u).clamp(0.0, 1.0)
        low_support = F.relu(self.anchor_low_support_threshold - initial_neighbor_support)
        fallback_logits = (
            coefficients["anchor_certainty"] * certainty
            - coefficients["anchor_disagreement"] * initial_disagreement_score
            + coefficients["anchor_low_support"] * low_support
            - coefficients["anchor_receiver_release"] * final_receiver_gate
            + self.anchor_bias
        )
        anchor_gate = torch.sigmoid(fallback_logits)
        return anchor_gate, low_support

    def _single_step(self, p, u, A_co, A_imp, A_exc):
        lambdas = self._positive_lambdas()
        update_scale = self._positive_update_scale() if self.learnable_update_scale else p.new_tensor(1.0)

        p_source, p_target, co_residual, imp_violation, exc_violation = self._compute_pairwise_violations(p)
        source_gate, source_reliable_violation = self._get_source_gate(
            u, co_residual, imp_violation, exc_violation, A_co, A_imp, A_exc
        )
        source_gate_ij = source_gate.unsqueeze(2)

        W_co = A_co.unsqueeze(0) * source_gate_ij
        co_msg = W_co * co_residual
        delta_co = self._normalize_message(co_msg, W_co, dim=1)

        W_imp = A_imp.unsqueeze(0) * source_gate_ij
        imp_msg = W_imp * imp_violation
        delta_imp = self._normalize_message(imp_msg, W_imp, dim=1)

        W_exc = A_exc.unsqueeze(0) * source_gate_ij
        exc_msg = -W_exc * exc_violation
        delta_exc = self._normalize_message(exc_msg, W_exc, dim=1)

        disagreement_score, co_disagreement, imp_disagreement, exc_disagreement = self._compute_neighbor_disagreement(
            p, W_co, W_imp, W_exc, p_source
        )

        # Reliable relation coverage for each target concept. This is coverage,
        # not violation: anchor gate uses it only as a fallback signal.
        incoming_base_weight = A_co + A_imp + A_exc
        neighbor_support = self._normalize_message(
            incoming_base_weight.unsqueeze(0) * source_gate_ij,
            incoming_base_weight.unsqueeze(0).expand_as(W_co),
            dim=1,
        ).clamp(0.0, 1.0)
        effective_disagreement_score = disagreement_score * neighbor_support

        reliable_incoming_violation = self._compute_reliable_incoming_violation(
            source_gate_ij,
            co_residual,
            imp_violation,
            exc_violation,
            A_co,
            A_imp,
            A_exc,
        )
        receiver_gate = self._get_receiver_gate(u, reliable_incoming_violation)

        # Per-target lambdas broadcast over batch dimension.
        delta_total = (
            lambdas["co"].unsqueeze(0) * delta_co
            + lambdas["imp"].unsqueeze(0) * delta_imp
            + lambdas["exc"].unsqueeze(0) * delta_exc
        )

        # Relations are defined in probability space, so apply the correction there too.
        p_next = (p + update_scale * receiver_gate * delta_total).clamp(
            self.eps, 1.0 - self.eps
        )

        stats = {
            "update_scale": update_scale.detach(),
            "lambda_co": lambdas["co"].mean().detach(),
            "lambda_imp": lambdas["imp"].mean().detach(),
            "lambda_exc": lambdas["exc"].mean().detach(),
            "lambda_co_min": lambdas["co"].min().detach(),
            "lambda_co_max": lambdas["co"].max().detach(),
            "lambda_imp_min": lambdas["imp"].min().detach(),
            "lambda_imp_max": lambdas["imp"].max().detach(),
            "lambda_exc_min": lambdas["exc"].min().detach(),
            "lambda_exc_max": lambdas["exc"].max().detach(),
            "delta_co_abs": delta_co.abs().mean().detach(),
            "delta_imp_abs": delta_imp.abs().mean().detach(),
            "delta_exc_abs": delta_exc.abs().mean().detach(),
            "delta_total_abs": delta_total.abs().mean().detach(),
            "reliable_incoming_violation": reliable_incoming_violation,
            "reliable_incoming_violation_mean": reliable_incoming_violation.mean().detach(),
            "disagreement_score": disagreement_score,
            "disagreement_score_mean": disagreement_score.mean().detach(),
            "neighbor_support": neighbor_support,
            "neighbor_support_mean": neighbor_support.mean().detach(),
            "effective_disagreement_score": effective_disagreement_score,
            "effective_disagreement_score_mean": effective_disagreement_score.mean().detach(),
            "co_disagreement_mean": co_disagreement.mean().detach(),
            "imp_disagreement_mean": imp_disagreement.mean().detach(),
            "exc_disagreement_mean": exc_disagreement.mean().detach(),
            "source_reliable_violation": source_reliable_violation,
            "source_reliable_violation_mean": source_reliable_violation.mean().detach(),
            "receiver_gate": receiver_gate,
            "receiver_gate_mean": receiver_gate.mean().detach(),
            "source_gate_mean": source_gate.mean().detach(),
        }
        return p_next, stats

    def forward(self, p_input, u_input):
        A_co, A_imp, A_exc = self.get_A()
        stats_per_step = []

        p = p_input.clamp(self.eps, 1.0 - self.eps)
        for _ in range(self.num_refine_steps):
            p, step_stats = self._single_step(p, u_input, A_co, A_imp, A_exc)
            stats_per_step.append(step_stats)

        if len(stats_per_step) > 0:
            initial_stats = stats_per_step[0]
            final_stats = stats_per_step[-1]
            anchor_gate, initial_low_support = self._get_anchor_gate(
                u_input,
                initial_stats["disagreement_score"],
                initial_stats["neighbor_support"],
                final_stats["receiver_gate"],
            )
        else:
            anchor_gate = torch.zeros_like(p_input)
            initial_low_support = torch.zeros_like(p_input)
            initial_stats = None
            final_stats = None

        # Final anchor: fall back to the original input when it is confident,
        # initially neighborhood-consistent, weakly supported by reliable neighbors,
        # and the final receiver path is not asking strongly to move.
        p_refined = anchor_gate * p_input + (1.0 - anchor_gate) * p
        p_refined = p_refined.clamp(self.eps, 1.0 - self.eps)

        if final_stats is not None:
            final_stats = {
                **final_stats,
                "initial_disagreement_score": initial_stats["disagreement_score"],
                "final_disagreement_score": final_stats["disagreement_score"],
                "initial_neighbor_support": initial_stats["neighbor_support"],
                "final_neighbor_support": final_stats["neighbor_support"],
                "initial_low_support": initial_low_support,
                "initial_effective_disagreement_score": initial_stats["effective_disagreement_score"],
                "final_effective_disagreement_score": final_stats["effective_disagreement_score"],
                "initial_disagreement_score_mean": initial_stats["disagreement_score_mean"],
                "final_disagreement_score_mean": final_stats["disagreement_score_mean"],
                "initial_neighbor_support_mean": initial_stats["neighbor_support_mean"],
                "final_neighbor_support_mean": final_stats["neighbor_support_mean"],
                "initial_low_support_mean": initial_low_support.mean().detach(),
                "initial_effective_disagreement_score_mean": initial_stats["effective_disagreement_score_mean"],
                "final_effective_disagreement_score_mean": final_stats["effective_disagreement_score_mean"],
                "final_receiver_gate_mean": final_stats["receiver_gate_mean"],
                "anchor_gate": anchor_gate,
                "anchor_gate_mean": anchor_gate.mean().detach(),
            }
        else:
            lambdas = self._positive_lambdas()
            final_stats = {
                "update_scale": self._positive_update_scale().detach(),
                "lambda_co": lambdas["co"].mean().detach(),
                "lambda_imp": lambdas["imp"].mean().detach(),
                "lambda_exc": lambdas["exc"].mean().detach(),
                "lambda_co_min": lambdas["co"].min().detach(),
                "lambda_co_max": lambdas["co"].max().detach(),
                "lambda_imp_min": lambdas["imp"].min().detach(),
                "lambda_imp_max": lambdas["imp"].max().detach(),
                "lambda_exc_min": lambdas["exc"].min().detach(),
                "lambda_exc_max": lambdas["exc"].max().detach(),
                "delta_co_abs": torch.zeros((), device=p_input.device),
                "delta_imp_abs": torch.zeros((), device=p_input.device),
                "delta_exc_abs": torch.zeros((), device=p_input.device),
                "delta_total_abs": torch.zeros((), device=p_input.device),
                "reliable_incoming_violation": torch.zeros_like(p_input),
                "reliable_incoming_violation_mean": torch.zeros((), device=p_input.device),
                "disagreement_score": torch.zeros_like(p_input),
                "initial_disagreement_score": torch.zeros_like(p_input),
                "final_disagreement_score": torch.zeros_like(p_input),
                "neighbor_support": torch.zeros_like(p_input),
                "initial_neighbor_support": torch.zeros_like(p_input),
                "final_neighbor_support": torch.zeros_like(p_input),
                "initial_low_support": torch.zeros_like(p_input),
                "effective_disagreement_score": torch.zeros_like(p_input),
                "initial_effective_disagreement_score": torch.zeros_like(p_input),
                "final_effective_disagreement_score": torch.zeros_like(p_input),
                "disagreement_score_mean": torch.zeros((), device=p_input.device),
                "neighbor_support_mean": torch.zeros((), device=p_input.device),
                "effective_disagreement_score_mean": torch.zeros((), device=p_input.device),
                "initial_disagreement_score_mean": torch.zeros((), device=p_input.device),
                "final_disagreement_score_mean": torch.zeros((), device=p_input.device),
                "initial_neighbor_support_mean": torch.zeros((), device=p_input.device),
                "final_neighbor_support_mean": torch.zeros((), device=p_input.device),
                "initial_low_support_mean": torch.zeros((), device=p_input.device),
                "initial_effective_disagreement_score_mean": torch.zeros((), device=p_input.device),
                "final_effective_disagreement_score_mean": torch.zeros((), device=p_input.device),
                "co_disagreement_mean": torch.zeros((), device=p_input.device),
                "imp_disagreement_mean": torch.zeros((), device=p_input.device),
                "exc_disagreement_mean": torch.zeros((), device=p_input.device),
                "source_reliable_violation": torch.zeros_like(p_input),
                "source_reliable_violation_mean": torch.zeros((), device=p_input.device),
                "receiver_gate": torch.zeros_like(p_input),
                "receiver_gate_mean": torch.zeros((), device=p_input.device),
                "final_receiver_gate_mean": torch.zeros((), device=p_input.device),
                "source_gate_mean": torch.zeros((), device=p_input.device),
                "anchor_gate": torch.zeros_like(p_input),
                "anchor_gate_mean": torch.zeros((), device=p_input.device),
            }

        return {
            "p_input": p_input,
            "p_internal": p,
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
    Two-stage CBM with raw/refined task-head adaptation.

    task_head_raw (h1):
      - initialized from an oracle c_gt -> y classifier
      - trained on raw concepts in Stage 1
      - continues adapting on both raw and refined concepts in Stage 2

    task_head_refined (h2):
      - initialized from the trained h1 at the Stage-1/Stage-2 boundary
      - trained only on refined concepts in Stage 2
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
        self.freeze_raw_task_head_stage2 = bool(getattr(cfgs.model, "freeze_raw_task_head_stage2", True))
        self.train_raw_task_loss_stage2 = bool(getattr(cfgs.model, "train_raw_task_loss_stage2", False))
        self.coef_raw_task_stage2 = float(getattr(cfgs.model, "coef_raw_task_stage2", 0.0))
        if self.coef_raw_task_stage2 < 0.0:
            raise ValueError(
                "model.coef_raw_task_stage2 must be >= 0, "
                f"got {self.coef_raw_task_stage2}"
            )
        self.raw_task_head_stage2_lr_scale = float(
            getattr(cfgs.model, "raw_task_head_stage2_lr_scale", 0.5)
        )
        if self.raw_task_head_stage2_lr_scale < 0.0:
            raise ValueError(
                "model.raw_task_head_stage2_lr_scale must be >= 0, "
                f"got {self.raw_task_head_stage2_lr_scale}"
            )
        self.initialize_refined_head_from_raw_head = bool(
            getattr(cfgs.model, "initialize_refined_head_from_raw_head", True)
        )
        self.coef_refined_h1_task = float(getattr(cfgs.model, "coef_refined_h1_task", 1.0))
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
            learnable_update_scale=cfgs.model.learnable_update_scale,
            anchor_low_support_threshold=float(
                cfgs.model.get(
                    "anchor_low_support_threshold",
                    cfgs.model.get("anchor-low-support-threshold", 0.2),
                )
            ),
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
        self._raw_task_head_stage2_lr_initialized = False

        self.train_y_true = []
        self.train_y_pred_raw = []
        self.train_y_pred_refined = []
        self.train_c_true = []
        self.train_c_pred_raw = []
        self.train_c_pred_refined = []

    def _set_requires_grad(self, module, flag: bool):
        for p in module.parameters():
            p.requires_grad = flag

    def _has_trainable_params(self, module):
        return any(p.requires_grad for p in module.parameters())

    def _reset_raw_task_head_stage2_lr(self, opt_raw_task_head):
        if self._raw_task_head_stage2_lr_initialized:
            return
        if not self._has_trainable_params(self.task_head_raw):
            self._raw_task_head_stage2_lr_initialized = True
            return

        stage2_lr = float(self.opt_cfgs.lr_g) * self.raw_task_head_stage2_lr_scale
        for param_group in opt_raw_task_head.param_groups:
            param_group["lr"] = stage2_lr
            param_group["initial_lr"] = stage2_lr
        if hasattr(self, "sch_raw_task_head_stage2"):
            self.sch_raw_task_head_stage2.base_lrs = [
                stage2_lr for _ in opt_raw_task_head.param_groups
            ]
        self._raw_task_head_stage2_lr_initialized = True
        self.print(f"[task head] reset raw task head Stage-2 lr to {stage2_lr:.6g}")

    def _freeze_bn(self, module):
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    def _ramp(self, t, T=10):
        return min(1.0, max(0.0, t / float(T)))

    def _copy_raw_head_to_refined_head(self):
        if not self.initialize_refined_head_from_raw_head:
            self._refined_head_initialized_from_raw = True
            return
        if self._refined_head_initialized_from_raw:
            return
        self.task_head_refined.load_state_dict(self.task_head_raw.state_dict())
        self._refined_head_initialized_from_raw = True
        self.print("[task head] initialized task_head_refined from trained task_head_raw")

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
        print(f"[oracle_task_head_init] initialized task_head_raw from {init_path}", flush=True)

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
        ).clamp(1e-6, 1.0 - 1e-6)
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
            p_refined_for_task_loss = p_refined
            logits_y_raw_for_loss = logits_y_raw
            logits_y_refined_for_loss = logits_y_refined

        raw_task_loss = F.cross_entropy(logits_y_raw_for_loss, y)
        refined_task_loss = F.cross_entropy(logits_y_refined_for_loss, y)
        refined_h1_task_loss = F.cross_entropy(self.task_head_raw(p_refined_for_task_loss), y)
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
            "refined_h1_task_loss": refined_h1_task_loss,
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
            "refined_h1_task_loss": refined_h1_task_loss.detach(),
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
            "lambda_co_min": relation_out["lambda_co_min"],
            "lambda_co_max": relation_out["lambda_co_max"],
            "lambda_imp_min": relation_out["lambda_imp_min"],
            "lambda_imp_max": relation_out["lambda_imp_max"],
            "lambda_exc_min": relation_out["lambda_exc_min"],
            "lambda_exc_max": relation_out["lambda_exc_max"],
            "delta_co_abs": relation_out["delta_co_abs"],
            "delta_imp_abs": relation_out["delta_imp_abs"],
            "delta_exc_abs": relation_out["delta_exc_abs"],
            "delta_total_abs": relation_out["delta_total_abs"],
            "reliable_incoming_violation_mean": relation_out["reliable_incoming_violation_mean"],
            "disagreement_score_mean": relation_out["disagreement_score_mean"],
            "neighbor_support_mean": relation_out["neighbor_support_mean"],
            "effective_disagreement_score_mean": relation_out["effective_disagreement_score_mean"],
            "initial_disagreement_score_mean": relation_out["initial_disagreement_score_mean"],
            "final_disagreement_score_mean": relation_out["final_disagreement_score_mean"],
            "initial_neighbor_support_mean": relation_out["initial_neighbor_support_mean"],
            "final_neighbor_support_mean": relation_out["final_neighbor_support_mean"],
            "initial_low_support_mean": relation_out["initial_low_support_mean"],
            "initial_effective_disagreement_score_mean": relation_out["initial_effective_disagreement_score_mean"],
            "final_effective_disagreement_score_mean": relation_out["final_effective_disagreement_score_mean"],
            "co_disagreement_mean": relation_out["co_disagreement_mean"],
            "imp_disagreement_mean": relation_out["imp_disagreement_mean"],
            "exc_disagreement_mean": relation_out["exc_disagreement_mean"],
            "source_reliable_violation_mean": relation_out["source_reliable_violation_mean"],
            "receiver_gate_mean": relation_out["receiver_gate_mean"],
            "final_receiver_gate_mean": relation_out["final_receiver_gate_mean"],
            "source_gate_mean": relation_out["source_gate_mean"],
            "anchor_gate_mean": relation_out["anchor_gate_mean"],
            "receiver_uncertainty_coef": torch.exp(self.concept_relation_net.log_receiver_uncertainty_coef).detach(),
            "receiver_violation_coef": torch.exp(self.concept_relation_net.log_receiver_violation_coef).detach(),
            "source_reliable_violation_coef": torch.exp(self.concept_relation_net.log_source_reliable_violation_coef).detach(),
            "anchor_certainty_coef": torch.exp(self.concept_relation_net.log_anchor_certainty_coef).detach(),
            "anchor_disagreement_coef": torch.exp(self.concept_relation_net.log_anchor_disagreement_coef).detach(),
            "anchor_low_support_coef": torch.exp(self.concept_relation_net.log_anchor_low_support_coef).detach(),
            "anchor_receiver_release_coef": torch.exp(self.concept_relation_net.log_anchor_receiver_release_coef).detach(),
            "anchor_low_support_threshold": p_raw.new_tensor(self.concept_relation_net.anchor_low_support_threshold),
            "receiver_bias": self.concept_relation_net.receiver_bias.detach(),
            "source_bias": self.concept_relation_net.source_bias.detach(),
            "anchor_bias": self.concept_relation_net.anchor_bias.detach(),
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

        if self.current_epoch >= self.stage1_epochs:
            self._copy_raw_head_to_refined_head()
            self._reset_raw_task_head_stage2_lr(opt_raw_task_head)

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
                self.coef_refined_h1_task * losses["refined_h1_task_loss"],
                self.coef_refined_concept * losses["refined_concept_loss"],
                self.relation_weight * losses["relation_core_loss"],
                self.coef_consistency * losses["consistency_loss"],
                self.coef_logic * losses["logic_loss"],
            ]
            if self.train_raw_task_loss_stage2 and self.coef_raw_task_stage2 > 0.0:
                stage2_loss_terms.append(
                    self.coef_raw_task_stage2 * losses["raw_task_loss"]
                )
            if not self.freeze_pre_concept_model:
                stage2_loss_terms.extend([
                    self.concept_weight * losses["concept_total_loss"],
                    self.coef_au * losses["au_loss"],
                ])
            total_loss = sum(stage2_loss_terms)

            if not self.freeze_pre_concept_model:
                opt_concept.zero_grad()
            opt_raw_task_head.zero_grad()
            opt_refine_path.zero_grad()

            self.manual_backward(total_loss)

            if not self.freeze_pre_concept_model:
                opt_concept.step()
                self._stepped_concept = True
            if self._has_trainable_params(self.task_head_raw):
                opt_raw_task_head.step()
                self._stepped_raw_head = True
            if (not self.freeze_relation_network_stage2) or any(p.requires_grad for p in self.task_head_refined.parameters()):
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
            self._copy_raw_head_to_refined_head()

        self._stepped_concept = False
        self._stepped_raw_head = False
        self._stepped_refine = False

        if self.current_epoch < self.stage1_epochs:
            self._set_requires_grad(self.pre_concept_model, True)
            self._set_requires_grad(self.concept_context_generators, True)
            self._set_requires_grad(self.task_head_raw, True)
            self._set_requires_grad(self.task_head_refined, False)
            self._set_requires_grad(self.concept_relation_net, False)
        else:
            self._set_requires_grad(self.pre_concept_model, not self.freeze_pre_concept_model)
            self._set_requires_grad(self.concept_context_generators, not self.freeze_pre_concept_model)
            self._set_requires_grad(self.task_head_raw, not self.freeze_raw_task_head_stage2)
            self._set_requires_grad(self.task_head_refined, True)
            self._set_requires_grad(self.concept_relation_net, not self.freeze_relation_network_stage2)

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
            if self.current_epoch < self.stage1_epochs:
                self.sch_raw_task_head_stage1.step()
            else:
                self.sch_raw_task_head_stage2.step()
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
        self.sch_raw_task_head_stage1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_raw_task_head,
            T_max=self.stage1_epochs
        )

        # Stage2 schedulers use a fresh cosine horizon for the remaining epochs.
        stage2_epochs = max(1, self.opt_cfgs.max_epochs - self.stage1_epochs)
        self.sch_raw_task_head_stage2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_raw_task_head,
            T_max=stage2_epochs
        )
        self.sch_refine_path = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_refine_path,
            T_max=stage2_epochs
        )

        return [opt_concept, opt_raw_task_head, opt_refine_path]
