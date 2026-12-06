"""ReCBM model and uncertainty conditioned relational refinement.

``ConceptRelationNet`` implements the co-occurrence, implication, and
exclusion messages, together with the source, receiver, and preservation
gates defined in the main paper. ``ReCBM`` implements the two training stages
and their objectives summarized in Supplementary Appendix E.
"""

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
    balanced_binary_cross_entropy,
    refinement_direction_loss,
    relation_direction_loss,
    concept_logic_loss,
    concept_au_loss,
    concept_uncertainty_error_loss,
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
      anchor_gate = (1 - clamp(initial_neighbor_support, 0, 1)) * clamp(1-u, 0, 1)
      p_refined = anchor_gate * p_input + (1-anchor_gate) * p_internal
      - confident inputs with weak initial relation support preserve the input more strongly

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
        trainable_relation_scale=False,
        relation_scale_max=3.0,
        disabled_relations=None,
        gating_mode="normal",
    ):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.num_refine_steps = int(num_refine_steps)
        self.eps = float(eps)
        self.learnable_update_scale = bool(learnable_update_scale)
        self.trainable_relation_scale = bool(trainable_relation_scale)
        self.relation_scale_max = float(relation_scale_max)
        self.disabled_relations = frozenset(disabled_relations or [])
        valid_relations = {"co", "imp", "exc"}
        unknown_relations = self.disabled_relations - valid_relations
        if unknown_relations:
            raise ValueError(
                "disabled_relations contains unknown relation families: "
                f"{sorted(unknown_relations)}; expected a subset of {sorted(valid_relations)}"
            )
        self.gating_mode = str(gating_mode)
        if self.gating_mode not in {"normal", "all_one"}:
            raise ValueError(
                "gating_mode must be one of ['all_one', 'normal'], "
                f"got {self.gating_mode!r}"
            )
        if self.relation_scale_max < 1.0:
            raise ValueError(
                "relation_scale_max must be >= 1, "
                f"got {self.relation_scale_max}"
            )
        self.A_co_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_imp_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_exc_raw = nn.Parameter(torch.full((n_concepts, n_concepts), -6.0))
        self.A_co_scale_raw = nn.Parameter(torch.zeros(n_concepts, n_concepts))
        self.A_imp_scale_raw = nn.Parameter(torch.zeros(n_concepts, n_concepts))
        self.A_exc_scale_raw = nn.Parameter(torch.zeros(n_concepts, n_concepts))

        self.log_update_scale = nn.Parameter(torch.log(torch.tensor(float(init_update_scale))))

        # Per-target relation strengths. Shape: [target_concept].
        self.log_lambda_co = nn.Parameter(torch.zeros(n_concepts))
        self.log_lambda_imp = nn.Parameter(torch.zeros(n_concepts))
        self.log_lambda_exc = nn.Parameter(torch.zeros(n_concepts))

        # Learnable evidence calibration for relation families/directions.
        self.log_co_positive_evidence_weight = nn.Parameter(torch.tensor(0.0))
        self.log_co_negative_evidence_weight = nn.Parameter(torch.tensor(0.0))
        self.log_imp_positive_evidence_weight = nn.Parameter(torch.tensor(0.0))
        self.log_imp_negative_evidence_weight = nn.Parameter(torch.tensor(0.0))
        self.log_exc_negative_evidence_weight = nn.Parameter(torch.tensor(0.0))

        # Positive slopes keep the semantics stable; biases are unconstrained.
        # receiver: open for high uncertainty and/or strong reliable incoming violation
        self.log_receiver_uncertainty_coef = nn.Parameter(torch.tensor(0.0))
        self.log_receiver_violation_coef = nn.Parameter(torch.tensor(0.0))
        self.receiver_bias = nn.Parameter(torch.tensor(-0.5))

        # source: raw certainty is a hard reliability ceiling; reliable-neighbor
        # violation can further reduce influence among otherwise certain sources.
        self.log_source_reliable_violation_coef = nn.Parameter(torch.tensor(0.0))
        self.source_bias = nn.Parameter(torch.tensor(0.5))

        # Anchor coefficient parameters are kept for checkpoint compatibility;
        # the current forward formula uses only uncertainty and initial support.
        self.log_anchor_certainty_coef = nn.Parameter(torch.tensor(0.0))
        self.log_anchor_disagreement_coef = nn.Parameter(torch.tensor(0.0))
        self.anchor_bias = nn.Parameter(torch.tensor(0.5))

        self.register_buffer("eye", torch.eye(n_concepts))
        self.register_buffer("concept_prior", torch.full((n_concepts,), 0.5))

    def get_A(self):
        A_co = compute_A(self.A_co_raw, symmetric=True)
        A_imp = compute_A(self.A_imp_raw, symmetric=False)
        A_exc = compute_A(self.A_exc_raw, symmetric=True)
        if self.trainable_relation_scale:
            scale_co = (1.0 + self.A_co_scale_raw).clamp(0.0, self.relation_scale_max)
            scale_imp = (1.0 + self.A_imp_scale_raw).clamp(0.0, self.relation_scale_max)
            scale_exc = (1.0 + self.A_exc_scale_raw).clamp(0.0, self.relation_scale_max)
            scale_co = 0.5 * (scale_co + scale_co.t())
            scale_exc = 0.5 * (scale_exc + scale_exc.t())
            A_co = (A_co * scale_co).clamp(0.0, 1.0)
            A_imp = (A_imp * scale_imp).clamp(0.0, 1.0)
            A_exc = (A_exc * scale_exc).clamp(0.0, 1.0)

        eye = self.eye.to(device=A_co.device, dtype=A_co.dtype)
        A_co = A_co * (1.0 - eye)
        A_imp = A_imp * (1.0 - eye)
        A_exc = A_exc * (1.0 - eye)
        # Mask relation families in the differentiable forward path. Multiplying
        # by zero also guarantees that disabled relation parameters receive no
        # gradient from either refinement or relation losses.
        if "co" in self.disabled_relations:
            A_co = A_co * 0.0
        if "imp" in self.disabled_relations:
            A_imp = A_imp * 0.0
        if "exc" in self.disabled_relations:
            A_exc = A_exc * 0.0
        return A_co, A_imp, A_exc


    def _relation_scale_stats(self):
        scale_co = (1.0 + self.A_co_scale_raw).clamp(0.0, self.relation_scale_max)
        scale_imp = (1.0 + self.A_imp_scale_raw).clamp(0.0, self.relation_scale_max)
        scale_exc = (1.0 + self.A_exc_scale_raw).clamp(0.0, self.relation_scale_max)
        return {
            "relation_scale_co_mean": scale_co.mean().detach(),
            "relation_scale_imp_mean": scale_imp.mean().detach(),
            "relation_scale_exc_mean": scale_exc.mean().detach(),
            "relation_scale_co_min": scale_co.min().detach(),
            "relation_scale_imp_min": scale_imp.min().detach(),
            "relation_scale_exc_min": scale_exc.min().detach(),
            "relation_scale_co_max": scale_co.max().detach(),
            "relation_scale_imp_max": scale_imp.max().detach(),
            "relation_scale_exc_max": scale_exc.max().detach(),
        }

    def _positive_lambdas(self):
        return {
            "co": torch.exp(self.log_lambda_co),
            "imp": torch.exp(self.log_lambda_imp),
            "exc": torch.exp(self.log_lambda_exc),
        }

    def _positive_update_scale(self):
        return torch.exp(self.log_update_scale)

    def _positive_evidence_weights(self):
        return {
            "co_positive": torch.exp(self.log_co_positive_evidence_weight),
            "co_negative": torch.exp(self.log_co_negative_evidence_weight),
            "imp_positive": torch.exp(self.log_imp_positive_evidence_weight),
            "imp_negative": torch.exp(self.log_imp_negative_evidence_weight),
            "exc_negative": torch.exp(self.log_exc_negative_evidence_weight),
        }

    def _positive_gate_coefficients(self):
        return {
            "receiver_uncertainty": torch.exp(self.log_receiver_uncertainty_coef),
            "receiver_violation": torch.exp(self.log_receiver_violation_coef),
            "source_reliable_violation": torch.exp(self.log_source_reliable_violation_coef),
            "anchor_certainty": torch.exp(self.log_anchor_certainty_coef),
            "anchor_disagreement": torch.exp(self.log_anchor_disagreement_coef),
        }

    def _normalize_message(self, msg, weight, dim):
        return msg.sum(dim=dim) / (weight.sum(dim=dim) + self.eps)

    def _safe_relation_pred(self, positive, negative):
        evidence_mass = positive + negative
        relation_pred = positive / (evidence_mass + self.eps)
        mass_gate = evidence_mass / (evidence_mass + 1.0)
        return relation_pred.clamp(0.0, 1.0), evidence_mass, mass_gate.clamp(0.0, 1.0)

    def _aggregate_relation_evidence(self, p, source_gate, A_co, A_imp, A_exc, lambdas=None):
        p_source = p.unsqueeze(2)  # [B, source_i, 1]
        p_target = p.unsqueeze(1)  # [B, 1, target_j]
        source_gate_ij = source_gate.unsqueeze(2)
        evidence_weights = self._positive_evidence_weights()
        if lambdas is None:
            lambda_co = lambda_imp = lambda_exc = 1.0
        else:
            lambda_co = lambdas["co"].view(1, 1, -1)
            lambda_imp = lambdas["imp"].view(1, 1, -1)
            lambda_exc = lambdas["exc"].view(1, 1, -1)

        W_co = A_co.unsqueeze(0) * source_gate_ij * lambda_co
        co_positive = evidence_weights["co_positive"] * (W_co * p_source).sum(dim=1)
        co_negative = evidence_weights["co_negative"] * (W_co * (1.0 - p_source)).sum(dim=1)

        W_imp = A_imp.unsqueeze(0) * source_gate_ij * lambda_imp
        imp_positive = evidence_weights["imp_positive"] * (W_imp * p_source).sum(dim=1)

        # Contrapositive of i=>j: evidence that j is absent supports i being absent.
        W_imp_contra = A_imp.t().unsqueeze(0) * source_gate_ij * lambda_imp
        imp_negative = evidence_weights["imp_negative"] * (W_imp_contra * (1.0 - p_source)).sum(dim=1)

        W_exc = A_exc.unsqueeze(0) * source_gate_ij * lambda_exc
        exc_violation = F.relu(p_source + p_target - 1.0)
        exc_negative = evidence_weights["exc_negative"] * (W_exc * exc_violation).sum(dim=1)

        positive = co_positive + imp_positive
        negative = co_negative + imp_negative + exc_negative
        relation_pred, evidence_mass, mass_gate = self._safe_relation_pred(positive, negative)
        receiver_violation = mass_gate * (relation_pred - p).abs()
        delta_total = relation_pred - p

        co_pred, co_mass, co_mass_gate = self._safe_relation_pred(co_positive, co_negative)
        delta_co = co_pred - p
        imp_pred, imp_mass, imp_mass_gate = self._safe_relation_pred(imp_positive, imp_negative)
        delta_imp = imp_pred - p
        exc_pred, exc_mass, exc_mass_gate = self._safe_relation_pred(torch.zeros_like(exc_negative), exc_negative)
        delta_exc = exc_pred - p

        positive_mass_gate = positive / (evidence_mass + 1.0)
        negative_mass_gate = negative / (evidence_mass + 1.0)

        return {
            "positive_evidence": positive,
            "negative_evidence": negative,
            "co_positive_evidence": co_positive,
            "co_negative_evidence": co_negative,
            "imp_positive_evidence": imp_positive,
            "imp_negative_evidence": imp_negative,
            "exc_negative_evidence": exc_negative,
            "relation_pred": relation_pred,
            "evidence_mass": evidence_mass,
            "mass_gate": mass_gate,
            "receiver_violation": receiver_violation,
            "delta_total": delta_total,
            "delta_co": delta_co,
            "delta_imp": delta_imp,
            "delta_exc": delta_exc,
            "positive_direction_gate": positive_mass_gate.clamp(0.0, 1.0),
            "negative_direction_gate": negative_mass_gate.clamp(0.0, 1.0),
        }

    def _get_source_gate(self, u, source_violation):
        if self.gating_mode == "all_one":
            return torch.ones_like(u)
        coefficients = self._positive_gate_coefficients()
        certainty = (1.0 - u).clamp(0.0, 1.0)
        source_logits = (
            -coefficients["source_reliable_violation"] * source_violation
            + self.source_bias
        )
        source_gate = certainty * torch.sigmoid(source_logits)
        return source_gate

    def _get_receiver_gate(self, u, receiver_violation):
        if self.gating_mode == "all_one":
            return torch.ones_like(u)
        coefficients = self._positive_gate_coefficients()
        receiver_logits = (
            coefficients["receiver_uncertainty"] * u
            + coefficients["receiver_violation"] * receiver_violation
            + self.receiver_bias
        )
        return torch.sigmoid(receiver_logits)

    def _get_anchor_gate(self, mass_gate, u):
        if self.gating_mode == "all_one":
            # The anchor is a preservation weight rather than an update gate:
            # p_refined = anchor * p_input + (1 - anchor) * p_updated.
            # Returning one here would therefore discard every relation update
            # and turn the ablation into an identity/no-refinement baseline.
            # For the ungated ablation, source and receiver gates are one while
            # the preservation anchor is zero, so relation updates reach output.
            return torch.zeros_like(u)
        certainty = (1.0 - u).clamp(0.0, 1.0)
        anchor_gate = (1.0 - mass_gate.clamp(0.0, 1.0)) * certainty
        return anchor_gate

    def _single_step(self, p, u, A_co, A_imp, A_exc):
        lambdas = self._positive_lambdas()
        update_scale = self._positive_update_scale() if self.learnable_update_scale else p.new_tensor(1.0)

        certainty = (1.0 - u).clamp(0.0, 1.0)
        tentative = self._aggregate_relation_evidence(p, certainty, A_co, A_imp, A_exc, lambdas)
        source_violation = tentative["receiver_violation"]
        source_gate = self._get_source_gate(u, source_violation)

        evidence = self._aggregate_relation_evidence(p, source_gate, A_co, A_imp, A_exc, lambdas)
        receiver_violation = evidence["receiver_violation"]
        receiver_gate = self._get_receiver_gate(u, receiver_violation)

        delta_co = evidence["delta_co"]
        delta_imp = evidence["delta_imp"]
        delta_exc = evidence["delta_exc"]
        delta_total = evidence["delta_total"]

        update_gate = receiver_gate * evidence["mass_gate"]
        p_next = (p + update_scale * update_gate * delta_total).clamp(
            self.eps, 1.0 - self.eps
        )

        disagreement_score = receiver_violation
        neighbor_support = evidence["mass_gate"]
        effective_disagreement_score = receiver_violation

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
            "delta_co": delta_co,
            "delta_imp": delta_imp,
            "delta_exc": delta_exc,
            "delta_total": delta_total,
            "positive_direction_gate": evidence["positive_direction_gate"],
            "negative_direction_gate": evidence["negative_direction_gate"],
            "delta_co_abs": delta_co.abs().mean().detach(),
            "delta_imp_abs": delta_imp.abs().mean().detach(),
            "delta_exc_abs": delta_exc.abs().mean().detach(),
            "delta_total_abs": delta_total.abs().mean().detach(),
            "positive_evidence": evidence["positive_evidence"],
            "negative_evidence": evidence["negative_evidence"],
            "evidence_mass": evidence["evidence_mass"],
            "mass_gate": evidence["mass_gate"],
            "relation_pred": evidence["relation_pred"],
            "receiver_violation": receiver_violation,
            "source_violation": source_violation,
            "update_gate": update_gate,
            "positive_evidence_mean": evidence["positive_evidence"].mean().detach(),
            "negative_evidence_mean": evidence["negative_evidence"].mean().detach(),
            "evidence_mass_mean": evidence["evidence_mass"].mean().detach(),
            "mass_gate_mean": evidence["mass_gate"].mean().detach(),
            "update_gate_mean": update_gate.mean().detach(),
            "relation_pred_mean": evidence["relation_pred"].mean().detach(),
            "receiver_violation_mean": receiver_violation.mean().detach(),
            "source_violation_mean": source_violation.mean().detach(),
            "positive_direction_evidence_mean": evidence["positive_evidence"].mean().detach(),
            "negative_direction_evidence_mean": evidence["negative_evidence"].mean().detach(),
            "positive_direction_gate_mean": evidence["positive_direction_gate"].mean().detach(),
            "negative_direction_gate_mean": evidence["negative_direction_gate"].mean().detach(),
            "reliable_incoming_violation": receiver_violation,
            "reliable_incoming_violation_mean": receiver_violation.mean().detach(),
            "disagreement_score": disagreement_score,
            "disagreement_score_mean": disagreement_score.mean().detach(),
            "neighbor_support": neighbor_support,
            "neighbor_support_mean": neighbor_support.mean().detach(),
            "effective_disagreement_score": effective_disagreement_score,
            "effective_disagreement_score_mean": effective_disagreement_score.mean().detach(),
            "co_disagreement_mean": evidence["delta_co"].abs().mean().detach(),
            "imp_disagreement_mean": evidence["delta_imp"].abs().mean().detach(),
            "exc_disagreement_mean": evidence["delta_exc"].abs().mean().detach(),
            "source_reliable_violation": source_violation,
            "source_reliable_violation_mean": source_violation.mean().detach(),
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
            p_step_input = p
            p, step_stats = self._single_step(p, u_input, A_co, A_imp, A_exc)
            step_stats = {
                **step_stats,
                "p_input": p_step_input,
            }
            stats_per_step.append(step_stats)

        if len(stats_per_step) > 0:
            initial_stats = stats_per_step[0]
            final_stats = stats_per_step[-1]
            anchor_gate = self._get_anchor_gate(
                initial_stats["mass_gate"], u_input
            )
        else:
            anchor_gate = torch.zeros_like(p_input)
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
                "initial_effective_disagreement_score": initial_stats["effective_disagreement_score"],
                "final_effective_disagreement_score": final_stats["effective_disagreement_score"],
                "initial_disagreement_score_mean": initial_stats["disagreement_score_mean"],
                "final_disagreement_score_mean": final_stats["disagreement_score_mean"],
                "initial_neighbor_support_mean": initial_stats["neighbor_support_mean"],
                "final_neighbor_support_mean": final_stats["neighbor_support_mean"],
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
                "delta_co": torch.zeros_like(p_input),
                "delta_imp": torch.zeros_like(p_input),
                "delta_exc": torch.zeros_like(p_input),
                "delta_total": torch.zeros_like(p_input),
                "positive_direction_gate": torch.zeros_like(p_input),
                "negative_direction_gate": torch.zeros_like(p_input),
                "delta_co_abs": torch.zeros((), device=p_input.device),
                "delta_imp_abs": torch.zeros((), device=p_input.device),
                "delta_exc_abs": torch.zeros((), device=p_input.device),
                "delta_total_abs": torch.zeros((), device=p_input.device),
                "positive_direction_evidence_mean": torch.zeros((), device=p_input.device),
                "negative_direction_evidence_mean": torch.zeros((), device=p_input.device),
                "positive_direction_gate_mean": torch.zeros((), device=p_input.device),
                "negative_direction_gate_mean": torch.zeros((), device=p_input.device),
                "reliable_incoming_violation": torch.zeros_like(p_input),
                "reliable_incoming_violation_mean": torch.zeros((), device=p_input.device),
                "disagreement_score": torch.zeros_like(p_input),
                "initial_disagreement_score": torch.zeros_like(p_input),
                "final_disagreement_score": torch.zeros_like(p_input),
                "neighbor_support": torch.zeros_like(p_input),
                "initial_neighbor_support": torch.zeros_like(p_input),
                "final_neighbor_support": torch.zeros_like(p_input),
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
                "update_gate": torch.zeros_like(p_input),
                "update_gate_mean": torch.zeros((), device=p_input.device),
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
            **self._relation_scale_stats(),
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

        self.concept_weight = cfgs.model.coef_concept_loss
        self.task_weight = cfgs.model.coef_task_loss
        self.l2_weight = cfgs.model.l2_weight
        self.relation_weight = cfgs.model.relation_weight
        self.coef_refined_concept_bce = float(getattr(cfgs.model, "coef_refined_concept_bce", 0.0))
        self.coef_refined_concept_aug_bce = float(getattr(cfgs.model, "coef_refined_concept_aug_bce", self.coef_refined_concept_bce))
        self.coef_refinement_direction = float(getattr(cfgs.model, "coef_refinement_direction", 0.0))
        self.coef_relation_direction = float(getattr(cfgs.model, "coef_relation_direction", 0.0))
        for name, value in (
            ("coef_refined_concept_bce", self.coef_refined_concept_bce),
            ("coef_refined_concept_aug_bce", self.coef_refined_concept_aug_bce),
            ("coef_refinement_direction", self.coef_refinement_direction),
            ("coef_relation_direction", self.coef_relation_direction),
        ):
            if value < 0.0:
                raise ValueError(f"model.{name} must be >= 0, got {value}")
        self.coef_consistency = cfgs.model.coef_consistency
        self.coef_kl = cfgs.model.coef_kl
        self.coef_au = cfgs.model.coef_au
        self.uncertainty_loss_type = str(getattr(cfgs.model, "uncertainty_loss_type", "error_bce"))
        valid_uncertainty_loss_types = {"error_bce", "au", "none"}
        if self.uncertainty_loss_type not in valid_uncertainty_loss_types:
            raise ValueError(
                "model.uncertainty_loss_type must be one of "
                f"{sorted(valid_uncertainty_loss_types)}, got {self.uncertainty_loss_type}"
            )
        self.coef_uncertainty_error = float(getattr(cfgs.model, "coef_uncertainty_error", 1.0))
        if self.coef_uncertainty_error < 0.0:
            raise ValueError(
                "model.coef_uncertainty_error must be >= 0, "
                f"got {self.coef_uncertainty_error}"
            )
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
        self.train_time_concept_state_aug = bool(
            getattr(cfgs.model, "train_time_concept_state_aug", False)
        )
        self.concept_aug_ratio = float(getattr(cfgs.model, "concept_aug_ratio", 0.0))
        if not 0.0 <= self.concept_aug_ratio <= 1.0:
            raise ValueError(
                "model.concept_aug_ratio must be in [0, 1], "
                f"got {self.concept_aug_ratio}"
            )
        self.loss_concept = loss_concept
        self.loss_kl_c = kl_loss_c

        self.pre_concept_model, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )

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
            trainable_relation_scale=bool(getattr(cfgs.model, "trainable_relation_scale", False)),
            relation_scale_max=float(getattr(cfgs.model, "relation_scale_max", 3.0)),
            disabled_relations=getattr(cfgs.model, "disabled_relations", []),
            gating_mode=str(getattr(cfgs.model, "gating_mode", "normal")),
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
        pass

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
        pass

    def _load_oracle_task_head_init(self):
        if self.oracle_task_head_init_path is None or str(self.oracle_task_head_init_path).strip() == "":
            return
        init_path = str(self.oracle_task_head_init_path).strip()
        if not os.path.exists(init_path):
            raise FileNotFoundError(
                f"oracle_task_head_init_path not found: {init_path}"
            )

        pass
        ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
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
        pass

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

    def _sample_mask(self, eligible_mask, ratio):
        if ratio <= 0.0:
            return torch.zeros_like(eligible_mask, dtype=torch.bool)
        return eligible_mask.bool() & (torch.rand_like(eligible_mask.float()) < float(ratio))

    def _apply_concept_state_aug(self, p_raw, u_raw, c_true, concept_mask=None):
        valid_mask = torch.ones_like(c_true, dtype=torch.bool) if concept_mask is None else concept_mask.bool()
        gt_positive = (c_true >= 0.5) & valid_mask
        gt_negative = (c_true < 0.5) & valid_mask
        gt1_high_u_mask = self._sample_mask(gt_positive, self.concept_aug_ratio)
        gt0_high_u_mask = self._sample_mask(gt_negative, self.concept_aug_ratio)
        aug_mask = gt1_high_u_mask | gt0_high_u_mask

        p_aug = p_raw.detach().clone()
        u_aug = u_raw.detach().clone()
        wrong_positive_state = torch.full_like(p_aug, 1e-3)
        wrong_negative_state = torch.full_like(p_aug, 1.0 - 1e-3)
        p_aug = torch.where(gt1_high_u_mask, wrong_positive_state, p_aug)
        p_aug = torch.where(gt0_high_u_mask, wrong_negative_state, p_aug)
        u_aug = torch.where(aug_mask, torch.ones_like(u_aug), u_aug)
        return p_aug, u_aug, aug_mask.float(), gt1_high_u_mask.float(), gt0_high_u_mask.float()

    def forward(self, x):
        alpha, beta, p_raw, u_raw = self.extract_raw_concepts(x)
        logits_y_raw = self.task_head_raw(p_raw)

        p_refined, relation_out = self.refine_concepts(p_raw.detach(), u_raw.detach())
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

    def _unpack_batch(self, batch):
        if len(batch) == 4:
            x, y, c, concept_mask = batch
            return x, y, c, concept_mask.float()
        x, y, c = batch
        return x, y, c, torch.ones_like(c, dtype=torch.float32)

    def _compute_losses(self, batch):
        x, y, c, concept_mask = self._unpack_batch(batch)
        c_float = c.float()
        concept_mask = concept_mask.to(device=c_float.device, dtype=c_float.dtype)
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

        concept_loss = self.loss_concept(alpha, beta, c_float, mask=concept_mask)
        kl_weight = self._ramp(self.current_epoch, self.annealing_steps) * self.coef_kl
        kl_loss = self.loss_kl_c(alpha, beta, c_float, mask=concept_mask)
        concept_total_loss = concept_loss + kl_weight * kl_loss

        raw_task_loss = F.cross_entropy(logits_y_raw, y)
        refined_task_loss = F.cross_entropy(logits_y_refined, y)
        refined_h1_task_loss = F.cross_entropy(self.task_head_raw(p_refined), y)
        p_internal = relation_out["p_internal"]
        natural_refined_concept_loss = balanced_binary_cross_entropy(p_refined, c_float, mask=concept_mask)
        final_refinement_direction_loss = refinement_direction_loss(p_raw, p_refined, c_float, mask=concept_mask)
        internal_refinement_direction_loss = refinement_direction_loss(p_raw, p_internal, c_float, mask=concept_mask)
        refinement_endpoint_direction_loss = (
            final_refinement_direction_loss + internal_refinement_direction_loss
        ) / 2.0
        positive_preservation_loss = refinement_endpoint_direction_loss
        concept_state_aug_loss = torch.zeros((), device=p_raw.device, dtype=p_raw.dtype)
        concept_state_aug_mask = torch.zeros_like(p_raw)
        concept_state_aug_gt1_high_u_mask = torch.zeros_like(p_raw)
        concept_state_aug_gt0_high_u_mask = torch.zeros_like(p_raw)
        concept_state_aug_refined_acc = torch.zeros((), device=p_raw.device, dtype=p_raw.dtype)
        if (
            self.current_epoch >= self.stage1_epochs
            and self.train_time_concept_state_aug
            and self.concept_aug_ratio > 0.0
        ):
            (
                p_aug,
                u_aug,
                concept_state_aug_mask,
                concept_state_aug_gt1_high_u_mask,
                concept_state_aug_gt0_high_u_mask,
            ) = self._apply_concept_state_aug(p_raw, u_raw, c_float, concept_mask=concept_mask)
            p_aug_refined, _ = self.refine_concepts(p_aug, u_aug)
            concept_state_aug_supervision_mask = concept_state_aug_mask * concept_mask
            denom = concept_state_aug_supervision_mask.sum()
            if denom > 0:
                concept_state_aug_loss = balanced_binary_cross_entropy(
                    p_aug_refined,
                    c_float,
                    mask=concept_state_aug_supervision_mask,
                )
                aug_correct = ((p_aug_refined >= 0.5) == (c_float >= 0.5)).float()
                concept_state_aug_refined_acc = (
                    aug_correct * concept_state_aug_supervision_mask
                ).sum() / denom.clamp_min(1.0)
        direct_refined_concept_loss = natural_refined_concept_loss + concept_state_aug_loss
        relation_direction_terms = [
            relation_direction_loss(
                p_input=step_stats["p_input"],
                relation_pred=step_stats["relation_pred"],
                target=c_float,
                mass_gate=step_stats["mass_gate"],
                mask=concept_mask,
            )
            for step_stats in relation_out["refine_stats"]
        ]
        if len(relation_direction_terms) > 0:
            relation_consensus_direction_loss = sum(relation_direction_terms) / len(relation_direction_terms)
        else:
            relation_consensus_direction_loss = p_raw.new_zeros(())
        refined_concept_loss = (
            self.coef_refined_concept_bce * natural_refined_concept_loss
            + self.coef_refined_concept_aug_bce * concept_state_aug_loss
            + self.coef_refinement_direction * refinement_endpoint_direction_loss
            + self.coef_relation_direction * relation_consensus_direction_loss
        )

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
            mask=concept_mask,
        )
        uncertainty_error_loss = concept_uncertainty_error_loss(
            p_raw=p_raw,
            u_raw=u_raw,
            c_true=c_float,
            mask=concept_mask,
        )
        if self.uncertainty_loss_type == "error_bce":
            uncertainty_total_loss = self.coef_uncertainty_error * uncertainty_error_loss
        elif self.uncertainty_loss_type == "au":
            uncertainty_total_loss = self.coef_au * au_loss
        else:
            uncertainty_total_loss = torch.zeros((), device=p_raw.device, dtype=p_raw.dtype)

        losses = {
            "concept_total_loss": concept_total_loss,
            "concept_loss": concept_loss,
            "kl_loss": kl_loss,
            "raw_task_loss": raw_task_loss,
            "refined_task_loss": refined_task_loss,
            "refined_h1_task_loss": refined_h1_task_loss,
            "refined_concept_loss": refined_concept_loss,
            "direct_refined_concept_loss": direct_refined_concept_loss,
            "natural_refined_concept_loss": natural_refined_concept_loss,
            "positive_preservation_loss": positive_preservation_loss,
            "refinement_endpoint_direction_loss": refinement_endpoint_direction_loss,
            "relation_direction_loss": relation_consensus_direction_loss,
            "final_refinement_direction_loss": final_refinement_direction_loss,
            "internal_refinement_direction_loss": internal_refinement_direction_loss,
            "concept_state_aug_loss": concept_state_aug_loss,
            "consistency_loss": consistency_loss,
            "relation_core_loss": relation_core_loss,
            "logic_loss": logic_loss,
            "au_loss": au_loss,
            "uncertainty_error_loss": uncertainty_error_loss,
            "uncertainty_total_loss": uncertainty_total_loss,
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
            "direct_refined_concept_loss": direct_refined_concept_loss.detach(),
            "natural_refined_concept_loss": natural_refined_concept_loss.detach(),
            "positive_preservation_loss": positive_preservation_loss.detach(),
            "refinement_endpoint_direction_loss": refinement_endpoint_direction_loss.detach(),
            "relation_direction_loss": relation_consensus_direction_loss.detach(),
            "final_refinement_direction_loss": final_refinement_direction_loss.detach(),
            "internal_refinement_direction_loss": internal_refinement_direction_loss.detach(),
            "concept_state_aug_loss": concept_state_aug_loss.detach(),
            "concept_state_aug_ratio": concept_state_aug_mask.detach().mean(),
            "concept_state_aug_gt1_high_u_ratio": concept_state_aug_gt1_high_u_mask.detach().mean(),
            "concept_state_aug_gt0_high_u_ratio": concept_state_aug_gt0_high_u_mask.detach().mean(),
            "concept_state_aug_refined_acc": concept_state_aug_refined_acc.detach(),
            "concept_supervision_coverage": concept_mask.detach().mean(),
            "consistency_loss": consistency_loss.detach(),
            "relation_core_loss": relation_core_loss.detach(),
            "logic_loss": logic_loss.detach(),
            "au_loss": au_loss.detach(),
            "uncertainty_error_loss": uncertainty_error_loss.detach(),
            "uncertainty_total_loss": uncertainty_total_loss.detach(),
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
            "positive_evidence_mean": relation_out["positive_evidence_mean"],
            "negative_evidence_mean": relation_out["negative_evidence_mean"],
            "evidence_mass_mean": relation_out["evidence_mass_mean"],
            "mass_gate_mean": relation_out["mass_gate_mean"],
            "update_gate_mean": relation_out["update_gate_mean"],
            "relation_pred_mean": relation_out["relation_pred_mean"],
            "receiver_violation_mean": relation_out["receiver_violation_mean"],
            "source_violation_mean": relation_out["source_violation_mean"],
            "positive_direction_evidence_mean": relation_out["positive_direction_evidence_mean"],
            "negative_direction_evidence_mean": relation_out["negative_direction_evidence_mean"],
            "positive_direction_gate_mean": relation_out["positive_direction_gate_mean"],
            "negative_direction_gate_mean": relation_out["negative_direction_gate_mean"],
            "reliable_incoming_violation_mean": relation_out["reliable_incoming_violation_mean"],
            "disagreement_score_mean": relation_out["disagreement_score_mean"],
            "neighbor_support_mean": relation_out["neighbor_support_mean"],
            "effective_disagreement_score_mean": relation_out["effective_disagreement_score_mean"],
            "initial_disagreement_score_mean": relation_out["initial_disagreement_score_mean"],
            "final_disagreement_score_mean": relation_out["final_disagreement_score_mean"],
            "initial_neighbor_support_mean": relation_out["initial_neighbor_support_mean"],
            "final_neighbor_support_mean": relation_out["final_neighbor_support_mean"],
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
            "receiver_bias": self.concept_relation_net.receiver_bias.detach(),
            "source_bias": self.concept_relation_net.source_bias.detach(),
            "anchor_bias": self.concept_relation_net.anchor_bias.detach(),
            "co_positive_evidence_weight": torch.exp(self.concept_relation_net.log_co_positive_evidence_weight).detach(),
            "co_negative_evidence_weight": torch.exp(self.concept_relation_net.log_co_negative_evidence_weight).detach(),
            "imp_positive_evidence_weight": torch.exp(self.concept_relation_net.log_imp_positive_evidence_weight).detach(),
            "imp_negative_evidence_weight": torch.exp(self.concept_relation_net.log_imp_negative_evidence_weight).detach(),
            "exc_negative_evidence_weight": torch.exp(self.concept_relation_net.log_exc_negative_evidence_weight).detach(),
            **self.concept_relation_net._relation_scale_stats(),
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
                + losses["uncertainty_total_loss"]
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
                losses["refined_concept_loss"],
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
                    losses["uncertainty_total_loss"],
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
        x, _, _, _ = self._unpack_batch(batch)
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

    def _relation_strength_parameter_names(self):
        a_names = {"A_co_raw", "A_imp_raw", "A_exc_raw"}
        scale_names = {"A_co_scale_raw", "A_imp_scale_raw", "A_exc_scale_raw"}
        lambda_names = {"log_lambda_co", "log_lambda_imp", "log_lambda_exc"}
        evidence_names = {
            "log_co_positive_evidence_weight",
            "log_co_negative_evidence_weight",
            "log_imp_positive_evidence_weight",
            "log_imp_negative_evidence_weight",
            "log_exc_negative_evidence_weight",
        }
        return a_names, scale_names, lambda_names, evidence_names

    def _apply_relation_strength_mode(self):
        a_names, scale_names, lambda_names, evidence_names = self._relation_strength_parameter_names()
        relation_net = self.concept_relation_net
        with torch.no_grad():
            if self.trainable_A:
                for name in scale_names | lambda_names | evidence_names:
                    param = getattr(relation_net, name)
                    param.zero_()
        for name, param in relation_net.named_parameters():
            if name in a_names:
                param.requires_grad = bool(self.trainable_A)
            elif name in scale_names:
                param.requires_grad = (not self.trainable_A) and relation_net.trainable_relation_scale
            elif name in lambda_names or name in evidence_names:
                param.requires_grad = not self.trainable_A

    def on_fit_start(self):
        self._load_oracle_task_head_init()

        if self.A_init_path is None or str(self.A_init_path).strip() == "":
            pass
            return
        if not os.path.exists(self.A_init_path):
            raise FileNotFoundError(f"A_init_path not found: {self.A_init_path}")

        ckpt = torch.load(self.A_init_path, map_location="cpu", weights_only=True)
        dm = self.trainer.datamodule
        if ckpt.get("concept_names") is not None and hasattr(dm, "concept_list"):
            assert ckpt["concept_names"] == dm.concept_list, "Concept order mismatch!"

        with torch.no_grad():
            self.concept_relation_net.A_co_raw.copy_(ckpt["A_co_raw_init"].to(self.concept_relation_net.A_co_raw.device))
            self.concept_relation_net.A_imp_raw.copy_(ckpt["A_imp_raw_init"].to(self.concept_relation_net.A_imp_raw.device))
            self.concept_relation_net.A_exc_raw.copy_(ckpt["A_exc_raw_init"].to(self.concept_relation_net.A_exc_raw.device))
            stats = ckpt.get("stats", {})
            if isinstance(stats, dict) and stats.get("P1") is not None:
                prior = stats["P1"].to(
                    device=self.concept_relation_net.concept_prior.device,
                    dtype=self.concept_relation_net.concept_prior.dtype,
                ).clamp(0.0, 1.0)
                self.concept_relation_net.concept_prior.copy_(prior)
        pass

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

            self._apply_relation_strength_mode()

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
        a_names, scale_names, lambda_names, evidence_names = self._relation_strength_parameter_names()
        if self.trainable_A:
            frozen_strength_names = scale_names | lambda_names | evidence_names
        else:
            frozen_strength_names = set(a_names)
            if not self.concept_relation_net.trainable_relation_scale:
                frozen_strength_names.update(scale_names)
        relation_params = [
            p for name, p in self.concept_relation_net.named_parameters()
            if name not in frozen_strength_names
        ]
        refine_path_params = relation_params + list(self.task_head_refined.parameters())
        opt_refine_path = torch.optim.AdamW(
            refine_path_params,
            lr=self.opt_cfgs.lr_g * 0.5,  # Stage 2 starts at half the Stage 1 learning rate.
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
