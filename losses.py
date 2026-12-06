
"""Training losses used by ReCBM.

This file contains the evidential concept objective used in Stage 1 and the
relation, direction, uncertainty error, and semantic conflict objectives used
in Stage 2. Their combination is specified by the final YAML configurations.
"""

import torch
import torch.nn.functional as F


def weighted_mean(x, w, eps=1e-8):
    num = (x * w).sum(dim=(-2, -1))          # [B]
    den = w.sum(dim=(-2, -1)) + eps          # [1] or [B]
    per_sample = num / den
    return per_sample.mean()


def _masked_mean(loss, mask=None, weight=1.0, eps=1e-8):
    weighted = loss * weight
    if mask is None:
        return weighted.mean()
    mask = mask.to(device=loss.device, dtype=loss.dtype)
    return (weighted * mask).sum() / mask.sum().clamp_min(eps)


def loss_concept(alpha, beta, concept, concept_weight=None, mask=None):
    if concept_weight is None:
        concept_weight = 1.0
    evi_loss = torch.digamma(alpha + beta) - concept * torch.digamma(alpha) - (1 - concept) * torch.digamma(beta)
    return _masked_mean(evi_loss, mask=mask, weight=concept_weight)


def kl_loss_c(alpha, beta, concept, concept_weight=None, mask=None):
    if concept_weight is None:
        concept_weight = 1.0
    alpha_beta_mixture = torch.where(concept.bool(), beta, alpha)
    kl_term = torch.log(alpha_beta_mixture + 1e-7) + (1 - alpha_beta_mixture) / (alpha_beta_mixture + 1e-7)
    return _masked_mean(kl_term, mask=mask, weight=concept_weight)


def pairwise_relation_terms(p):
    pi = p.unsqueeze(2)
    pj = p.unsqueeze(1)

    terms = {
        "co": (pi - pj).pow(2),
        "imp": F.relu(pi - pj).pow(2),
        "exc": F.relu(pi + pj - 1.0).pow(2),
    }
    return terms


def co_occurrence_loss(p, A_co):
    terms = pairwise_relation_terms(p)
    if A_co.dim() == 2:
        A_co = A_co.unsqueeze(0)
    return weighted_mean(terms["co"], A_co)


def implication_loss(p, A_imp):
    terms = pairwise_relation_terms(p)
    if A_imp.dim() == 2:
        A_imp = A_imp.unsqueeze(0)
    return weighted_mean(terms["imp"], A_imp)


def exclusion_loss(p, A_exc):
    terms = pairwise_relation_terms(p)
    if A_exc.dim() == 2:
        A_exc = A_exc.unsqueeze(0)
    return weighted_mean(terms["exc"], A_exc)


def concept_consistency_loss(p_raw, p_refined, weight=None):
    diff = torch.abs(p_refined - p_raw)
    if weight is not None:
        diff = diff * weight
    return diff.mean()


def balanced_binary_cross_entropy(p, target, mask=None, eps=1e-8):
    bce = F.binary_cross_entropy(p, target, reduction="none")
    if mask is None:
        valid_mask = torch.ones_like(target, dtype=torch.bool)
    else:
        valid_mask = mask.bool()

    losses = []
    for class_mask in ((target >= 0.5) & valid_mask, (target < 0.5) & valid_mask):
        class_mask_f = class_mask.float()
        counts = class_mask_f.sum(dim=0)
        valid_concepts = counts > 0
        if valid_concepts.any():
            class_loss = (bce * class_mask_f).sum(dim=0) / counts.clamp_min(eps)
            losses.append(class_loss[valid_concepts].mean())

    if len(losses) == 0:
        return bce.new_zeros(())
    return sum(losses) / len(losses)


def refinement_direction_loss(p_raw, p_refined, target, mask=None, eps=1e-8):
    p_anchor = p_raw.detach()
    valid_mask = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool()
    positive_mask = (target >= 0.5) & valid_mask
    negative_mask = (target < 0.5) & valid_mask

    positive_violation = F.relu(p_anchor - p_refined)
    negative_violation = F.relu(p_refined - p_anchor)

    losses = []
    for violation, class_mask in (
        (positive_violation, positive_mask),
        (negative_violation, negative_mask),
    ):
        class_mask_f = class_mask.float()
        denom = class_mask_f.sum()
        if denom > 0:
            losses.append((violation * class_mask_f).sum() / denom.clamp_min(eps))

    if len(losses) == 0:
        return p_refined.new_zeros(())
    return sum(losses) / len(losses)


def relation_direction_loss(p_input, relation_pred, target, mass_gate, mask=None, eps=1e-8):
    p_anchor = p_input.detach()
    weight = mass_gate.detach().clamp_min(0.0)
    valid_mask = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool()
    positive_mask = (target >= 0.5) & valid_mask
    negative_mask = (target < 0.5) & valid_mask

    positive_violation = F.relu(p_anchor - relation_pred)
    negative_violation = F.relu(relation_pred - p_anchor)

    losses = []
    for violation, class_mask in (
        (positive_violation, positive_mask),
        (negative_violation, negative_mask),
    ):
        class_weight = weight * class_mask.float()
        denom = class_weight.sum()
        if denom > 0:
            losses.append((violation * class_weight).sum() / denom.clamp_min(eps))

    if len(losses) == 0:
        return relation_pred.new_zeros(())
    return sum(losses) / len(losses)


def concept_logic_loss(A_co, A_imp, A_exc):
    conflict1 = (A_co * A_exc).mean()
    conflict2 = ((A_imp + A_imp.t()) * A_exc).mean()
    bidir_imp = A_imp * A_imp.t()
    conflict3 = (bidir_imp * (1.0 - A_co)).mean()
    logic = conflict1 + conflict2 + conflict3
    return logic, conflict1, conflict2, conflict3


def concept_au_loss(
    p_raw: torch.Tensor,
    u_raw: torch.Tensor,
    c_true: torch.Tensor,
    current_epoch: int,
    total_epoch: int,
    annealing_start: float = 0.01,
    mask=None,
    eps: float = 1e-5,
):

    p_raw = p_raw.clamp(eps, 1.0 - eps)
    u_raw = u_raw.clamp(eps, 1.0 - eps)

    target = (c_true >= 0.5).float()
    pred_cls = (p_raw >= 0.5).float()
    acc_match = (pred_cls == target).float()

    # Bernoulli confidence score
    pred_score = torch.maximum(p_raw, 1.0 - p_raw)

    annealing_start = torch.tensor(
        annealing_start, dtype=p_raw.dtype, device=p_raw.device
    )
    annealing_AU = annealing_start * torch.exp(
        -torch.log(annealing_start) / float(total_epoch) * float(current_epoch)
    )

    # correct prediction -> prefer low uncertainty
    acc_uncertain = -pred_score * torch.log(1.0 - u_raw + eps)

    # incorrect prediction -> prefer high uncertainty
    inacc_certain = -(1.0 - pred_score) * torch.log(u_raw + eps)

    L_AU = (
        annealing_AU * acc_match * acc_uncertain
        + (1.0 - annealing_AU) * (1.0 - acc_match) * inacc_certain
    )

    return _masked_mean(L_AU, mask=mask)

def concept_uncertainty_error_loss(
    p_raw: torch.Tensor,
    u_raw: torch.Tensor,
    c_true: torch.Tensor,
    mask=None,
    eps: float = 1e-5,
):
    """Supervise uncertainty as a risk score for raw concept prediction error."""
    u_raw = u_raw.clamp(eps, 1.0 - eps)
    with torch.no_grad():
        target = (c_true >= 0.5).float()
        pred_cls = (p_raw >= 0.5).float()
        concept_error = (pred_cls != target).float()

        valid_mask = torch.ones_like(concept_error, dtype=torch.bool) if mask is None else mask.bool()
        valid_mask_f = valid_mask.float()
        pos = (concept_error * valid_mask_f).sum()
        neg = ((1.0 - concept_error) * valid_mask_f).sum()
        weights = valid_mask_f
        if pos > 0 and neg > 0:
            total = pos + neg
            weights = torch.where(
                concept_error.bool(),
                total / (2.0 * pos),
                total / (2.0 * neg),
            ) * valid_mask_f

    loss = F.binary_cross_entropy(u_raw, concept_error, reduction="none")
    return (loss * weights).sum() / weights.sum().clamp_min(eps)


def concept_uncertainty_ranking_loss(
    p_raw: torch.Tensor,
    u_raw: torch.Tensor,
    c_true: torch.Tensor,
    margin: float = 0.15,
):
    """Encourage wrong raw concepts to have higher uncertainty than correct ones."""
    with torch.no_grad():
        target = (c_true >= 0.5).float()
        pred_cls = (p_raw >= 0.5).float()
        concept_error = pred_cls != target

    wrong_u = u_raw[concept_error]
    correct_u = u_raw[~concept_error]
    if wrong_u.numel() == 0 or correct_u.numel() == 0:
        return torch.zeros((), device=u_raw.device, dtype=u_raw.dtype)

    separation = wrong_u.mean() - correct_u.mean()
    return F.softplus(u_raw.new_tensor(float(margin)) - separation)


def concept_uncertainty_tail_ranking_loss(
    p_raw: torch.Tensor,
    u_raw: torch.Tensor,
    c_true: torch.Tensor,
    margin: float = 0.10,
    tail_fraction: float = 0.10,
):
    """Focus uncertainty ranking on tail purity.

    Penalizes high-uncertainty correct concepts and low-uncertainty wrong concepts
    by requiring the low tail of wrong uncertainties to exceed the high tail of
    correct uncertainties by `margin`.
    """
    tail_fraction = float(tail_fraction)
    if tail_fraction <= 0.0:
        return torch.zeros((), device=u_raw.device, dtype=u_raw.dtype)
    tail_fraction = min(tail_fraction, 1.0)

    with torch.no_grad():
        target = c_true >= 0.5
        pred_cls = p_raw >= 0.5
        concept_error = pred_cls != target

    wrong_u = u_raw[concept_error].reshape(-1)
    correct_u = u_raw[~concept_error].reshape(-1)
    if wrong_u.numel() == 0 or correct_u.numel() == 0:
        return torch.zeros((), device=u_raw.device, dtype=u_raw.dtype)

    k_wrong = max(1, int(round(float(wrong_u.numel()) * tail_fraction)))
    k_correct = max(1, int(round(float(correct_u.numel()) * tail_fraction)))
    wrong_low = torch.topk(wrong_u, k=min(k_wrong, wrong_u.numel()), largest=False).values
    correct_high = torch.topk(correct_u, k=min(k_correct, correct_u.numel()), largest=True).values

    pairwise_margin = correct_high.unsqueeze(0) - wrong_low.unsqueeze(1) + float(margin)
    return F.softplus(pairwise_margin).mean()
