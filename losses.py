
import torch
import torch.nn.functional as F


def weighted_mean(x, w, eps=1e-8):
    num = (x * w).sum(dim=(-2, -1))          # [B]
    den = w.sum(dim=(-2, -1)) + eps          # [1] or [B]
    per_sample = num / den
    return per_sample.mean()


def loss_concept(alpha, beta, concept, concept_weight=None):
    if concept_weight is None:
        concept_weight = 1.0
    evi_loss = torch.digamma(alpha + beta) - concept * torch.digamma(alpha) - (1 - concept) * torch.digamma(beta)
    evi_loss = torch.mean(concept_weight * evi_loss)
    return evi_loss


def kl_loss_c(alpha, beta, concept, concept_weight=None):
    if concept_weight is None:
        concept_weight = 1.0
    alpha_beta_mixture = torch.where(concept.bool(), beta, alpha)
    kl_term = torch.log(alpha_beta_mixture + 1e-7) + (1 - alpha_beta_mixture) / (alpha_beta_mixture + 1e-7)
    kl_loss = torch.mean(concept_weight * kl_term)
    return kl_loss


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

    return L_AU.mean()
