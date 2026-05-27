
import torch


def _to_float_binary(c: torch.Tensor) -> torch.Tensor:
    if c.dtype == torch.bool:
        c = c.float()
    else:
        c = (c.float() > 0.5).float()
    return c


def logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


@torch.no_grad()
def collect_concepts_from_loader(loader, device: str = "cpu", max_batches: int | None = None) -> torch.Tensor:
    cs = []
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if not (isinstance(batch, (list, tuple)) and len(batch) >= 3):
            raise ValueError("Dataloader batch must be (x, y, c), with concept tensor at index 2.")
        c = _to_float_binary(batch[2]).to(device)
        cs.append(c)
    if len(cs) == 0:
        raise ValueError("No concepts collected from loader.")
    return torch.cat(cs, dim=0)


@torch.no_grad()
def estimate_relation_scores(c_all: torch.Tensor, laplace: float = 1.0) -> dict:
    """
    Estimate conditional probabilities needed by the logic-oriented relation definitions.
    """
    c = _to_float_binary(c_all)
    N, C = c.shape

    cnt1 = c.sum(dim=0)               # [C]
    cnt11 = c.t() @ c                 # [C, C]
    cnt10 = cnt1.view(C, 1) - cnt11   # i=1, j=0
    cnt01 = cnt1.view(1, C) - cnt11   # i=0, j=1

    P1 = (cnt1 + laplace) / (N + 2.0 * laplace)

    Pj_given_i = (cnt11 + laplace) / (cnt1.view(C, 1) + 2.0 * laplace)
    Pnotj_given_i = (cnt10 + laplace) / (cnt1.view(C, 1) + 2.0 * laplace)

    Pi_given_j = Pj_given_i.t()
    Pnoti_given_j = Pnotj_given_i.t()

    valid_support = ((cnt1.view(C, 1) >= 1) & (cnt1.view(1, C) >= 1)).float()

    return {
        "N": N,
        "C": C,
        "cnt1": cnt1,
        "P1": P1,
        "Pj_given_i": Pj_given_i,
        "Pnotj_given_i": Pnotj_given_i,
        "Pi_given_j": Pi_given_j,
        "Pnoti_given_j": Pnoti_given_j,
        "valid_support": valid_support,
    }


@torch.no_grad()
def build_A_init_from_scores(
    stats: dict,
    min_support_count: int = 5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build continuous relation-strength matrices in [0,1] with semantics aligned to:
      - coexistence: bidirectional implication
      - implication: forward implication, but not reverse implication
      - exclusion: bidirectional mutual exclusion

    These are continuous strengths, not hard 0/1 logic matrices.
    """
    C = stats["C"]
    cnt1 = stats["cnt1"]
    Pj_given_i = stats["Pj_given_i"]       # P(cj=1 | ci=1)
    Pi_given_j = stats["Pi_given_j"]       # P(ci=1 | cj=1)
    Pnotj_given_i = stats["Pnotj_given_i"] # P(cj=0 | ci=1)
    Pnoti_given_j = stats["Pnoti_given_j"] # P(ci=0 | cj=1)

    device = Pj_given_i.device
    dtype = Pj_given_i.dtype
    eye = torch.eye(C, device=device, dtype=dtype)

    support_mask = ((cnt1.view(C, 1) >= min_support_count) & (cnt1.view(1, C) >= min_support_count)).float()

    # coexistence = both directions imply each other
    A_co = Pj_given_i * Pi_given_j

    # implication = forward strong, reverse weak
    A_imp = Pj_given_i * (1.0 - Pi_given_j)

    # exclusion = both directions mutually exclude
    A_exc = torch.minimum(Pnotj_given_i, Pnoti_given_j)

    A_co = A_co * support_mask
    A_imp = A_imp * support_mask
    A_exc = A_exc * support_mask

    A_co = A_co * (1.0 - eye)
    A_imp = A_imp * (1.0 - eye)
    A_exc = A_exc * (1.0 - eye)

    A_co = A_co.clamp(0.0, 1.0)
    A_imp = A_imp.clamp(0.0, 1.0)
    A_exc = A_exc.clamp(0.0, 1.0)
    return A_co, A_imp, A_exc


@torch.no_grad()
def init_gnn_A_from_loader(
    concept_gnn,
    train_loader,
    device: str = "cpu",
    max_batches: int | None = None,
    laplace: float = 1.0,
    min_support_count: int = 5,
    eps: float = 1e-6,
    save_path: str | None = None,
):
    c_all = collect_concepts_from_loader(train_loader, device=device, max_batches=max_batches)
    stats = estimate_relation_scores(c_all, laplace=laplace)
    A_co, A_imp, A_exc = build_A_init_from_scores(stats, min_support_count=min_support_count, eps=eps)

    A_co_raw = logit(A_co, eps=eps)
    A_imp_raw = logit(A_imp, eps=eps)
    A_exc_raw = logit(A_exc, eps=eps)

    concept_gnn.A_co_raw.copy_(A_co_raw.to(concept_gnn.A_co_raw.device))
    concept_gnn.A_imp_raw.copy_(A_imp_raw.to(concept_gnn.A_imp_raw.device))
    concept_gnn.A_exc_raw.copy_(A_exc_raw.to(concept_gnn.A_exc_raw.device))

    out = {
        "A_co_init": A_co.detach().cpu(),
        "A_imp_init": A_imp.detach().cpu(),
        "A_exc_init": A_exc.detach().cpu(),
        "A_co_raw_init": A_co_raw.detach().cpu(),
        "A_imp_raw_init": A_imp_raw.detach().cpu(),
        "A_exc_raw_init": A_exc_raw.detach().cpu(),
        "stats": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in stats.items()},
    }
    if save_path is not None:
        torch.save(out, save_path)
    return out
