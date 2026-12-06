"""Initialize the three relation matrices as described in Appendix B.

For every concept pair, the implementation compares empirical contingency
cell frequencies with their independence expectations, uses Wilson upper
bounds to avoid overconfident sparse relations, and applies the expected
support factor before constructing co-occurrence, implication, and exclusion
strengths.
"""

from __future__ import annotations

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
    Estimate the 2x2 contingency table and independence expectations used by
    sparse-robust relation initialization.
    """
    c = _to_float_binary(c_all)
    N, C = c.shape
    dtype = c.dtype
    device = c.device

    cnt1 = c.sum(dim=0)                 # [C]
    cnt0 = float(N) - cnt1              # [C]
    cnt11 = c.t() @ c                   # [C, C]
    cnt10 = cnt1.view(C, 1) - cnt11     # i=1, j=0
    cnt01 = cnt1.view(1, C) - cnt11     # i=0, j=1
    cnt00 = float(N) - cnt11 - cnt10 - cnt01

    N_pair = torch.full((C, C), float(N), device=device, dtype=dtype)
    pi = cnt1.view(C, 1) / float(N)
    pj = cnt1.view(1, C) / float(N)
    p11 = cnt11 / float(N)
    p10 = cnt10 / float(N)
    p01 = cnt01 / float(N)
    p00 = cnt00 / float(N)

    e11 = pi * pj
    e10 = pi * (1.0 - pj)
    e01 = (1.0 - pi) * pj
    lower11 = (pi + pj - 1.0).clamp_min(0.0)
    lower10 = (pi - pj).clamp_min(0.0)
    lower01 = (pj - pi).clamp_min(0.0)

    P1 = (cnt1 + laplace) / (float(N) + 2.0 * laplace)
    Pj_given_i = (cnt11 + laplace) / (cnt1.view(C, 1) + 2.0 * laplace)
    Pnotj_given_i = (cnt10 + laplace) / (cnt1.view(C, 1) + 2.0 * laplace)
    Pi_given_j = Pj_given_i.t()
    Pnoti_given_j = Pnotj_given_i.t()

    valid_support = ((cnt1.view(C, 1) >= 1) & (cnt1.view(1, C) >= 1)).float()

    return {
        "N": N,
        "N_pair": N_pair,
        "C": C,
        "cnt1": cnt1,
        "cnt0": cnt0,
        "cnt11": cnt11,
        "cnt10": cnt10,
        "cnt01": cnt01,
        "cnt00": cnt00,
        "P1": P1,
        "p_i": pi.expand(C, C),
        "p_j": pj.expand(C, C),
        "p11": p11,
        "p10": p10,
        "p01": p01,
        "p00": p00,
        "e11": e11,
        "e10": e10,
        "e01": e01,
        "lower11": lower11,
        "lower10": lower10,
        "lower01": lower01,
        "Pj_given_i": Pj_given_i,
        "Pnotj_given_i": Pnotj_given_i,
        "Pi_given_j": Pi_given_j,
        "Pnoti_given_j": Pnoti_given_j,
        "valid_support": valid_support,
    }


def wilson_upper_count(k: torch.Tensor, n: torch.Tensor, z: float = 1.96, eps: float = 1e-6) -> torch.Tensor:
    n_safe = n.clamp_min(eps)
    phat = k / n_safe
    z2 = float(z) ** 2
    denom = 1.0 + z2 / n_safe
    center = phat + z2 / (2.0 * n_safe)
    radius = float(z) * torch.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n_safe)) / n_safe)
    upper = (center + radius) / denom
    return torch.where(n > 0.0, upper, torch.ones_like(upper)).clamp(0.0, 1.0)


def _normalized_reduction(
    x: torch.Tensor,
    expected: torch.Tensor,
    lower: torch.Tensor,
    eps: float,
    observed_count: torch.Tensor | None = None,
    n_pair: torch.Tensor | None = None,
    wilson_z: float = 1.96,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Normalize by the independence expectation itself. Wilson upper bounds
    # make sparse, noisy cells conservative instead of treating zero counts as
    # certain zero rates.
    del lower
    if observed_count is None or n_pair is None:
        upper = x
    else:
        upper = wilson_upper_count(observed_count, n_pair, z=wilson_z, eps=eps)
    reduction = ((expected - upper) / expected.clamp_min(eps)).clamp(0.0, 1.0)
    return reduction, upper


def _expected_reliability(expected: torch.Tensor, n_pair: torch.Tensor, min_support_count: int, eps: float) -> torch.Tensor:
    expected_count = (n_pair * expected).clamp_min(0.0)
    return expected_count / (expected_count + float(min_support_count) + eps)


@torch.no_grad()
def build_A_init_from_scores(
    stats: dict,
    min_support_count: int = 5,
    wilson_z: float = 1.96,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build relation-strength matrices from deviations from the independence
    expectation of the 2x2 table:
      - co: both implication-violation cells p10 and p01 are below expectation
      - imp: p10 is below expectation more than the reverse p01
      - exc: joint-positive cell p11 is below expectation
    """
    C = int(stats["C"])
    p11 = stats["p11"]
    p10 = stats["p10"]
    p01 = stats["p01"]
    cnt11 = stats["cnt11"]
    cnt10 = stats["cnt10"]
    cnt01 = stats["cnt01"]
    e11 = stats["e11"]
    e10 = stats["e10"]
    e01 = stats["e01"]
    lower11 = stats["lower11"]
    lower10 = stats["lower10"]
    lower01 = stats["lower01"]
    n_pair = stats.get("N_pair")
    if n_pair is None:
        n_pair = torch.full_like(p11, float(stats["N"]))

    device = p11.device
    dtype = p11.dtype
    eye = torch.eye(C, device=device, dtype=dtype)
    off_diag = 1.0 - eye

    r10, r10_upper = _normalized_reduction(
        p10, e10, lower10, eps, observed_count=cnt10, n_pair=n_pair, wilson_z=wilson_z
    )
    r01, r01_upper = _normalized_reduction(
        p01, e01, lower01, eps, observed_count=cnt01, n_pair=n_pair, wilson_z=wilson_z
    )
    r11_down, r11_upper = _normalized_reduction(
        p11, e11, lower11, eps, observed_count=cnt11, n_pair=n_pair, wilson_z=wilson_z
    )

    rel10 = _expected_reliability(e10, n_pair, min_support_count, eps)
    rel01 = _expected_reliability(e01, n_pair, min_support_count, eps)
    rel11 = _expected_reliability(e11, n_pair, min_support_count, eps)

    A_co = (r10 * r01).clamp_min(0.0).sqrt() * (rel10 * rel01).clamp_min(0.0).sqrt()
    A_imp = (r10 - r01).clamp_min(0.0) * rel10
    A_exc = r11_down * rel11

    A_co = 0.5 * (A_co + A_co.t())
    A_exc = 0.5 * (A_exc + A_exc.t())

    A_co = (A_co * off_diag).clamp(0.0, 1.0)
    A_imp = (A_imp * off_diag).clamp(0.0, 1.0)
    A_exc = (A_exc * off_diag).clamp(0.0, 1.0)

    stats["r10_below_independence"] = r10
    stats["r01_below_independence"] = r01
    stats["r11_below_independence"] = r11_down
    stats["r10_wilson_upper"] = r10_upper
    stats["r01_wilson_upper"] = r01_upper
    stats["r11_wilson_upper"] = r11_upper
    stats["wilson_z"] = float(wilson_z)
    stats["rel_e10"] = rel10
    stats["rel_e01"] = rel01
    stats["rel_e11"] = rel11
    return A_co, A_imp, A_exc


@torch.no_grad()
def init_gnn_A_from_loader(
    concept_gnn,
    train_loader,
    device: str = "cpu",
    max_batches: int | None = None,
    laplace: float = 1.0,
    min_support_count: int = 5,
    wilson_z: float = 1.96,
    eps: float = 1e-6,
    save_path: str | None = None,
):
    c_all = collect_concepts_from_loader(train_loader, device=device, max_batches=max_batches)
    stats = estimate_relation_scores(c_all, laplace=laplace)
    A_co, A_imp, A_exc = build_A_init_from_scores(
        stats,
        min_support_count=min_support_count,
        wilson_z=wilson_z,
        eps=eps,
    )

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
