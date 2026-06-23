"""
Stochastic Concept Bottleneck Model baseline adapted from the official SCBM
implementation: https://github.com/mvandenhi/SCBM

The core model follows the official PyTorch structure:
  image -> encoder -> concept-logit mean + Cholesky covariance
  -> MultivariateNormal samples -> sigmoid concept probabilities
  -> task head averaged over Monte Carlo samples.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import MultivariateNormal, RelaxedBernoulli

from utils import get_backbones
from comparison_experiments.models.cbm import BaseComparisonCBM, TaskHead


class SCBM(BaseComparisonCBM):
    method_name = "scbm"
    supports_uncertainty = True

    def __init__(
        self,
        cfgs,
        *,
        cov_type="amortized",
        num_monte_carlo=100,
        concept_learning="hard",
        straight_through=True,
        head_hidden_dim=None,
        reg_precision=None,
        reg_weight=1.0,
        total_epochs=300,
    ):
        super().__init__()
        if cov_type not in {"amortized", "global"}:
            raise ValueError(f"Unsupported SCBM cov_type={cov_type!r}; use amortized or global.")
        if concept_learning not in {"hard", "soft"}:
            raise ValueError(f"Unsupported SCBM concept_learning={concept_learning!r}; use hard or soft.")
        self.n_concepts = int(cfgs.data.n_concepts)
        self.n_classes = int(cfgs.data.n_classes)
        # Official SCBM uses a single Bernoulli logit when the task is binary,
        # and K logits for multiclass tasks. The public methods below expose
        # two-class logits for binary datasets so the local metrics/evals stay
        # compatible without changing the internal SCBM objective.
        self.pred_dim = 1 if self.n_classes == 2 else self.n_classes
        self.cov_type = cov_type
        self.num_monte_carlo = int(num_monte_carlo)
        self.concept_learning = concept_learning
        self.straight_through = bool(straight_through)
        self.reg_precision = reg_precision
        self.reg_weight = float(reg_weight)
        self.init_temp = 1.0
        self.final_temp = 0.5
        total_epochs = max(1, int(total_epochs))
        self.temp_decay_rate = (math.log(self.final_temp) - math.log(self.init_temp)) / float(total_epochs)

        self.encoder, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )
        self.mu_concepts = nn.Linear(n_features, self.n_concepts, bias=True)
        tril_dim = self.n_concepts * (self.n_concepts + 1) // 2
        if cov_type == "global":
            self.sigma_concepts = nn.Parameter(torch.zeros(tril_dim))
        else:
            self.sigma_concepts = nn.Linear(n_features, tril_dim, bias=True)
            self.sigma_concepts.weight.data.mul_(0.01)

        self.task_head = TaskHead(self.n_concepts, self.pred_dim, head_hidden_dim)
        self.register_buffer("concept_loss_weights", torch.ones(self.n_concepts))
        self.register_buffer("_tril_rows", torch.tril_indices(self.n_concepts, self.n_concepts, 0)[0])
        self.register_buffer("_tril_cols", torch.tril_indices(self.n_concepts, self.n_concepts, 0)[1])

    def set_concept_loss_weights(self, weights):
        weights = torch.as_tensor(weights, dtype=self.concept_loss_weights.dtype, device=self.concept_loss_weights.device)
        if weights.shape != self.concept_loss_weights.shape:
            raise ValueError(f"Expected concept weights with shape {tuple(self.concept_loss_weights.shape)}, got {tuple(weights.shape)}")
        self.concept_loss_weights.copy_(weights)

    def compute_temperature(self, epoch):
        return max(self.init_temp * math.exp(self.temp_decay_rate * float(epoch)), self.final_temp)

    def _make_tril_cov(self, sigma_flat):
        if self.cov_type == "global":
            sigma_flat = self.sigma_concepts.unsqueeze(0).expand(sigma_flat.shape[0], -1)
        batch = sigma_flat.shape[0]
        tril = torch.zeros(batch, self.n_concepts, self.n_concepts, device=sigma_flat.device, dtype=sigma_flat.dtype)
        rows, cols = self._tril_rows.to(sigma_flat.device), self._tril_cols.to(sigma_flat.device)
        tril[:, rows, cols] = sigma_flat
        diag_mask = rows == cols
        tril[:, range(self.n_concepts), range(self.n_concepts)] = F.softplus(sigma_flat[:, diag_mask]) + 1e-6
        return tril

    def _sample_concepts(self, mu, tril_cov, epoch=0, validation=False, c_true=None):
        dist = MultivariateNormal(mu, scale_tril=tril_cov)
        c_mcmc_logits = dist.rsample([self.num_monte_carlo]).movedim(0, -1)
        c_mcmc_prob = torch.sigmoid(c_mcmc_logits)
        if validation:
            c_mcmc = torch.bernoulli(c_mcmc_prob)
        else:
            temp = self.compute_temperature(epoch)
            relaxed = RelaxedBernoulli(temperature=temp, probs=c_mcmc_prob).rsample()
            if self.straight_through:
                hard = (relaxed > 0.5).float()
                c_mcmc = hard - relaxed.detach() + relaxed
            else:
                c_mcmc = relaxed
        return c_mcmc_prob, c_mcmc_logits, c_mcmc

    def compute_y_pred_logits(self, c_mcmc_probs, c_mcmc_logits):
        # Official SCBM implementation: hard concepts use Bernoulli samples,
        # soft concepts use sampled logits. Binary tasks average Bernoulli
        # probabilities and convert back to one logit; multiclass tasks average
        # softmax probabilities in log-space.
        x = c_mcmc_probs if self.concept_learning == "hard" else c_mcmc_logits
        bsz, n_concepts, n_mc = x.shape
        x_flat = x.permute(0, 2, 1).reshape(bsz * n_mc, n_concepts)
        y_flat = self.task_head(x_flat)
        if self.pred_dim == 1:
            y_probs = torch.sigmoid(y_flat).view(bsz, n_mc, 1).mean(dim=1)
            return torch.logit(y_probs, eps=1e-6)
        y_log_probs = F.log_softmax(y_flat, dim=-1).view(bsz, n_mc, self.pred_dim)
        return torch.logsumexp(y_log_probs, dim=1) - math.log(n_mc)

    def _compat_task_logits(self, y_logits_raw):
        if self.pred_dim != 1:
            return y_logits_raw
        half = 0.5 * y_logits_raw
        return torch.cat([-half, half], dim=1)

    def forward(self, x, c_true=None, epoch=0, validation=False, **kwargs):
        feat = self.encoder(x)
        c_mu = self.mu_concepts(feat)
        if self.cov_type == "global":
            sigma_flat = self.sigma_concepts.unsqueeze(0).expand(x.shape[0], -1)
        else:
            sigma_flat = self.sigma_concepts(feat)
        tril_cov = self._make_tril_cov(sigma_flat)
        c_mcmc_prob, c_mcmc_logits, c_mcmc = self._sample_concepts(c_mu, tril_cov, epoch=epoch, validation=validation, c_true=c_true)
        y_logits_raw = self.compute_y_pred_logits(c_mcmc, c_mcmc_logits)
        c_prob = c_mcmc_prob.mean(dim=-1)
        cov = tril_cov @ tril_cov.transpose(1, 2)
        return {
            "c_mu": c_mu,
            "c_logits": c_mu,
            "c_prob": c_prob,
            "c_mcmc_prob": c_mcmc_prob,
            "c_mcmc_logits": c_mcmc_logits,
            "tril_cov": tril_cov,
            "cov": cov,
            "y_logits_raw": y_logits_raw,
            "y_logits": self._compat_task_logits(y_logits_raw),
            "uncertainty": (4.0 * c_prob * (1.0 - c_prob)).clamp(0.0, 1.0),
        }

    def concept_loss(self, out, c_true, **kwargs):
        c_true_expanded = c_true.float().unsqueeze(-1).expand_as(out["c_mcmc_prob"])
        bce = F.binary_cross_entropy(out["c_mcmc_prob"], c_true_expanded, reduction="none")
        if not torch.allclose(self.concept_loss_weights, torch.ones_like(self.concept_loss_weights)):
            bce = bce * self.concept_loss_weights.view(1, -1, 1)
        intermediate = -torch.sum(bce, dim=1)
        mcmc_loss = -torch.logsumexp(intermediate, dim=1)
        return torch.mean(mcmc_loss) + math.log(self.num_monte_carlo)

    def task_loss(self, out, y_true, **kwargs):
        if self.pred_dim == 1:
            return F.binary_cross_entropy_with_logits(out["y_logits_raw"].squeeze(1), y_true.float())
        return F.cross_entropy(out["y_logits_raw"], y_true.long())

    def precision_loss(self, out):
        if self.reg_precision != "l1":
            return out["c_prob"].new_tensor(0.0)
        inv_tril = torch.inverse(out["tril_cov"])
        precision = inv_tril.transpose(1, 2) @ inv_tril
        off_diag = precision.abs().sum(dim=(1, 2)) - precision.diagonal(dim1=1, dim2=2).abs().sum(dim=1)
        if self.n_concepts > 1:
            off_diag = off_diag / (self.n_concepts * (self.n_concepts - 1))
        return self.reg_weight * off_diag.mean()

    def extra_loss(self, out, c_true=None, y_true=None, epoch=0, max_epochs=1, **kwargs):
        return self.precision_loss(out)

    def task_outputs_from_concepts(self, c_prob, x=None, out=None):
        raw = self.task_head(c_prob)
        return {"y_logits_raw": raw, "y_logits": self._compat_task_logits(raw)}

    def task_logits_from_concepts(self, c_prob, x=None, out=None):
        return self.task_outputs_from_concepts(c_prob, x=x, out=out)["y_logits"]

    def intervene(self, c_mcmc_probs, c_mcmc_logits):
        # Official SCBM intervention head evaluation over MCMC samples.
        y_pred_probs = 0
        c_hard = torch.bernoulli(c_mcmc_probs)
        for i in range(self.num_monte_carlo):
            c_i = c_mcmc_logits[:, :, i] if self.concept_learning == "soft" else c_hard[:, :, i]
            y_i = self.task_head(c_i)
            if self.pred_dim == 1:
                y_pred_probs = y_pred_probs + torch.sigmoid(y_i)
            else:
                y_pred_probs = y_pred_probs + torch.softmax(y_i, dim=1)
        y_pred_probs = y_pred_probs / self.num_monte_carlo
        if self.pred_dim == 1:
            return self._compat_task_logits(torch.logit(y_pred_probs, eps=1e-6))
        return torch.log(y_pred_probs + 1e-6)

    def conditional_intervene(self, out, c_true, mask, percentile_low=0.05, percentile_high=0.95):
        # Official SCBM simple percentile intervention: clamp intervened concept
        # logits, then condition the Gaussian over the remaining concepts.
        c_mu, c_cov = out["c_mu"], out["cov"]
        c_true = c_true.float()
        mask = mask.bool()
        if mask.sum() == 0:
            return out["c_prob"], out["y_logits"]
        probs = torch.where(c_true > 0.5, torch.full_like(c_true, percentile_high), torch.full_like(c_true, percentile_low))
        interv_logits = torch.logit(probs.clamp(1e-6, 1.0 - 1e-6))
        samples = []
        for i in range(c_mu.shape[0]):
            obs = torch.where(mask[i])[0]
            free = torch.where(~mask[i])[0]
            sample_logits = torch.empty(self.n_concepts, self.num_monte_carlo, device=c_mu.device, dtype=c_mu.dtype)
            sample_logits[obs] = interv_logits[i, obs].unsqueeze(-1).expand(-1, self.num_monte_carlo)
            if len(free) > 0:
                mu_o, mu_f = c_mu[i, obs], c_mu[i, free]
                cov_oo = c_cov[i][obs][:, obs] + 1e-5 * torch.eye(len(obs), device=c_mu.device, dtype=c_mu.dtype)
                cov_fo = c_cov[i][free][:, obs]
                cov_of = c_cov[i][obs][:, free]
                cov_ff = c_cov[i][free][:, free]
                gain = cov_fo @ torch.inverse(cov_oo)
                cond_mu = mu_f + gain @ (interv_logits[i, obs] - mu_o)
                cond_cov = cov_ff - gain @ cov_of
                cond_cov = (cond_cov + cond_cov.T) / 2 + 1e-5 * torch.eye(len(free), device=c_mu.device, dtype=c_mu.dtype)
                dist = MultivariateNormal(cond_mu, covariance_matrix=cond_cov)
                sample_logits[free] = dist.rsample([self.num_monte_carlo]).T
            samples.append(sample_logits)
        mcmc_logits = torch.stack(samples, dim=0)
        mcmc_probs = torch.sigmoid(mcmc_logits)
        mcmc_probs = torch.where(mask.unsqueeze(-1), c_true.unsqueeze(-1).expand_as(mcmc_probs), mcmc_probs)
        y_logits_raw = self.compute_y_pred_logits(mcmc_probs, mcmc_logits)
        return mcmc_probs.mean(dim=-1), self._compat_task_logits(y_logits_raw)
