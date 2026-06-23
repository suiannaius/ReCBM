import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import get_backbones

class TaskHead(nn.Module):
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

    def forward(self, c_prob):
        return self.net(c_prob)


class BaseComparisonCBM(nn.Module):
    method_name = "base"

    supports_uncertainty = False

    def forward(self, x, c_true=None, **kwargs):
        raise NotImplementedError

    def concept_loss(self, out, c_true, **kwargs):
        mask = kwargs.get("concept_mask", None)
        loss = F.binary_cross_entropy(out["c_prob"], c_true.float(), reduction="none")
        if mask is None:
            return loss.mean()
        mask = mask.to(device=loss.device, dtype=loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1e-8)

    def task_loss(self, out, y_true, **kwargs):
        return F.cross_entropy(out["y_logits"], y_true)

    def extra_loss(self, out, c_true=None, y_true=None, epoch=0, max_epochs=1, **kwargs):
        return out["c_prob"].new_tensor(0.0)

    def task_outputs_from_concepts(self, c_prob, x=None, out=None):
        y_logits = self.task_head(c_prob)
        return {"y_logits": y_logits}

    def task_logits_from_concepts(self, c_prob, x=None, out=None):
        return self.task_outputs_from_concepts(c_prob, x=x, out=out)["y_logits"]




class StandardCBM(BaseComparisonCBM):
    method_name = "cbm"

    def __init__(self, cfgs, hidden_dim=None, use_relu=False, use_sigmoid=False):
        super().__init__()
        if use_relu and use_sigmoid:
            raise ValueError("Official joint CBM permits at most one of use_relu/use_sigmoid.")
        self.encoder, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )
        self.concept_head = nn.Linear(n_features, cfgs.data.n_concepts)
        self.task_head = TaskHead(cfgs.data.n_concepts, cfgs.data.n_classes, hidden_dim)
        self.register_buffer("concept_loss_weights", torch.ones(cfgs.data.n_concepts))
        # Match ConceptBottleneck's End2EndModel.forward_stage2: raw concept
        # logits are the default c->y inputs; ReLU/Sigmoid are opt-in variants.
        self.use_relu = bool(use_relu)
        self.use_sigmoid = bool(use_sigmoid)

    def _task_input_from_logits(self, c_logits):
        if self.use_relu:
            return F.relu(c_logits)
        if self.use_sigmoid:
            return torch.sigmoid(c_logits)
        return c_logits

    def _task_input_from_prob(self, c_prob):
        if self.use_sigmoid:
            return c_prob
        c_logits = torch.logit(c_prob.clamp(1e-6, 1.0 - 1e-6))
        return self._task_input_from_logits(c_logits)

    def forward(self, x, c_true=None, **kwargs):
        feat = self.encoder(x)
        c_logits = self.concept_head(feat)
        c_prob = torch.sigmoid(c_logits)
        c_for_task = self._task_input_from_logits(c_logits)
        y_logits = self.task_head(c_for_task)
        return {
            "c_logits": c_logits,
            "c_prob": c_prob,
            "c_for_task": c_for_task,
            "y_logits": y_logits,
            "uncertainty": None,
        }

    def set_concept_loss_weights(self, weights):
        weights = torch.as_tensor(weights, dtype=self.concept_loss_weights.dtype, device=self.concept_loss_weights.device)
        if weights.shape != self.concept_loss_weights.shape:
            raise ValueError(f"Expected concept weights with shape {tuple(self.concept_loss_weights.shape)}, got {tuple(weights.shape)}")
        self.concept_loss_weights.copy_(weights)

    def concept_loss(self, out, c_true, **kwargs):
        raw = F.binary_cross_entropy_with_logits(out["c_logits"], c_true.float(), reduction="none")
        mask = kwargs.get("concept_mask", None)
        if mask is None:
            per_concept = raw.mean(dim=0)
        else:
            mask = mask.to(device=raw.device, dtype=raw.dtype)
            per_concept = (raw * mask).sum(dim=0) / mask.sum(dim=0).clamp_min(1e-8)
        valid = torch.ones_like(per_concept, dtype=torch.bool) if mask is None else mask.sum(dim=0) > 0
        weighted = per_concept * self.concept_loss_weights
        return weighted[valid].mean() if valid.any() else raw.new_zeros(())

    def task_outputs_from_concepts(self, c_prob, x=None, out=None):
        return {"y_logits": self.task_head(self._task_input_from_prob(c_prob))}

