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




class ConceptEmbeddingModel(BaseComparisonCBM):
    """Dataset/backbone-adapted port of the official CEM model structure."""

    method_name = "cem"

    def __init__(self, cfgs, emb_dim=16, hidden_dim=None, shared_prob_gen=True, embedding_activation="leakyrelu"):
        super().__init__()
        self.n_concepts = int(cfgs.data.n_concepts)
        self.emb_dim = int(emb_dim)
        self.shared_prob_gen = bool(shared_prob_gen)
        self.embedding_activation = embedding_activation
        self.encoder, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )
        def _embedding_activation():
            if self.embedding_activation is None or str(self.embedding_activation).lower() == "none":
                return []
            if self.embedding_activation == "sigmoid":
                return [nn.Sigmoid()]
            if self.embedding_activation == "relu":
                return [nn.ReLU()]
            if self.embedding_activation == "leakyrelu":
                return [nn.LeakyReLU()]
            raise ValueError(f"Unsupported CEM embedding activation: {self.embedding_activation}")

        self.concept_context_generators = nn.ModuleList([
            nn.Sequential(nn.Linear(n_features, 2 * self.emb_dim), *_embedding_activation())
            for _ in range(self.n_concepts)
        ])
        n_prob_gens = 1 if self.shared_prob_gen else self.n_concepts
        self.concept_prob_generators = nn.ModuleList([
            nn.Linear(2 * self.emb_dim, 1) for _ in range(n_prob_gens)
        ])
        task_hidden = hidden_dim if hidden_dim is not None else None
        units = [self.n_concepts * self.emb_dim] + ([] if task_hidden is None else [task_hidden]) + [cfgs.data.n_classes]
        layers = []
        for i in range(1, len(units)):
            layers.append(nn.Linear(units[i - 1], units[i]))
            if i != len(units) - 1:
                layers.append(nn.LeakyReLU())
        self.c2y_model = nn.Sequential(*layers)
        self.task_net = self.c2y_model  # backward-compatible name
        self.task_head = TaskHead(self.n_concepts, cfgs.data.n_classes, hidden_dim)
        self.register_buffer("concept_loss_weights", torch.ones(self.n_concepts))

    def _generate_concept_embeddings(self, feat):
        contexts, probs = [], []
        for i, context_gen in enumerate(self.concept_context_generators):
            context = context_gen(feat)
            prob_gen = self.concept_prob_generators[0] if self.shared_prob_gen else self.concept_prob_generators[i]
            contexts.append(context.unsqueeze(1))
            probs.append(torch.sigmoid(prob_gen(context)))
        contexts = torch.cat(contexts, dim=1)
        c_prob = torch.cat(probs, dim=1)
        pos = contexts[:, :, :self.emb_dim]
        neg = contexts[:, :, self.emb_dim:]
        return c_prob, pos, neg

    def _concept_embedding(self, pos, neg, c_prob):
        return (pos * c_prob.unsqueeze(-1) + neg * (1.0 - c_prob.unsqueeze(-1))).flatten(1)

    def forward(self, x, c_true=None, intervention_prob=0.0, **kwargs):
        feat = self.encoder(x)
        c_prob, pos, neg = self._generate_concept_embeddings(feat)
        c_for_task = c_prob
        if self.training and c_true is not None and intervention_prob > 0:
            # Official CEM samples one concept-level intervention mask per batch
            # and tiles it across samples.
            mask = torch.bernoulli(
                torch.full((self.n_concepts,), float(intervention_prob), device=c_prob.device, dtype=c_prob.dtype)
            ).unsqueeze(0).expand_as(c_prob)
            c_for_task = mask * c_true.float() + (1.0 - mask) * c_prob
        c_emb = self._concept_embedding(pos, neg, c_for_task)
        y_logits = self.c2y_model(c_emb)
        return {
            "feat": feat,
            "pos_embeddings": pos,
            "neg_embeddings": neg,
            "c_prob": c_prob,
            "c_logits": torch.logit(c_prob.clamp(1e-6, 1 - 1e-6)),
            "c_for_task": c_for_task,
            "c_emb": c_emb,
            "y_logits": y_logits,
            "uncertainty": None,
        }

    def set_concept_loss_weights(self, weights):
        weights = torch.as_tensor(weights, dtype=self.concept_loss_weights.dtype, device=self.concept_loss_weights.device)
        if weights.shape != self.concept_loss_weights.shape:
            raise ValueError(f"Expected concept weights with shape {tuple(self.concept_loss_weights.shape)}, got {tuple(weights.shape)}")
        self.concept_loss_weights.copy_(weights)

    def concept_loss(self, out, c_true, **kwargs):
        raw = F.binary_cross_entropy(out["c_prob"], c_true.float(), reduction="none")
        return (raw * self.concept_loss_weights.unsqueeze(0)).mean()

    def task_outputs_from_concepts(self, c_prob, x=None, out=None):
        if out is None:
            if x is None:
                y_logits = self.task_head(c_prob)
                return {"y_logits": y_logits}
            out = self.forward(x)
        c_emb = self._concept_embedding(out["pos_embeddings"], out["neg_embeddings"], c_prob)
        return {"y_logits": self.c2y_model(c_emb), "c_emb": c_emb}

