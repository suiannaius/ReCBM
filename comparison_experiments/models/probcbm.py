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




class MultiHeadSelfAttention(nn.Module):
    def __init__(self, n_head, d_in, d_hidden):
        super().__init__()
        self.n_head = int(n_head)
        self.w_1 = nn.Linear(d_in, d_hidden, bias=False)
        self.w_2 = nn.Linear(d_hidden, n_head, bias=False)
        nn.init.xavier_uniform_(self.w_1.weight)
        nn.init.xavier_uniform_(self.w_2.weight)

    def forward(self, x, mask=None):
        attn = self.w_2(torch.tanh(self.w_1(x)))
        if mask is not None:
            mask = mask.repeat(self.n_head, 1, 1).permute(1, 2, 0)
            attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=1)
        output = torch.bmm(attn.transpose(1, 2), x)
        if output.shape[1] == 1:
            output = output.squeeze(1)
        return output, attn


class PIENet(nn.Module):
    def __init__(self, n_embeds, d_in, d_out, d_h, dropout=0.0):
        super().__init__()
        self.num_embeds = int(n_embeds)
        self.f_fc = nn.Linear(d_in, d_out)
        self.attention = MultiHeadSelfAttention(n_embeds, d_in, d_h)
        self.fc = nn.Linear(d_in, d_out)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_out)
        nn.init.xavier_uniform_(self.f_fc.weight)
        nn.init.constant_(self.f_fc.bias, 0.0)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, out, x, pad_mask=None):
        residual, attn = self.attention(x, pad_mask)
        residual = self.dropout(torch.sigmoid(self.fc(residual)))
        out = self.f_fc(out)
        if self.num_embeds > 1:
            out = out.unsqueeze(1).repeat(1, self.num_embeds, 1)
        out = self.layer_norm(out + residual)
        return out, attn


class UncertaintyModuleImage(nn.Module):
    def __init__(self, d_in, d_out, d_h):
        super().__init__()
        self.attention = MultiHeadSelfAttention(1, d_in, d_h)
        self.fc = nn.Linear(d_in, d_out)
        self.fc2 = nn.Linear(d_in, d_out)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, out, x, pad_mask=None):
        residual, attn = self.attention(x, pad_mask)
        logsigma = self.fc(residual) + self.fc2(out)
        return {"logsigma": logsigma, "attention": attn}


def sample_gaussian_tensors(mu, logsigma, num_samples):
    eps = torch.randn(mu.size(0), mu.size(1), num_samples, mu.size(2), dtype=mu.dtype, device=mu.device)
    return eps.mul(torch.exp(logsigma.unsqueeze(2) * 0.5)).add_(mu.unsqueeze(2))


def batchwise_cdist(samples1, samples2, eps=1e-6):
    """Official ProbCBM batchwise distance helper with prototype broadcasting."""
    if len(samples1.size()) not in [3, 4, 5] or len(samples2.size()) not in [3, 4, 5]:
        raise RuntimeError(f"expected 3/4/5-dim tensors, got: {samples1.size()}, {samples2.size()}")
    if samples1.size(0) == samples2.size(0):
        batch_size = samples1.size(0)
    elif samples1.size(0) == 1:
        batch_size = samples2.size(0)
    elif samples2.size(0) == 1:
        batch_size = samples1.size(0)
    elif samples1.shape[1] == samples2.shape[1]:
        samples1 = samples1.unsqueeze(2).unsqueeze(1)
        samples2 = samples2.unsqueeze(3).unsqueeze(0)
        result = torch.sqrt(((samples1 - samples2) ** 2).sum(-1) + eps)
        return result.view(*result.shape[:-2], -1)
    else:
        raise RuntimeError(f"samples1 ({samples1.size()}) and samples2 ({samples2.size()}) are non-broadcastable")
    if len(samples1.size()) == 5:
        return torch.sqrt(((samples1 - samples2) ** 2).sum(-1) + eps)
    if len(samples1.size()) == 4:
        samples1 = samples1.unsqueeze(2)
        samples2 = samples2.unsqueeze(3)
        return torch.sqrt(((samples1 - samples2) ** 2).sum(-1) + eps).view(batch_size, samples1.size(1), -1)
    samples1 = samples1.unsqueeze(1)
    samples2 = samples2.unsqueeze(2)
    return torch.sqrt(((samples1 - samples2) ** 2).sum(-1) + eps).view(batch_size, -1)


class ProbCBM(BaseComparisonCBM):
    """Official ProbCBM baseline adapted only to this repo's backbone/data API."""

    method_name = "probcbm"
    supports_uncertainty = True

    def __init__(
        self,
        cfgs,
        hidden_dim=16,
        class_hidden_dim=128,
        n_samples_train=50,
        n_samples_inference=50,
        intervention_prob=0.5,
        use_scale=True,
        use_neg_concept=True,
        vib_beta=5.0e-5,
    ):
        super().__init__()
        self.n_concepts = int(cfgs.data.n_concepts)
        self.n_classes = int(cfgs.data.n_classes)
        self.embed_dim = int(hidden_dim)
        self.class_hidden_dim = int(class_hidden_dim)
        self.n_samples_train = int(n_samples_train)
        self.n_samples_inference = int(n_samples_inference)
        self.intervention_prob = float(intervention_prob)
        self.use_scale = bool(use_scale)
        self.use_neg_concept = bool(use_neg_concept)
        self.vib_beta = float(vib_beta)

        encoder, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )
        self.encoder = encoder
        self.feature_dim = int(n_features)
        self.is_vector_backbone = str(cfgs.model.backbone) in {"mlp", "vector_mlp"}
        if self.is_vector_backbone:
            self.stem = nn.Sequential(
                nn.Linear(self.feature_dim, self.embed_dim * self.n_concepts),
                nn.ReLU(inplace=True),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(self.feature_dim, self.embed_dim * self.n_concepts, kernel_size=1),
                nn.BatchNorm2d(self.embed_dim * self.n_concepts),
                nn.ReLU(inplace=True),
            )
        self.mean_head = nn.ModuleList(
            [PIENet(1, self.embed_dim, self.embed_dim, self.embed_dim) for _ in range(self.n_concepts)]
        )
        self.logsigma_head = nn.ModuleList(
            [UncertaintyModuleImage(self.embed_dim, self.embed_dim, self.embed_dim) for _ in range(self.n_concepts)]
        )
        n_proto = 2 if self.use_neg_concept else 1
        self.concept_vectors = nn.Parameter(torch.randn(n_proto, self.n_concepts, self.embed_dim))
        nn.init.trunc_normal_(self.concept_vectors, std=1.0 / (self.embed_dim ** 0.5))
        self.shift = nn.Parameter(torch.ones(1) * 5.0)
        self.negative_scale = nn.Parameter(torch.ones(1) * 5.0)

        self.head = nn.Sequential(nn.Linear(self.embed_dim * self.n_concepts, self.class_hidden_dim))
        self.class_mean = nn.Parameter(torch.randn(self.n_classes, self.class_hidden_dim))
        self.class_negative_scale = nn.Parameter(torch.ones(1) * 5.0) if self.use_scale else None
        nn.init.xavier_uniform_(self.head[0].weight)
        nn.init.constant_(self.head[0].bias, 0.0)

        # Present only for interface compatibility; official ProbCBM classification
        # consumes probabilistic concept embeddings, not edited concept probabilities.
        self.task_head = TaskHead(self.n_concepts, self.n_classes, hidden_dim=None)

    def _forward_feature_map(self, x):
        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        x = self.encoder.maxpool(x)
        x = self.encoder.layer1(x)
        x = self.encoder.layer2(x)
        x = self.encoder.layer3(x)
        return self.encoder.layer4(x)

    def predict_concept_dist(self, x):
        bsz = x.shape[0]
        if self.is_vector_backbone:
            feature = self.stem(self.encoder(x)).view(bsz, self.n_concepts, self.embed_dim)
            feature_avg = feature
            feature_seq = feature.unsqueeze(2)
        else:
            feature = self.stem(self._forward_feature_map(x))
            feature_avg = self.encoder.avgpool(feature).flatten(1)
            spatial = feature.shape[-2] * feature.shape[-1]
            feature_seq = feature.view(bsz, self.n_concepts, self.embed_dim, spatial).transpose(2, 3)
            feature_avg = feature_avg.view(bsz, self.n_concepts, self.embed_dim)
        pred_mean = torch.stack(
            [head(feature_avg[:, i], feature_seq[:, i])[0] for i, head in enumerate(self.mean_head)], dim=1
        )
        pred_mean = F.normalize(pred_mean, p=2, dim=-1)
        pred_logsigma = torch.stack(
            [head(feature_avg[:, i], feature_seq[:, i])["logsigma"] for i, head in enumerate(self.logsigma_head)], dim=1
        ).clamp(max=10.0)
        return pred_mean, pred_logsigma

    def match_prob(self, sampled_image_features, sampled_attr_features, reduction="none"):
        if sampled_image_features.dim() == 4 and sampled_attr_features.dim() == 4:
            distance = torch.sqrt(
                ((sampled_image_features.unsqueeze(1) - sampled_attr_features.unsqueeze(0)) ** 2).sum(-1) + 1e-6
            )
        else:
            distance = batchwise_cdist(sampled_image_features, sampled_attr_features)
        if self.use_neg_concept:
            distance = distance.permute(0, 2, 3, 1)
            logits = -self.negative_scale.view(1, -1, 1, 1) * distance
            prob = torch.softmax(logits, dim=-1)
            if reduction == "none":
                return logits, prob
            return logits.mean(dim=-2), prob.mean(dim=-2)
        logits = -self.negative_scale.view(1, -1, 1) * distance + self.shift.view(1, -1, 1)
        prob = torch.exp(logits) / (torch.exp(logits) + torch.exp(-logits))
        if reduction == "none":
            return logits, prob
        return logits.mean(dim=-1), prob.mean(dim=-1)

    def get_uncertainty(self, pred_concept_logsigma):
        return pred_concept_logsigma.mean(dim=-1).exp()

    def _class_prob_from_embeddings(self, pred_embeddings_for_class):
        pred_embeddings_for_class = pred_embeddings_for_class.contiguous().view(
            pred_embeddings_for_class.shape[0], pred_embeddings_for_class.shape[1], -1
        )
        class_embeddings = self.head(pred_embeddings_for_class)
        distance = torch.sqrt(
            ((class_embeddings.unsqueeze(1) - self.class_mean.unsqueeze(0).unsqueeze(2)) ** 2).mean(-1) + 1e-10
        )
        if self.use_scale:
            distance = self.class_negative_scale * distance
        class_prob_samples = torch.softmax(-distance, dim=1)
        return class_embeddings, class_prob_samples.mean(dim=-1).clamp_min(1e-8)

    def forward(self, x, c_true=None, stage="joint", **kwargs):
        pred_mean, pred_logsigma = self.predict_concept_dist(x)
        concept_mean = F.normalize(self.concept_vectors, p=2, dim=-1)
        n_samples = self.n_samples_train if self.training else self.n_samples_inference
        pred_embeddings = sample_gaussian_tensors(pred_mean, pred_logsigma, n_samples) if self.training else pred_mean.unsqueeze(2)
        concept_embeddings = concept_mean.unsqueeze(-2)
        concept_logit, concept_prob_samples = self.match_prob(pred_embeddings, concept_embeddings, reduction="none")
        c_prob = concept_prob_samples[..., 1].mean(dim=-1) if self.use_neg_concept else concept_prob_samples.mean(dim=-1)
        uncertainty = self.get_uncertainty(pred_logsigma)

        pred_embeddings_for_class = pred_embeddings.permute(0, 2, 1, 3)
        if self.training:
            if stage in ["class", "sequential"]:
                pred_embeddings_for_class = pred_embeddings_for_class.detach()
            if c_true is not None:
                target_onehot = F.one_hot(c_true.long(), num_classes=2).float()
                gt_embeddings = (
                    target_onehot.view(*target_onehot.shape, 1, 1)
                    * concept_embeddings.permute(1, 0, 2, 3).unsqueeze(0)
                ).sum(2)
                if gt_embeddings.shape[2] != n_samples:
                    gt_embeddings = gt_embeddings.repeat(1, 1, n_samples, 1)
                gt_embeddings = gt_embeddings.permute(0, 2, 1, 3).detach()
                replace = torch.rand_like(gt_embeddings[..., :1, :1]) < self.intervention_prob
                pred_embeddings_for_class = torch.where(replace, gt_embeddings, pred_embeddings_for_class)

        class_embeddings, class_prob = self._class_prob_from_embeddings(pred_embeddings_for_class)
        y_logits = class_prob.log()
        return {
            "c_logits": concept_logit.mean(dim=-2)[..., 1] if self.use_neg_concept else concept_logit.mean(dim=-1),
            "c_prob": c_prob,
            "pred_mean": pred_mean,
            "pred_logsigma": pred_logsigma,
            "pred_embeddings": pred_embeddings,
            "concept_embeddings": concept_embeddings,
            "concept_logit_samples": concept_logit,
            "class_embeddings": class_embeddings,
            "class_prob": class_prob,
            "y_logits": y_logits,
            "uncertainty": uncertainty,
        }

    def concept_loss(self, out, c_true, **kwargs):
        bce = F.binary_cross_entropy(out["c_prob"], c_true.float())
        mu = out["pred_mean"]
        logsigma = out["pred_logsigma"]
        kl = -0.5 * (1.0 + logsigma - mu.pow(2) - logsigma.exp()).sum(dim=-1).mean()
        return bce + self.vib_beta * kl

    def task_loss(self, out, y_true, **kwargs):
        return F.nll_loss(out["y_logits"], y_true)

    def task_outputs_from_concepts(self, c_prob, x=None, out=None):
        raise RuntimeError(
            "Official ProbCBM does not define a concept-probability replacement path: "
            "its classifier consumes probabilistic concept embeddings, not c_prob."
        )

    def extra_loss(self, out, c_true=None, y_true=None, epoch=0, max_epochs=1, **kwargs):
        return out["c_prob"].new_tensor(0.0)

