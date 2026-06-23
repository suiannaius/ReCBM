import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import get_backbones


def _generate_random_numbers(n, upper_bound):
    numbers = set()
    while len(numbers) < float(n):
        numbers.add(random.randint(0, upper_bound - 1))
    return list(numbers)


class OfficialEBMGL(nn.Module):
    """Dataset-adapted port of xmed-lab/ECBM/networks/EBM.py::EBM_GL.

    This intentionally preserves the official training path used by the
    upstream train/validation/test steps (`is_training=True`).
    """

    def __init__(self, n_classes, input_size, hid_size, n_concepts, cy_perturb_prob=0.2, cy_permute_prob=0.2):
        super().__init__()
        self.cy_concept_perturb_prob = cy_perturb_prob
        self.cy_sample_perturb_prob = cy_permute_prob
        self.num_classes = n_classes
        self.hid_size = hid_size
        self.input_size = input_size
        self.n_concepts = n_concepts

        self.y_prob = nn.Parameter(torch.randn((self.num_classes)))
        self.y_embedding = nn.Parameter(torch.randn((self.num_classes, hid_size)))
        # Preserve the upstream training parameter shape. The official training,
        # validation, and test steps all use is_training=True, where c_prob is
        # not consumed.
        self.c_prob = nn.Parameter(torch.randn((self.n_concepts)))
        self.c_embedding = nn.Parameter(torch.randn((self.n_concepts * 2, hid_size)))

        self.classifier_xc = nn.ModuleList([nn.Linear(hid_size, 1) for _ in range(self.n_concepts)])
        self.concept_proj = nn.Linear(self.n_concepts * self.hid_size, self.hid_size)
        self.fc_c = nn.Linear(self.hid_size, self.hid_size)
        self.xy_fc1 = nn.Linear(input_size, hid_size)
        self.xc_fc1 = nn.Linear(input_size, hid_size)
        self.classifier_xy = nn.Linear(hid_size, 1)
        self.classifier_cy = nn.Linear(hid_size, 1)
        self.smx = nn.Softmax(dim=-2)
        self.smx_c = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=0.2)

    def cy_augment(self, c_gt, permute_ratio, permute_prob=0.2):
        c_gt = c_gt.squeeze(-1)
        bs, all_length = c_gt.shape[0], c_gt.shape[-1]
        permute_concept_number = all_length * permute_ratio
        permute_sample_number = bs * permute_prob
        permute_concept_idx = torch.tensor(
            _generate_random_numbers(permute_concept_number, all_length),
            device=c_gt.device,
        )
        permute_samps = torch.tensor(
            _generate_random_numbers(permute_sample_number, bs),
            device=c_gt.device,
        )
        c_gt = c_gt.long()
        to_be_interf = c_gt[permute_samps]
        to_be_interf[:, permute_concept_idx] = to_be_interf[:, permute_concept_idx] ^ 1
        for idx, permidx in enumerate(permute_samps):
            c_gt[permidx] = to_be_interf[idx]
        return c_gt.unsqueeze(-1)

    def cy_energy_from_concepts(self, c_binary):
        """Deterministic c->y energy using externally supplied binary concepts."""
        bs = c_binary.shape[0]
        y_embed = self.y_embedding.unsqueeze(0).repeat(bs, 1, 1)
        y_embed = F.normalize(y_embed, p=2, dim=-1)
        c_embed_bank = self.c_embedding.unsqueeze(0).repeat(bs, 1, 1)
        selected = []
        c_binary = c_binary.long()
        for k in range(self.n_concepts):
            single = torch.where(
                c_binary[:, k:k + 1] == 1,
                c_embed_bank[:, k, :],
                c_embed_bank[:, k + self.n_concepts, :],
            )
            selected.append(single.unsqueeze(1))
        c_embed = torch.cat(selected, dim=1).view(bs, -1)
        c_embed = self.concept_proj(c_embed)
        c_embed = c_embed[:, None, :].expand_as(y_embed)
        cy_embed = F.relu(c_embed + c_embed * y_embed)
        return self.classifier_cy(cy_embed).view(bs, -1)

    def forward(self, x, c_gt, is_training, use_cy=True):
        bs = x.shape[0]

        y_embed = self.y_embedding.unsqueeze(0).repeat(bs, 1, 1)
        if not is_training:
            if self.y_prob.dim() == 1:
                y_prob = torch.softmax(self.y_prob, dim=0).view(1, self.num_classes, 1)
            else:
                y_prob = self.smx(self.y_prob)
            y_embed = torch.sum(y_prob * y_embed, dim=1)
        y_embed = F.normalize(y_embed, p=2, dim=-1)
        x_embed = self.dropout(self.xy_fc1(x))
        if is_training:
            x_embed = x_embed[:, None, :].expand_as(y_embed)
        z_xy = F.relu(x_embed + x_embed * y_embed)
        xy_energy = self.classifier_xy(z_xy).view(bs, -1)

        x_embed = self.dropout(self.xc_fc1(x))
        c_embed = self.c_embedding.unsqueeze(0).repeat(bs, 1, 1)
        c_embed_cy = c_embed
        if not is_training:
            if self.c_prob.dim() == 1:
                c_pos = torch.sigmoid(self.c_prob).view(1, self.n_concepts, 1)
                c_prob = torch.cat([c_pos, 1.0 - c_pos], dim=2)
            else:
                c_prob = self.smx_c(self.c_prob)
            c_embed = c_embed[:, :self.n_concepts] * c_prob[:, :, 0:1] + c_embed[:, self.n_concepts:] * c_prob[:, :, 1:2]
        c_embed = F.normalize(c_embed, p=2, dim=-1)
        x_embed = x_embed[:, None, :].expand_as(c_embed)

        xc_energy = []
        for i in range(self.n_concepts):
            if not is_training:
                xc_embed = F.relu(x_embed[:, i] + x_embed[:, i] * c_embed[:, i])
                xc_energy_single = self.classifier_xc[i](xc_embed).view(bs, -1).unsqueeze(1)
            else:
                xc_pos_embed = F.relu(x_embed[:, i] + x_embed[:, i] * c_embed[:, i])
                xc_neg_embed = F.relu(
                    x_embed[:, i + self.n_concepts] + x_embed[:, i + self.n_concepts] * c_embed[:, i + self.n_concepts]
                )
                xc_embed = torch.stack([xc_pos_embed, xc_neg_embed], dim=1)
                xc_energy_single = self.classifier_xc[i](xc_embed).view(bs, -1).unsqueeze(1)
            xc_energy.append(xc_energy_single)
        xc_energy = torch.cat(xc_energy, dim=1)

        cy_energy = None
        if use_cy:
            if not is_training:
                c_embed = []
                for k in range(c_prob.shape[1]):
                    single_c_embed = torch.where(
                        c_prob[:, k, 1:2] > 0.5,
                        c_embed_cy[:, k, :],
                        c_embed_cy[:, k + self.n_concepts, :],
                    )
                    c_embed.append(single_c_embed.unsqueeze(1))
                c_embed = torch.cat(c_embed, dim=1).view(bs, -1)
                c_embed = self.concept_proj(c_embed)
                cy_embed = F.relu(c_embed + c_embed * y_embed)
                cy_energy = self.classifier_cy(cy_embed).view(bs, -1)
            else:
                c_pos = self.cy_augment(
                    c_gt=c_gt.unsqueeze(-1),
                    permute_ratio=self.cy_concept_perturb_prob,
                    permute_prob=self.cy_sample_perturb_prob,
                )
                c_embed = []
                for k in range(c_pos.shape[1]):
                    single_c_embed = torch.where(
                        c_pos[:, k] == 1,
                        c_embed_cy[:, k, :],
                        c_embed_cy[:, k + self.n_concepts, :],
                    )
                    c_embed.append(single_c_embed.unsqueeze(1))
                c_embed = torch.cat(c_embed, dim=1).view(bs, -1)
                c_embed = self.concept_proj(c_embed)
                c_embed = c_embed[:, None, :].expand_as(y_embed)
                cy_embed = F.relu(c_embed + c_embed * y_embed)
                cy_energy = self.classifier_cy(cy_embed).view(bs, -1)

        if not is_training:
            return xy_energy, cy_energy, xc_energy, (y_prob, c_prob)
        return xy_energy, cy_energy, xc_energy


class OfficialECBM(nn.Module):
    def __init__(self, cfgs, hid_size=512, cy_perturb_prob=0.2, cy_permute_prob=0.2):
        super().__init__()
        self.backbone, n_features = get_backbones(
            cfgs.model.backbone,
            input_dim=getattr(cfgs.data, "input_dim", None),
            hidden_dim=getattr(cfgs.model, "vector_hidden_dim", 128),
        )
        self.energy_model = OfficialEBMGL(
            n_classes=int(cfgs.data.n_classes),
            input_size=n_features,
            hid_size=hid_size,
            n_concepts=int(cfgs.data.n_concepts),
            cy_perturb_prob=cy_perturb_prob,
            cy_permute_prob=cy_permute_prob,
        )

    def forward(self, x, concept, is_train=True, use_cy=True):
        emb = self.backbone(x)
        return self.energy_model(emb, concept, is_train, use_cy)


class EBMLossLabel(nn.Module):
    def forward(self, energy, gt):
        energy_pos = energy.gather(dim=1, index=gt.long().view(-1, 1))
        partition_estimate = torch.logsumexp(-energy, dim=1, keepdim=True)
        return (energy_pos + partition_estimate).mean()


class EBMLossConcept(nn.Module):
    def forward(self, energy, gt):
        y_tem = gt.unsqueeze(-1).long()
        cpt_loss = energy.new_zeros([])
        for i in range(energy.shape[1]):
            energy_pos = energy[:, i:i + 1].gather(dim=2, index=y_tem[:, i:i + 1])
            partition_estimate = torch.logsumexp(-energy[:, i:i + 1], dim=2, keepdim=True)
            cpt_loss = cpt_loss + (energy_pos + partition_estimate).mean()
        return cpt_loss
