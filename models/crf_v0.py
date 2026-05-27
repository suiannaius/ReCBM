import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import os

from utils import get_backbones
from metrics import compute_metric
from losses import co_occurrence_loss, implication_loss, exclusion_loss, kl_loss_c, loss_concept, concept_consistency_loss


def compute_A(A_raw, symmetric=False):
    A = torch.sigmoid(A_raw)
    if symmetric:
        A = (A + A.t()) / 2
    return A


class ConceptRelationNet(nn.Module):
    """
    - implication: p_i <= p_j
    - co-occurrence: p_i ~= p_j
    - exclusion: p_i + p_j <= 1

    Features:
    - violation-driven correction
    - uncertainty redistribution
    - pairwise confidence gate
    - degree normalization
    """
    def __init__(self, n_concepts, use_conf_gate=True, detach_conf_gate=True):
        super().__init__()
        self.n_concepts = n_concepts
        self.use_conf_gate = use_conf_gate
        self.detach_conf_gate = detach_conf_gate

        # relation matrices
        self.A_co_raw  = nn.Parameter(torch.randn(n_concepts, n_concepts) * 0.01)
        self.A_imp_raw = nn.Parameter(torch.randn(n_concepts, n_concepts) * 0.01)
        self.A_exc_raw = nn.Parameter(torch.randn(n_concepts, n_concepts) * 0.01)

        # step sizes
        self.eta_co  = nn.Parameter(torch.tensor(0.5))
        self.eta_imp = nn.Parameter(torch.tensor(0.5))
        self.eta_exc = nn.Parameter(torch.tensor(0.5))

        self.register_buffer("eye", torch.eye(n_concepts))

    def get_A(self):
        A_co  = compute_A(self.A_co_raw, symmetric=True)
        A_imp = compute_A(self.A_imp_raw, symmetric=False)
        A_exc = compute_A(self.A_exc_raw, symmetric=True)

        eye = self.eye.to(device=A_co.device, dtype=A_co.dtype)
        A_co  = A_co  * (1.0 - eye)
        A_imp = A_imp * (1.0 - eye)
        A_exc = A_exc * (1.0 - eye)
        return A_co, A_imp, A_exc

    def _pairwise_gate(self, u, eps=1e-6):
        """
        u: [B,C]
        returns:
            lam_i, lam_j: redistribution ratios, [B,C,C]
            w_pair: pairwise confidence gate, [B,C,C]
        """
        ui = u.unsqueeze(2)   # [B,C,1]
        uj = u.unsqueeze(1)   # [B,1,C]

        # redistribution by uncertainty:
        # more uncertain node moves more
        denom = ui + uj + eps
        lam_i = ui / denom
        lam_j = uj / denom

        if self.use_conf_gate:
            conf = 1.0 - u
            if self.detach_conf_gate:
                conf = conf.detach()
            w_pair = conf.unsqueeze(2) * conf.unsqueeze(1)   # [B,C,C]
        else:
            w_pair = torch.ones_like(lam_i)

        return lam_i, lam_j, w_pair

    def _degree_norm(self, A, mode="sym", eps=1e-6):
        """
        Normalize relation matrix.
        For symmetric matrices: use symmetric normalization.
        For directed implication: use row/col degree later in aggregation.
        """
        if mode == "sym":
            deg = A.sum(dim=1).clamp_min(eps)          # [C]
            deg_inv_sqrt = deg.pow(-0.5)
            A_norm = deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)
            return A_norm, deg
        elif mode == "row":
            deg = A.sum(dim=1).clamp_min(eps)
            A_norm = A / deg.unsqueeze(1)
            return A_norm, deg
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, p, u):
        eps = 1e-6

        pi = p.unsqueeze(2)   # [B,C,1]
        pj = p.unsqueeze(1)   # [B,1,C]

        lam_i, lam_j, w_pair = self._pairwise_gate(u, eps=eps)

        A_co, A_imp, A_exc = self.get_A()

        # degree normalization
        A_co_norm, _ = self._degree_norm(A_co, mode="sym")
        A_exc_norm, _ = self._degree_norm(A_exc, mode="sym")

        # implication is directed
        # row-normalize so each source distributes bounded total correction
        A_imp_row, _ = self._degree_norm(A_imp, mode="row")
        imp_in_deg = A_imp.sum(dim=0).clamp_min(eps)

        Aco  = A_co_norm.unsqueeze(0)  * w_pair   # [B,C,C]
        Aexc = A_exc_norm.unsqueeze(0) * w_pair
        Aimp = A_imp_row.unsqueeze(0)  * w_pair

        # -----------------------------
        # 1) implication: p_i <= p_j
        # violation only if p_i > p_j
        # i decreases, j increases
        # -----------------------------
        v_imp = F.relu(pi - pj)                    # [B,C,C]
        corr_imp = Aimp * v_imp

        delta_imp_i = -(lam_i * corr_imp).sum(dim=2)   # source i down

        # target j up: aggregate incoming messages
        delta_imp_j = +(lam_j * corr_imp).sum(dim=1) / imp_in_deg.unsqueeze(0)

        delta_imp = self.eta_imp.clamp(min=0.0, max=1.0) * (delta_imp_i + delta_imp_j)

        # -----------------------------
        # 2) co-occurrence: p_i ~= p_j
        # signed discrepancy; move toward equality
        # -----------------------------
        d_co = pi - pj                             # [B,C,C]
        corr_co = Aco * d_co

        delta_co_i = -(lam_i * corr_co).sum(dim=2)
        delta_co_j = +(lam_j * corr_co).sum(dim=1)

        delta_co = self.eta_co.clamp(min=0.0, max=1.0) * (delta_co_i + delta_co_j)

        # -----------------------------
        # 3) exclusion: p_i + p_j <= 1
        # violation only if sum > 1
        # both decrease
        # -----------------------------
        v_exc = F.relu(pi + pj - 1.0)
        corr_exc = Aexc * v_exc

        delta_exc_i = -(lam_i * corr_exc).sum(dim=2)
        delta_exc_j = -(lam_j * corr_exc).sum(dim=1)

        delta_exc = self.eta_exc.clamp(min=0.0, max=1.0) * (delta_exc_i + delta_exc_j)

        # total correction
        delta_total = delta_imp + delta_co + delta_exc

        p_refined = (p + delta_total).clamp(eps, 1.0 - eps)

        return {
            "p_raw": p,
            "p_refined": p_refined,
            "u": u,
            "delta_imp": delta_imp,
            "delta_co": delta_co,
            "delta_exc": delta_exc,
            "delta_total": delta_total,
            "A_co": A_co,
            "A_imp": A_imp,
            "A_exc": A_exc,
            "A_co_norm": A_co_norm,
            "A_imp_norm": A_imp_row,
            "A_exc_norm": A_exc_norm,
        }


class TaskHeadFromConceptProb(nn.Module):
    def __init__(self, n_concepts, n_classes, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            self.fc = nn.Linear(n_concepts, n_classes)
        else:
            self.fc = nn.Sequential(
                nn.Linear(n_concepts, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_classes),
            )

    def forward(self, mu_c):
        return self.fc(mu_c)  # logits [B,K]


class EGCBM(pl.LightningModule):
    def __init__(self, cfgs):
        super().__init__()
        self.save_hyperparameters()

        self.opt_cfgs = cfgs.opt
        self.n_concepts = cfgs.data.n_concepts
        self.n_classes = cfgs.data.n_classes
        
        self.concept_weight = cfgs.model.coef_cocnept_loss
        self.task_weight = cfgs.model.coef_task_loss
        self.l2_weight = cfgs.model.l2_weight
        self.relation_weight = cfgs.model.relation_weight
        self.coef_refined_concept = cfgs.model.coef_cocnept_loss
        self.coef_cons = cfgs.model.coef_cons
        
        self.annealing_steps = 10
        
        # self.loss_task = nn.CrossEntropyLoss()
        self.loss_concept = loss_concept
        self.loss_kl_c = kl_loss_c

        # Backbone
        self.pre_concept_model, n_features = get_backbones(cfgs.model.backbone)
        
        # concept evidential head
        self.concept_context_generators = torch.nn.ModuleList()
        for _ in range(self.n_concepts):
            concept_context_generator = torch.nn.Linear(n_features, 2)
            torch.nn.init.xavier_uniform_(concept_context_generator.weight)
            torch.nn.init.constant_(concept_context_generator.bias, 0.0)
            self.concept_context_generators.append(concept_context_generator)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         
        # Relation-Net
        self.concept_gnn = ConceptRelationNet(n_concepts=self.n_concepts, use_conf_gate=False)

        # task head
        self.task_head = TaskHeadFromConceptProb(self.n_concepts, self.n_classes, hidden_dim=None)
        
        self.A_init_path = getattr(cfgs.model, "A_init_path", None)
        
        self.automatic_optimization = False
        self.stage1_epochs = getattr(cfgs.model, "stage1_epochs", 20)
        self._stepped_f = False
        self._stepped_g = False
    
    def _set_requires_grad(self, module, flag: bool):
        if isinstance(module, (nn.ModuleList, list, tuple)):
            for m in module:
                for p in m.parameters():
                    p.requires_grad = flag
        else:
            for p in module.parameters():
                p.requires_grad = flag
    
    def _freeze_bn(self, module):
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
                
    def _ramp(self, t, T=10):
        return min(1.0, max(0.0, t / float(T)))
    
    def forward(self, x):
        feature = self.pre_concept_model(x)
        alpha, beta = [], []
        
        for context_generator in self.concept_context_generators:
            context = context_generator(feature)  # postitive evidence and negative evidence: [B,2]
            alpha.append(F.softplus(context[:, 0]) + 1)  # positive evidence
            beta.append(F.softplus(context[:, 1]) + 1)  # negative evidence
        alpha = torch.stack(alpha, dim=1)
        beta = torch.stack(beta, dim=1)  # [B,24]
        
        eps = 1e-6
        p = (alpha / (alpha + beta)).clamp(eps, 1.0 - eps)   # [B,C]
        u = (2.0 / (alpha + beta)).clamp(0.0, 1.0)           # [B,C]
        
        gnn_out = self.concept_gnn(p, u)

        p_refined_c = gnn_out["p_refined"]  # [B,24]
        # p_raw = alpha/ (alpha + beta)
        logits_y = self.task_head(p_refined_c)  # [B,5]
        
        A_co, A_imp, A_exc = gnn_out["A_co"], gnn_out["A_imp"], gnn_out["A_exc"]
        
        return alpha, beta, p_refined_c, logits_y, (A_co, A_imp, A_exc)

    def _run_step(self, batch):
        x, y, c = batch
        alpha_c, beta_c, p_refined_c, logits_y, (A_co, A_imp, A_exc) = self.forward(x)

        p_raw_c = alpha_c / (alpha_c + beta_c)

        # --- concept losses (only depend on alpha/beta) ---
        concept_loss = self.loss_concept(alpha_c, beta_c, c, concept_weight=self.concept_weight)
        kl_loss_c = self.loss_kl_c(alpha_c, beta_c, c, concept_weight=self.concept_weight)
        coef_kl = min(1.0, self.current_epoch / 10)
        concept_total = concept_loss + coef_kl * kl_loss_c
        refined_concept_loss = F.binary_cross_entropy(p_refined_c, c.float())

        # --- task loss ---
        # task_loss = self.loss_task(logits_y, y)
        task_loss = F.cross_entropy(logits_y, y)

        # --- relation losses on refined ---
        L_co = co_occurrence_loss(p_refined_c, A_co)
        L_imp = implication_loss(p_refined_c, A_imp)
        L_exc = exclusion_loss(p_refined_c, A_exc)
        relation_core = (L_co + L_imp + L_exc)

        # --- logic conflicts on A ---
        conflict1 = (A_imp * A_imp.t()).mean()
        conflict2 = (A_co * A_exc).mean()
        conflict3 = ((A_imp + A_imp.t()) * A_exc).mean()
        logic_loss = conflict1 + conflict2 + conflict3

        # --- consistency (conf high => less change) ---
        u = (2.0 / (alpha_c + beta_c)).clamp(0.0, 1.0)
        conf = (1.0 - u).clamp(0, 1).detach()
        consistency_loss = (conf * torch.abs(p_refined_c - p_raw_c)).mean()

        # --- metrics ---
        c_prob = p_raw_c
        y_prob = torch.softmax(logits_y, dim=1)
        (c_acc, c_f1), (y_acc, y_f1) = compute_metric(c_prob, y_prob, c, y)
        (c_refined_acc, c_refined_f1), (_, _) = compute_metric(p_refined_c, y_prob, c, y)

        result = {
            "c_acc": c_acc,
            "c_refined_acc": c_refined_acc,
            "c_f1": c_f1,
            "c_refined_f1": c_refined_f1,
            "y_acc": y_acc,
            "y_f1": y_f1,
            "kl_loss_c": kl_loss_c.detach(),
            "concept_loss": concept_loss.detach(),
            "refined_concept_loss": refined_concept_loss.detach(),
            "consistency_loss": consistency_loss.detach(),
            "conflict1_loss": conflict1.detach(),
            "conflict2_loss": conflict2.detach(),
            "conflict3_loss": conflict3.detach(),
            "task_loss": (self.task_weight * task_loss).detach(),
            "L_co": L_co.detach(),
            "L_imp": L_imp.detach(),
            "L_exc": L_exc.detach(),
            "avg_c_y_acc": (c_acc + y_acc) / 2,
            "avg_c_y_f1": (c_f1 + y_f1) / 2,
        }

        losses = {
            "concept_total": concept_total,
            "refined_concept_loss": refined_concept_loss,
            "task": task_loss,
            "relation_core": relation_core,
            "logic": logic_loss,
            "consistency": consistency_loss,
        }
        return losses, result

    def on_fit_start(self):
        if self.A_init_path is None or str(self.A_init_path).strip() == "":
            self.print("[A_init] no init path provided -> using default random init")
            return
        if not os.path.exists(self.A_init_path):
            raise FileNotFoundError(f"A_init_path not found: {self.A_init_path}")

        ckpt = torch.load(self.A_init_path, map_location="cpu")
        # 检查 concept 顺序
        dm = self.trainer.datamodule
        if ckpt.get("concept_names") is not None and hasattr(dm, "concept_list"):
            assert ckpt["concept_names"] == dm.concept_list, "Concept order mismatch!"

        with torch.no_grad():
            self.concept_gnn.A_co_raw.copy_(ckpt["A_co_raw_init"].to(self.concept_gnn.A_co_raw.device))
            self.concept_gnn.A_imp_raw.copy_(ckpt["A_imp_raw_init"].to(self.concept_gnn.A_imp_raw.device))
            self.concept_gnn.A_exc_raw.copy_(ckpt["A_exc_raw_init"].to(self.concept_gnn.A_exc_raw.device))
        print(f"[A_init] loaded from {self.A_init_path}", flush=True)
    
    def on_train_epoch_start(self):
        e = self.current_epoch
        s1 = self.stage1_epochs
        self._stepped_f = False
        self._stepped_g = False

        if e < s1:
            # Stage 1: train concept extractor only
            self._set_requires_grad(self.pre_concept_model, True)
            self._set_requires_grad(self.concept_context_generators, True)
            self._set_requires_grad(self.concept_gnn, False)
            self._set_requires_grad(self.task_head, False)

        else:
            # Stage 2: train relation + task head only
            self._set_requires_grad(self.pre_concept_model, False)
            self._set_requires_grad(self.concept_context_generators, False)
            self._set_requires_grad(self.concept_gnn, True)
            self._set_requires_grad(self.task_head, True)
            self._freeze_bn(self.pre_concept_model)
    
    def on_train_epoch_end(self):
        if self._stepped_f:
            self.sch_f.step()
        if self._stepped_g:
            self.sch_g.step()
    
    def training_step(self, batch, batch_idx):
        losses, result = self._run_step(batch)
        opt_f, opt_g = self.optimizers()

        e, s1 = self.current_epoch, self.stage1_epochs

        if e < s1:
            loss = losses["concept_total"]
            opt_f.zero_grad()
            self.manual_backward(loss)
            opt_f.step()
            self._stepped_f = True

        else:
            loss = (
                self.task_weight * losses["task"]
                + self.coef_refined_concept * losses["refined_concept_loss"]
                + self.relation_weight * losses["relation_core"]
                + losses["logic"]
                + self.coef_cons * losses["consistency"]
            )
            opt_g.zero_grad()
            self.manual_backward(loss)
            opt_g.step()
            self._stepped_g = True

        self.log("lr/f", opt_f.param_groups[0]["lr"], prog_bar=True, on_step=False, on_epoch=True)
        self.log("lr/g", opt_g.param_groups[0]["lr"], prog_bar=True, on_step=False, on_epoch=True)
        for name, val in result.items():
                if "loss" in name:
                    self.log(f"loss (train)/{name}", val, prog_bar=False)
                else:
                    self.log(f"metric (train)/{name}", val, prog_bar=False)
        self.log("loss (train)/total_loss", loss.detach(), prog_bar=True)
        return loss
    
    def validation_step(self, batch):
        x, _, _ = batch
        alpha_c, beta_c, p_refined_c, logits_y, _ = self.forward(x)
        c_prob = alpha_c / (alpha_c + beta_c)
        y_prob = torch.softmax(logits_y, dim=1)
        return {'y': y_prob.detach(), 'c': c_prob.detach(), 'c_refined': p_refined_c.detach()}

    def test_step(self, batch):
        return self.validation_step(batch)
    
    def predict_step(self, batch, batch_idx):
        return None
    
    def configure_optimizers(self):
        params_f = list(self.pre_concept_model.parameters()) + list(self.concept_context_generators.parameters())
        opt_f = torch.optim.AdamW(params_f, lr=self.opt_cfgs.lr_f, weight_decay=self.l2_weight)

        params_g = list(self.concept_gnn.parameters()) + list(self.task_head.parameters())
        opt_g = torch.optim.AdamW(params_g, lr=self.opt_cfgs.lr_g, weight_decay=self.l2_weight)

        self.sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=self.opt_cfgs.max_epochs)
        self.sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=self.opt_cfgs.max_epochs)

        return [opt_f, opt_g]
