"""
loss.py  ── v2（修复版）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class InBatchRankingLoss(nn.Module):
    def __init__(self, init_temperature=0.1, learn_temperature=True,
                 margin=0.2, lambda_nce=1.0, lambda_margin=0.2, label_smoothing=0.0):
        super().__init__()
        self.margin = margin
        self.lambda_nce = lambda_nce
        self.lambda_margin = lambda_margin
        self.label_smoothing = label_smoothing
        if learn_temperature:
            self.log_temp = nn.Parameter(torch.tensor(init_temperature).log())
        else:
            self.register_buffer("log_temp", torch.tensor(init_temperature).log())

    @property
    def temperature(self):
        return self.log_temp.exp().clamp(0.01, 1.0)

    def forward(self, action_logits, pos_action_emb=None):
        B, K = action_logits.shape
        tau = self.temperature

        # ① Per-sample InfoNCE
        scaled = action_logits / tau
        labels = torch.zeros(B, dtype=torch.long, device=action_logits.device)
        nce_loss = F.cross_entropy(scaled, labels, label_smoothing=self.label_smoothing)

        # ② In-Batch Negatives
        inbatch_loss = torch.tensor(0.0, device=action_logits.device)
        if pos_action_emb is not None and B > 1:
            sim = torch.matmul(
                F.normalize(pos_action_emb, dim=-1),
                F.normalize(pos_action_emb, dim=-1).t()
            ) / tau
            ib_labels = torch.arange(B, device=action_logits.device)
            inbatch_loss = F.cross_entropy(sim, ib_labels)

        # ③ Pairwise Margin
        pos_score = action_logits[:, 0:1]
        neg_scores = action_logits[:, 1:]
        margin_loss = F.relu(self.margin - pos_score + neg_scores).mean()

        total = self.lambda_nce * (nce_loss + 0.5 * inbatch_loss) + self.lambda_margin * margin_loss

        with torch.no_grad():
            pos_s = action_logits[:, 0].mean()
            neg_s = action_logits[:, 1:].mean()

        return total, {
            "nce_loss":       nce_loss.detach(),
            "inbatch_loss":   inbatch_loss.detach(),
            "margin_loss":    margin_loss.detach(),
            "temperature":    tau.detach(),
            "pos_score_mean": pos_s,
            "neg_score_mean": neg_s,
            "score_gap":      (pos_s - neg_s),
        }


class StopPredictionLoss(nn.Module):
    def __init__(self, pos_weight=2.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))

    def forward(self, stop_logit, pos_is_stop):
        target = pos_is_stop.float().unsqueeze(1)
        return F.binary_cross_entropy_with_logits(
            stop_logit, target,
            pos_weight=self.pos_weight.to(stop_logit.device),
        )


class GraphSearchLoss(nn.Module):
    def __init__(self, init_temperature=0.1, learn_temperature=True, margin=0.2,
                 stop_weight=2.0, lambda_rank=1.0, lambda_stop=0.1,
                 stop_warmup_steps=2000):
        super().__init__()
        self.ranking_loss = InBatchRankingLoss(
            init_temperature=init_temperature,
            learn_temperature=learn_temperature,
            margin=margin,
        )
        self.stop_loss_fn = StopPredictionLoss(pos_weight=stop_weight)
        self.lambda_rank = lambda_rank
        self.lambda_stop = lambda_stop
        self.stop_warmup_steps = stop_warmup_steps
        self._step = 0

    def forward(self, model_output, pos_is_stop, pos_action_emb=None):
        self._step += 1
        action_logits = model_output["action_logits"]
        stop_logit    = model_output["stop_logit"]

        rank_loss, rank_metrics = self.ranking_loss(action_logits, pos_action_emb)
        stop_loss = self.stop_loss_fn(stop_logit, pos_is_stop)
        stop_coef = self.lambda_stop if self._step > self.stop_warmup_steps else 0.0
        total = self.lambda_rank * rank_loss + stop_coef * stop_loss

        with torch.no_grad():
            top1 = (action_logits.argmax(dim=1) == 0).float().mean()
            ranks = (action_logits >= action_logits[:, 0:1]).sum(dim=1).float()
            mrr   = (1.0 / ranks).mean()

        metrics = {
            "total_loss": total.detach(), "rank_loss": rank_loss.detach(),
            "stop_loss": stop_loss.detach(),
            "stop_active": torch.tensor(float(stop_coef > 0)),
            "top1_acc": top1, "mrr": mrr,
            **rank_metrics,
        }
        return total, metrics
