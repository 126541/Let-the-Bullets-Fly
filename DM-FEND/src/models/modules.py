# src/models/modules.py

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttn(nn.Module):
    """
    标准 cross attention
    q 来自模态 tokens
    kv 来自 danmaku / text tokens
    """

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        q: [B, Lq, D]
        kv: [B, Lk, D]
        kv_pad_mask: [B, Lk], True 表示 padding
        """
        attn_out, _ = self.attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=kv_pad_mask,
            need_weights=False,
        )
        h = self.ln(q + attn_out)
        h2 = self.ffn(h)
        h = self.ln2(h + h2)
        return h


class DanmakuConditionedSaliency(nn.Module):
    """
    Danmaku-conditioned token importance scorer

    输入:
        h_mod: [B, Lm, D]
        h_danmaku: [B, Ld, D]
    输出:
        s: [B, Lm], 每个 token 的重要性分数，范围 (0, 1)
    """

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cross = CrossAttn(d_model=d_model, nhead=nhead, dropout=dropout)
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        h_mod: torch.Tensor,
        h_danmaku: torch.Tensor,
        danmaku_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond = self.cross(h_mod, h_danmaku, danmaku_pad_mask)  # [B, Lm, D]
        logits = self.scorer(cond).squeeze(-1)                 # [B, Lm]
        s = torch.sigmoid(logits)
        return s


class ReconHead(nn.Module):
    """
    用于 masked reconstruction 的头
    """

    def __init__(self, d_model: int = 768, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def make_topk_mask(s: torch.Tensor, ratio: float = 0.3) -> torch.Tensor:
    """
    s: [B, L]
    返回 mask: [B, L], True 表示遮掉
    遮掉最重要的 top-k tokens
    """
    if s.dim() != 2:
        raise ValueError(f"s must be [B, L], got {tuple(s.shape)}")

    bsz, seq_len = s.shape
    k = max(1, int(seq_len * ratio))
    _, idx = torch.topk(s, k=k, dim=1, largest=True)

    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask


def make_bottomk_mask(s: torch.Tensor, ratio: float = 0.3) -> torch.Tensor:
    """
    s: [B, L]
    返回 mask: [B, L], True 表示遮掉
    遮掉最不重要的 bottom-k tokens
    """
    if s.dim() != 2:
        raise ValueError(f"s must be [B, L], got {tuple(s.shape)}")

    bsz, seq_len = s.shape
    k = max(1, int(seq_len * ratio))
    _, idx = torch.topk(s, k=k, dim=1, largest=False)

    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask


def apply_mask_tokens(
    h: torch.Tensor,
    mask: torch.Tensor,
    mask_token: torch.Tensor,
) -> torch.Tensor:
    """
    h: [B, L, D]
    mask: [B, L]
    mask_token: [1, 1, D] 或 [D]

    返回被 mask 后的 tokens
    """
    if h.dim() != 3:
        raise ValueError(f"h must be [B, L, D], got {tuple(h.shape)}")
    if mask.dim() != 2:
        raise ValueError(f"mask must be [B, L], got {tuple(mask.shape)}")

    h2 = h.clone()

    if mask_token.dim() == 3:
        token = mask_token.expand(h.size(0), h.size(1), h.size(2))
    elif mask_token.dim() == 1:
        token = mask_token.view(1, 1, -1).expand(h.size(0), h.size(1), h.size(2))
    else:
        raise ValueError(f"mask_token must be [1,1,D] or [D], got {tuple(mask_token.shape)}")

    h2[mask] = token[mask]
    return h2


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    只在 mask=True 的位置计算重建损失

    pred: [B, L, D]
    target: [B, L, D]
    mask: [B, L]
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")

    diff = (pred - target).pow(2).mean(dim=-1)  # [B, L]

    if mask.any():
        return diff[mask].mean()
    return diff.mean()


def pool_mean(
    h: torch.Tensor,
    pad_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    h: [B, L, D]
    pad_mask: [B, L], True 表示 padding

    输出:
        [B, D]
    """
    if pad_mask is None:
        return h.mean(dim=1)

    valid = (~pad_mask).float()  # [B, L]
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    weight = valid / denom
    pooled = (h * weight.unsqueeze(-1)).sum(dim=1)
    return pooled


def cosine_consistency(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """
    一致性学习损失
    越相似越好，因此 loss = 1 - cos
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    return 1.0 - (z1 * z2).sum(dim=-1).mean()


def info_nce(
    z_q: torch.Tensor,
    z_k: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    可选的对比学习 loss
    目前 fake_news_model.py 默认没用到，但你后续想替换 invariance loss 时可以直接接。
    """
    z_q = F.normalize(z_q, dim=-1)
    z_k = F.normalize(z_k, dim=-1)

    logits = z_q @ z_k.t() / temperature
    labels = torch.arange(z_q.size(0), device=z_q.device)
    return F.cross_entropy(logits, labels)


def saliency_prior_loss(s: torch.Tensor, p: float = 0.3) -> torch.Tensor:
    """
    防止 saliency 分布塌缩到全 0 或全 1
    约束每个样本的平均重要性接近先验比例 p
    """
    if s.dim() != 2:
        raise ValueError(f"s must be [B, L], got {tuple(s.shape)}")
    return (s.mean(dim=1) - p).abs().mean()


def masked_cosine_recon_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    可选：用 cosine 做 masked reconstruction
    """
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    cos = (pred * target).sum(dim=-1)  # [B, L]
    loss = 1.0 - cos
    if mask.any():
        return loss[mask].mean()
    return loss.mean()