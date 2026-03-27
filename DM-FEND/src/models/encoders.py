# src/models/encoders.py

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import BertModel


class BertTokenEncoder(nn.Module):
    """
    BERT token encoder

    兼容旧版“在线文本编码”流程。
    如果你现在已经改成离线 BERT 特征，这个类可以保留但未必会被实际使用。

    支持三种模式：
    1. freeze=True
       整个 BERT 冻结
    2. freeze=False, unfreeze_last_n_layers=None
       整个 BERT 解冻
    3. freeze=False, unfreeze_last_n_layers=2
       只解冻最后2层
    """

    def __init__(
        self,
        name: str = "bert-base-uncased",
        out_dim: int = 768,
        freeze: bool = True,
        unfreeze_last_n_layers: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.bert = BertModel.from_pretrained(name)
        hidden_size = self.bert.config.hidden_size

        self.out_proj = nn.Linear(hidden_size, out_dim) if hidden_size != out_dim else nn.Identity()
        self.ln = nn.LayerNorm(out_dim)

        self.freeze = freeze
        self.unfreeze_last_n_layers = unfreeze_last_n_layers

        self._set_trainable_layers()

    def _set_trainable_layers(self) -> None:
        """
        控制 BERT 参数是否可训练
        """
        # 先全部冻结
        for p in self.bert.parameters():
            p.requires_grad = False

        if self.freeze:
            # 整个 BERT 冻结
            pass
        else:
            # 全部解冻
            if self.unfreeze_last_n_layers is None:
                for p in self.bert.parameters():
                    p.requires_grad = True
            else:
                # 只解冻最后 n 层
                n_total = len(self.bert.encoder.layer)
                n_unfreeze = max(0, min(self.unfreeze_last_n_layers, n_total))

                # embeddings 继续冻结
                for p in self.bert.embeddings.parameters():
                    p.requires_grad = False

                freeze_until = n_total - n_unfreeze
                for i, layer in enumerate(self.bert.encoder.layer):
                    requires_grad = i >= freeze_until
                    for p in layer.parameters():
                        p.requires_grad = requires_grad

                # pooler 可训练
                if self.bert.pooler is not None:
                    for p in self.bert.pooler.parameters():
                        p.requires_grad = True

        # BERT 外面自己加的层始终训练
        for p in self.out_proj.parameters():
            p.requires_grad = True
        for p in self.ln.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        input_ids: [B, L]
        attention_mask: [B, L]
        return: [B, L, out_dim]
        """
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state                  # [B, L, H]
        h = self.out_proj(h)                      # [B, L, out_dim]
        h = self.ln(h)
        return h


class TokenTransformerEncoder(nn.Module):
    """
    通用 token encoder

    用法：
    - 视频 token 序列: [B, L, Din] -> [B, L, D]
    - 音频 token 序列: [B, L, Din] -> [B, L, D]
    - 离线 BERT token 特征: [B, L, Din] -> [B, L, D]

    支持 from_tokens：
    - 做 mask 后继续编码
    """

    def __init__(
        self,
        din: int,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_positional_embedding: bool = True,
        max_len: int = 1024,
    ) -> None:
        super().__init__()

        self.din = din
        self.d_model = d_model
        self.use_positional_embedding = use_positional_embedding
        self.max_len = max_len

        self.input_proj = nn.Linear(din, d_model) if din != d_model else nn.Identity()

        if use_positional_embedding:
            self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        else:
            self.pos_embed = None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)

    def _add_pos(self, h: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is None:
            return h

        seq_len = h.size(1)
        if seq_len > self.pos_embed.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max positional length {self.pos_embed.size(1)}"
            )
        return h + self.pos_embed[:, :seq_len, :]

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: [B, L, Din]
        pad_mask: [B, L], True 表示 padding
        return: [B, L, D]
        """
        if x.dim() != 3:
            raise ValueError(f"TokenTransformerEncoder expects [B, L, Din], got {x.shape}")

        h = self.input_proj(x)
        h = self._add_pos(h)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.ln(h)
        return h

    def from_tokens(
        self,
        h_tokens: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        直接从 token 表示继续编码
        h_tokens: [B, L, D]
        """
        if h_tokens.dim() != 3:
            raise ValueError(f"TokenTransformerEncoder.from_tokens expects [B, L, D], got {h_tokens.shape}")

        h = self._add_pos(h_tokens)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.ln(h)
        return h


class VideoFrameEncoder(nn.Module):
    """
    将一段视频采样得到的 N 帧编码成 token 序列

    输入:
        frames: [B, N, 3, H, W]
    输出:
        h: [B, N, D]

    注意：
    这是旧版基于 ResNet 的逐帧图像编码器。
    你当前如果已经改成离线 VideoMAEv2 特征，这个类通常不会再被主流程使用，
    但保留它可以兼容旧实验。
    """

    def __init__(
        self,
        d_model: int = 768,
        backbone: str = "resnet18",
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        backbone = backbone.lower()

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"Unsupported video backbone: {backbone}")

        self.proj = nn.Linear(feat_dim, d_model)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: [B, N, 3, H, W]
        return: [B, N, D]
        """
        if frames.dim() != 5:
            raise ValueError(f"VideoFrameEncoder expects [B, N, 3, H, W], got {frames.shape}")

        bsz, num_frames, c, h, w = frames.shape
        x = frames.reshape(bsz * num_frames, c, h, w)
        feat = self.backbone(x)                    # [B*N, feat_dim]
        feat = feat.reshape(bsz, num_frames, -1)  # [B, N, feat_dim]
        h = self.proj(feat)                        # [B, N, D]
        h = self.ln(h)
        return h