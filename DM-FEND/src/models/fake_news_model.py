# src/models/fake_news_model.py

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

from .encoders import TokenTransformerEncoder
from .modules import (
    CrossAttn,
    DanmakuConditionedSaliency,
    ReconHead,
    make_topk_mask,
    make_bottomk_mask,
    apply_mask_tokens,
    masked_mse,
    pool_mean,
    cosine_consistency,
    saliency_prior_loss,
)


class ModalityDanmakuBlock(nn.Module):
    def __init__(
        self,
        token_encoder: nn.Module,
        d_model: int = 768,
        nhead: int = 8,
        use_from_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.token_encoder = token_encoder
        self.use_from_tokens = use_from_tokens

        self.saliency = DanmakuConditionedSaliency(d_model=d_model, nhead=nhead)
        self.interact = CrossAttn(d_model=d_model, nhead=nhead)
        self.recon_head = ReconHead(d_model=d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))

    def _reencode(
        self,
        h: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_from_tokens and hasattr(self.token_encoder, "from_tokens"):
            return self.token_encoder.from_tokens(h, pad_mask)
        return h

    def forward(
        self,
        h_mod: torch.Tensor,
        h_dm: torch.Tensor,
        dm_pad_mask: Optional[torch.Tensor] = None,
        mod_pad_mask: Optional[torch.Tensor] = None,
        mask_ratio_rec: float = 0.30,
        mask_ratio_inv: float = 0.30,
    ) -> Dict[str, torch.Tensor]:
        s = self.saliency(h_mod, h_dm, dm_pad_mask)

        mask_imp = make_topk_mask(s, ratio=mask_ratio_rec)
        h_imp_masked = apply_mask_tokens(h_mod, mask_imp, self.mask_token)
        h_imp = self._reencode(h_imp_masked, mod_pad_mask)
        pred_imp = self.recon_head(h_imp)
        loss_rec = masked_mse(pred_imp, h_mod.detach(), mask_imp)

        mask_noise = make_bottomk_mask(s, ratio=mask_ratio_inv)
        h_noise_masked = apply_mask_tokens(h_mod, mask_noise, self.mask_token)
        h_inv = self._reencode(h_noise_masked, mod_pad_mask)

        z = pool_mean(h_mod, mod_pad_mask)
        z_inv = pool_mean(h_inv, mod_pad_mask)
        loss_inv = cosine_consistency(z, z_inv)

        loss_prior = saliency_prior_loss(s, p=mask_ratio_rec)

        raw_seg_feat = pool_mean(h_mod, mod_pad_mask)

        h_fused = self.interact(h_inv, h_dm, dm_pad_mask)
        seg_feat = pool_mean(h_fused, mod_pad_mask)

        return {
            "seg_feat": seg_feat,
            "raw_seg_feat": raw_seg_feat,
            "loss_rec": loss_rec,
            "loss_inv": loss_inv,
            "loss_prior": loss_prior,
        }


class FakeNewsModel(nn.Module):
    def __init__(
        self,
        bert_name: str = "bert-base-uncased",
        d_model: int = 768,
        nhead: int = 8,
        num_temporal_layers: int = 2,
        num_classes: int = 2,
        use_video: bool = True,
        use_audio: bool = True,
        use_segment_text: bool = True,
        use_global_text: bool = True,
        audio_in_dim: int = 768,
        video_in_dim: int = 1408,
        dropout: float = 0.1,
        freeze_text_encoder: bool = False,
        max_audio_tokens: int = 64,
        max_video_tokens: int = 8,
        cmcl_temperature: float = 0.07,
        video_similarity_temperature: float = 0.10,
    ) -> None:
        super().__init__()

        self.use_video = use_video
        self.use_audio = use_audio
        self.use_segment_text = use_segment_text
        self.use_global_text = use_global_text

        self.max_audio_tokens = max_audio_tokens
        self.max_video_tokens = max_video_tokens

        self.d_model = d_model
        self.cmcl_temperature = cmcl_temperature
        self.video_similarity_temperature = video_similarity_temperature

        self.text_encoder = BertModel.from_pretrained(bert_name)
        text_hidden_size = self.text_encoder.config.hidden_size

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        self.text_proj = nn.Linear(text_hidden_size, d_model)

        if self.use_video:
            self.video_token_encoder = TokenTransformerEncoder(
                din=video_in_dim,
                d_model=d_model,
                nhead=nhead,
                num_layers=2,
                dropout=dropout,
                max_len=max_video_tokens,
            )
            self.video_block = ModalityDanmakuBlock(
                token_encoder=self.video_token_encoder,
                d_model=d_model,
                nhead=nhead,
                use_from_tokens=True,
            )

        if self.use_audio:
            self.audio_token_encoder = TokenTransformerEncoder(
                din=audio_in_dim,
                d_model=d_model,
                nhead=nhead,
                num_layers=2,
                dropout=dropout,
                max_len=max_audio_tokens,
            )
            self.audio_block = ModalityDanmakuBlock(
                token_encoder=self.audio_token_encoder,
                d_model=d_model,
                nhead=nhead,
                use_from_tokens=True,
            )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=num_temporal_layers,
        )

        self.shared_cmcl_proj = nn.Linear(d_model, d_model, bias=False)

        self.tv_cmcl_fuser = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.ta_cmcl_fuser = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.va_cmcl_fuser = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # gated discrepancy
        if self.use_video and self.use_segment_text:
            self.gate_tv = nn.Linear(d_model * 2, d_model)
            self.diff_tv_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if self.use_video:
            self.gate_dv = nn.Linear(d_model * 2, d_model)
            self.diff_dv_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if self.use_global_text and self.use_segment_text:
            self.gate_gs = nn.Linear(d_model * 2, d_model)
            self.diff_gs_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        fuse_inputs = 0
        fuse_inputs += d_model  # danmaku video-level

        if self.use_video:
            fuse_inputs += d_model
        if self.use_audio:
            fuse_inputs += d_model
        if self.use_segment_text:
            fuse_inputs += d_model
        if self.use_global_text:
            fuse_inputs += d_model

        if self.use_video and self.use_segment_text:
            fuse_inputs += d_model
        if self.use_video:
            fuse_inputs += d_model
        if self.use_global_text and self.use_segment_text:
            fuse_inputs += d_model

        self.fuse_proj = nn.Sequential(
            nn.Linear(fuse_inputs, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # new: video-level similarity projection
        self.video_similarity_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def _downsample_tokens(self, x: torch.Tensor, max_tokens: int) -> torch.Tensor:
        if x.size(1) <= max_tokens:
            return x
        x = x.transpose(1, 2)
        x = F.adaptive_avg_pool1d(x, max_tokens)
        x = x.transpose(1, 2)
        return x

    def _encode_text_inputs(
        self,
        text_inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = text_inputs["input_ids"]
        attention_mask = text_inputs["attention_mask"]
        token_type_ids = text_inputs.get("token_type_ids", None)

        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        h = outputs.last_hidden_state
        h = self.text_proj(h)
        pad_mask = attention_mask == 0

        return h, pad_mask

    def _encode_video_tokens(self, video_feat: torch.Tensor) -> torch.Tensor:
        video_feat = self._downsample_tokens(video_feat, self.max_video_tokens)
        return self.video_token_encoder(video_feat)

    def _encode_audio_tokens(
        self,
        audio_tokens: torch.Tensor,
        audio_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        audio_tokens = self._downsample_tokens(audio_tokens, self.max_audio_tokens)

        if audio_pad_mask is not None and audio_pad_mask.size(1) != audio_tokens.size(1):
            audio_pad_mask = torch.zeros(
                audio_tokens.shape[:2],
                dtype=torch.bool,
                device=audio_tokens.device,
            )

        h = self.audio_token_encoder(audio_tokens, pad_mask=audio_pad_mask)
        return h, audio_pad_mask

    def _run_single_video_segment_shared_dm(
        self,
        video_feat: torch.Tensor,
        h_dm: torch.Tensor,
        dm_pad_mask: torch.Tensor,
        mask_ratio_rec: float,
        mask_ratio_inv: float,
    ) -> Dict[str, torch.Tensor]:
        h_video = self._encode_video_tokens(video_feat)
        return self.video_block(
            h_mod=h_video,
            h_dm=h_dm,
            dm_pad_mask=dm_pad_mask,
            mod_pad_mask=None,
            mask_ratio_rec=mask_ratio_rec,
            mask_ratio_inv=mask_ratio_inv,
        )

    def _run_single_audio_segment_shared_dm(
        self,
        audio_tokens: torch.Tensor,
        audio_pad_mask: torch.Tensor,
        h_dm: torch.Tensor,
        dm_pad_mask: torch.Tensor,
        mask_ratio_rec: float,
        mask_ratio_inv: float,
    ) -> Dict[str, torch.Tensor]:
        h_audio, audio_pad_mask = self._encode_audio_tokens(audio_tokens, audio_pad_mask)
        return self.audio_block(
            h_mod=h_audio,
            h_dm=h_dm,
            dm_pad_mask=dm_pad_mask,
            mod_pad_mask=audio_pad_mask,
            mask_ratio_rec=mask_ratio_rec,
            mask_ratio_inv=mask_ratio_inv,
        )

    def _fuse_pair_for_cmcl(
        self,
        feat_a: torch.Tensor,
        feat_b: torch.Tensor,
        pair_type: str,
    ) -> torch.Tensor:
        if pair_type == "tv":
            diff = torch.abs(feat_a - feat_b)
            prod = feat_a * feat_b
            pair_in = torch.cat([feat_a, feat_b, diff, prod], dim=-1)
            return self.tv_cmcl_fuser(pair_in)

        elif pair_type == "ta":
            pair_in = torch.cat([feat_a, feat_b], dim=-1)
            return self.ta_cmcl_fuser(pair_in)

        elif pair_type == "va":
            pair_in = torch.cat([feat_a, feat_b], dim=-1)
            return self.va_cmcl_fuser(pair_in)

        else:
            raise ValueError(f"Unknown pair_type: {pair_type}")

    def _contrastive_cmcl_loss(
        self,
        feat_a: torch.Tensor,
        feat_b: torch.Tensor,
        temperature: Optional[float] = None,
    ) -> torch.Tensor:
        if temperature is None:
            temperature = self.cmcl_temperature

        if feat_a.size(0) < 2 or feat_b.size(0) < 2:
            return feat_a.new_tensor(0.0)

        if feat_a.size(0) != feat_b.size(0):
            raise ValueError(
                f"CMCL pair size mismatch: feat_a={feat_a.size(0)}, feat_b={feat_b.size(0)}"
            )

        za = F.normalize(self.shared_cmcl_proj(feat_a), dim=-1)
        zb = F.normalize(self.shared_cmcl_proj(feat_b), dim=-1)

        logits = torch.matmul(za, zb.transpose(0, 1)) / temperature
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_a2b = F.cross_entropy(logits, labels)
        loss_b2a = F.cross_entropy(logits.transpose(0, 1), labels)

        return 0.5 * (loss_a2b + loss_b2a)

    def _compute_cmcl_losses(
        self,
        pair_banks: Dict[str, Dict[str, List[torch.Tensor]]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        keys = [
            "loss_cmcl_danmaku_text_video",
            "loss_cmcl_danmaku_text_audio",
            "loss_cmcl_danmaku_video_audio",
        ]

        pair_losses: Dict[str, torch.Tensor] = {}
        valid_losses: List[torch.Tensor] = []

        for key in keys:
            bank = pair_banks[key]
            feats_a = bank["a"]
            feats_b = bank["b"]

            if len(feats_a) >= 2 and len(feats_b) >= 2:
                if len(feats_a) != len(feats_b):
                    raise ValueError(
                        f"CMCL bank size mismatch for {key}: {len(feats_a)} vs {len(feats_b)}"
                    )

                feat_a = torch.stack(feats_a, dim=0)
                feat_b = torch.stack(feats_b, dim=0)

                pair_loss = self._contrastive_cmcl_loss(feat_a, feat_b)
                pair_losses[key] = pair_loss
                valid_losses.append(pair_loss)
            else:
                pair_losses[key] = torch.tensor(0.0, device=device)

        if len(valid_losses) > 0:
            total_loss = torch.stack(valid_losses).mean()
        else:
            total_loss = torch.tensor(0.0, device=device)

        return total_loss, pair_losses

    def _video_similarity_loss(
        self,
        feat: torch.Tensor,
        labels: torch.Tensor,
        temperature: Optional[float] = None,
    ) -> torch.Tensor:
        """
        supervised contrastive over video-level fused features
        feat:   [B, D]
        labels: [B]
        """
        if temperature is None:
            temperature = self.video_similarity_temperature

        valid = labels >= 0
        feat = feat[valid]
        labels = labels[valid]

        if feat.size(0) < 2:
            return feat.new_tensor(0.0)

        z = self.video_similarity_proj(feat)
        z = F.normalize(z, dim=-1)  # [N, D]

        sim = torch.matmul(z, z.transpose(0, 1)) / temperature  # [N, N]
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()

        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)   # [N, N]
        self_mask = torch.eye(z.size(0), device=z.device, dtype=torch.bool)

        pos_mask = label_eq & (~self_mask)
        neg_mask = ~self_mask

        if pos_mask.sum() == 0:
            return z.new_tensor(0.0)

        exp_sim = torch.exp(sim) * neg_mask.float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)  # [N]
        valid_anchor = pos_count > 0
        if valid_anchor.sum() == 0:
            return z.new_tensor(0.0)

        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / (pos_count.float() + 1e-12)
        loss = -mean_log_prob_pos[valid_anchor].mean()
        return loss

    def forward(
        self,
        batch: Dict,
        mask_ratio_rec: float = 0.30,
        mask_ratio_inv: float = 0.30,
        w_cls: float = 1.0,
        w_rec_video: float = 0.2,
        w_inv_video: float = 0.2,
        w_prior_video: float = 0.05,
        w_rec_audio: float = 0.2,
        w_inv_audio: float = 0.2,
        w_prior_audio: float = 0.05,
        w_cmcl: float = 1.0,
        w_video_similarity: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        labels = batch["label"]
        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.long)

        if labels.device.type == "cpu":
            device = next(self.classifier.parameters()).device
            labels = labels.to(device)
        else:
            device = labels.device

        batch_size = labels.size(0)

        if self.use_global_text:
            global_inputs = {k: v.to(device) for k, v in batch["global_inputs"].items()}
            h_global, g_pad = self._encode_text_inputs(global_inputs)
            global_feats = pool_mean(h_global, g_pad)
        else:
            global_feats = None

        video_level_feats: List[torch.Tensor] = []

        total_loss_rec_video = torch.tensor(0.0, device=device)
        total_loss_inv_video = torch.tensor(0.0, device=device)
        total_loss_prior_video = torch.tensor(0.0, device=device)

        total_loss_rec_audio = torch.tensor(0.0, device=device)
        total_loss_inv_audio = torch.tensor(0.0, device=device)
        total_loss_prior_audio = torch.tensor(0.0, device=device)

        total_video_segments = 0
        total_audio_segments = 0

        pair_banks: Dict[str, Dict[str, List[torch.Tensor]]] = {
            "loss_cmcl_danmaku_text_video": {"a": [], "b": []},
            "loss_cmcl_danmaku_text_audio": {"a": [], "b": []},
            "loss_cmcl_danmaku_video_audio": {"a": [], "b": []},
        }

        for i in range(batch_size):
            seg_pack = batch["segments"][i]

            dm_inputs = {k: v.to(device) for k, v in seg_pack["dm_inputs"].items()}
            seg_inputs = {k: v.to(device) for k, v in seg_pack["seg_inputs"].items()}

            video_feat = seg_pack["video_feat"].to(device)
            audio_feat = seg_pack["audio_feat"].to(device)

            T = dm_inputs["input_ids"].size(0)

            h_dm_all, dm_pad_all = self._encode_text_inputs(dm_inputs)

            if self.use_segment_text:
                h_seg_text, seg_pad = self._encode_text_inputs(seg_inputs)
                seg_text_feats = pool_mean(h_seg_text, seg_pad)
            else:
                seg_text_feats = None

            video_feats_per_t: List[torch.Tensor] = []
            audio_feats_per_t: List[torch.Tensor] = []
            dm_feats_per_t: List[torch.Tensor] = []

            for t in range(T):
                h_dm_t = h_dm_all[t].unsqueeze(0)
                dm_pad_t = dm_pad_all[t].unsqueeze(0)

                dm_seg_feat = pool_mean(h_dm_t, dm_pad_t).squeeze(0)
                dm_feats_per_t.append(dm_seg_feat)

                text_seg_feat = None
                if self.use_segment_text:
                    text_seg_feat = seg_text_feats[t]

                v_raw_seg_feat = None
                a_raw_seg_feat = None

                if self.use_video:
                    video_feat_t = video_feat[t].unsqueeze(0)
                    out_v = self._run_single_video_segment_shared_dm(
                        video_feat=video_feat_t,
                        h_dm=h_dm_t,
                        dm_pad_mask=dm_pad_t,
                        mask_ratio_rec=mask_ratio_rec,
                        mask_ratio_inv=mask_ratio_inv,
                    )
                    v_seg_feat = out_v["seg_feat"].squeeze(0)
                    v_raw_seg_feat = out_v["raw_seg_feat"].squeeze(0)
                    video_feats_per_t.append(v_seg_feat)

                    total_loss_rec_video += out_v["loss_rec"]
                    total_loss_inv_video += out_v["loss_inv"]
                    total_loss_prior_video += out_v["loss_prior"]
                    total_video_segments += 1

                if self.use_audio:
                    audio_t = audio_feat[t].unsqueeze(0)
                    audio_pad_t = torch.zeros(
                        audio_t.shape[:2],
                        dtype=torch.bool,
                        device=device,
                    )

                    out_a = self._run_single_audio_segment_shared_dm(
                        audio_tokens=audio_t,
                        audio_pad_mask=audio_pad_t,
                        h_dm=h_dm_t,
                        dm_pad_mask=dm_pad_t,
                        mask_ratio_rec=mask_ratio_rec,
                        mask_ratio_inv=mask_ratio_inv,
                    )
                    a_seg_feat = out_a["seg_feat"].squeeze(0)
                    a_raw_seg_feat = out_a["raw_seg_feat"].squeeze(0)
                    audio_feats_per_t.append(a_seg_feat)

                    total_loss_rec_audio += out_a["loss_rec"]
                    total_loss_inv_audio += out_a["loss_inv"]
                    total_loss_prior_audio += out_a["loss_prior"]
                    total_audio_segments += 1

                if text_seg_feat is not None and v_raw_seg_feat is not None:
                    tv_fused = self._fuse_pair_for_cmcl(text_seg_feat, v_raw_seg_feat, pair_type="tv")
                    pair_banks["loss_cmcl_danmaku_text_video"]["a"].append(dm_seg_feat)
                    pair_banks["loss_cmcl_danmaku_text_video"]["b"].append(tv_fused)

                if text_seg_feat is not None and a_raw_seg_feat is not None:
                    ta_fused = self._fuse_pair_for_cmcl(text_seg_feat, a_raw_seg_feat, pair_type="ta")
                    pair_banks["loss_cmcl_danmaku_text_audio"]["a"].append(dm_seg_feat)
                    pair_banks["loss_cmcl_danmaku_text_audio"]["b"].append(ta_fused)

                if v_raw_seg_feat is not None and a_raw_seg_feat is not None:
                    va_fused = self._fuse_pair_for_cmcl(v_raw_seg_feat, a_raw_seg_feat, pair_type="va")
                    pair_banks["loss_cmcl_danmaku_video_audio"]["a"].append(dm_seg_feat)
                    pair_banks["loss_cmcl_danmaku_video_audio"]["b"].append(va_fused)

            modal_feats_to_concat: List[torch.Tensor] = []

            dm_seq = torch.stack(dm_feats_per_t, dim=0).unsqueeze(0)
            dm_seq = self.temporal_encoder(dm_seq)
            dm_feat_video_level = dm_seq.mean(dim=1).squeeze(0)
            modal_feats_to_concat.append(dm_feat_video_level)

            v_feat = None
            a_feat = None
            st_feat = None
            g_feat_i = None

            if self.use_video:
                v_seq = torch.stack(video_feats_per_t, dim=0).unsqueeze(0)
                v_seq = self.temporal_encoder(v_seq)
                v_feat = v_seq.mean(dim=1).squeeze(0)
                modal_feats_to_concat.append(v_feat)

            if self.use_audio:
                a_seq = torch.stack(audio_feats_per_t, dim=0).unsqueeze(0)
                a_seq = self.temporal_encoder(a_seq)
                a_feat = a_seq.mean(dim=1).squeeze(0)
                modal_feats_to_concat.append(a_feat)

            if self.use_segment_text:
                st_seq = seg_text_feats.unsqueeze(0)
                st_seq = self.temporal_encoder(st_seq)
                st_feat = st_seq.mean(dim=1).squeeze(0)
                modal_feats_to_concat.append(st_feat)

            if self.use_global_text and global_feats is not None:
                g_feat_i = global_feats[i]
                modal_feats_to_concat.append(g_feat_i)

            if self.use_video and self.use_segment_text and v_feat is not None and st_feat is not None:
                gate_tv = torch.sigmoid(self.gate_tv(torch.cat([st_feat, v_feat], dim=-1)))
                diff_tv = gate_tv * torch.abs(st_feat - v_feat)
                diff_tv = self.diff_tv_proj(diff_tv)
                modal_feats_to_concat.append(diff_tv)

            if self.use_video and v_feat is not None:
                gate_dv = torch.sigmoid(self.gate_dv(torch.cat([dm_feat_video_level, v_feat], dim=-1)))
                diff_dv = gate_dv * torch.abs(dm_feat_video_level - v_feat)
                diff_dv = self.diff_dv_proj(diff_dv)
                modal_feats_to_concat.append(diff_dv)

            if self.use_global_text and self.use_segment_text and g_feat_i is not None and st_feat is not None:
                gate_gs = torch.sigmoid(self.gate_gs(torch.cat([g_feat_i, st_feat], dim=-1)))
                diff_gs = gate_gs * torch.abs(g_feat_i - st_feat)
                diff_gs = self.diff_gs_proj(diff_gs)
                modal_feats_to_concat.append(diff_gs)

            sample_feat = torch.cat(modal_feats_to_concat, dim=-1)
            video_level_feats.append(sample_feat)

        loss_cross_modal_consistency, cmcl_pair_losses = self._compute_cmcl_losses(
            pair_banks=pair_banks,
            device=device,
        )

        loss_cmcl_danmaku_text_video = cmcl_pair_losses["loss_cmcl_danmaku_text_video"]
        loss_cmcl_danmaku_text_audio = cmcl_pair_losses["loss_cmcl_danmaku_text_audio"]
        loss_cmcl_danmaku_video_audio = cmcl_pair_losses["loss_cmcl_danmaku_video_audio"]

        fused = torch.stack(video_level_feats, dim=0)   # [B, fuse_inputs]
        fused = self.fuse_proj(fused)                   # [B, D]

        # new: video-level similarity loss
        loss_video_similarity = self._video_similarity_loss(fused, labels)

        logits = self.classifier(fused)
        probs = torch.softmax(logits, dim=-1)
        pred_labels = torch.argmax(probs, dim=-1)

        valid = labels >= 0
        loss_cls = (
            F.cross_entropy(logits[valid], labels[valid])
            if valid.any()
            else torch.tensor(0.0, device=device)
        )

        loss_rec_video = total_loss_rec_video / max(total_video_segments, 1)
        loss_inv_video = total_loss_inv_video / max(total_video_segments, 1)
        loss_prior_video = total_loss_prior_video / max(total_video_segments, 1)

        if self.use_audio:
            loss_rec_audio = total_loss_rec_audio / max(total_audio_segments, 1)
            loss_inv_audio = total_loss_inv_audio / max(total_audio_segments, 1)
            loss_prior_audio = total_loss_prior_audio / max(total_audio_segments, 1)
        else:
            loss_rec_audio = torch.tensor(0.0, device=device)
            loss_inv_audio = torch.tensor(0.0, device=device)
            loss_prior_audio = torch.tensor(0.0, device=device)

        loss_danmaku_enhanced = (
            w_rec_video * loss_rec_video
            + w_inv_video * loss_inv_video
            + w_prior_video * loss_prior_video
            + w_rec_audio * loss_rec_audio
            + w_inv_audio * loss_inv_audio
            + w_prior_audio * loss_prior_audio
        )

        loss_cross_modal_consistency_weighted = w_cmcl * loss_cross_modal_consistency
        loss_video_similarity_weighted = w_video_similarity * loss_video_similarity

        total_loss = (
            w_cls * loss_cls
            + loss_danmaku_enhanced
            + loss_cross_modal_consistency_weighted
            + loss_video_similarity_weighted
        )

        return {
            "logits": logits,
            "probs": probs,
            "pred_labels": pred_labels,

            "loss": total_loss,
            "loss_cls": loss_cls,

            "loss_danmaku_enhanced": loss_danmaku_enhanced,
            "loss_cross_modal_consistency": loss_cross_modal_consistency,
            "loss_cross_modal_consistency_weighted": loss_cross_modal_consistency_weighted,

            "loss_video_similarity": loss_video_similarity,
            "loss_video_similarity_weighted": loss_video_similarity_weighted,

            "loss_rec_video": loss_rec_video,
            "loss_inv_video": loss_inv_video,
            "loss_prior_video": loss_prior_video,
            "loss_rec_audio": loss_rec_audio,
            "loss_inv_audio": loss_inv_audio,
            "loss_prior_audio": loss_prior_audio,

            "loss_cmcl_danmaku_text_video": loss_cmcl_danmaku_text_video,
            "loss_cmcl_danmaku_text_audio": loss_cmcl_danmaku_text_audio,
            "loss_cmcl_danmaku_video_audio": loss_cmcl_danmaku_video_audio,
        }