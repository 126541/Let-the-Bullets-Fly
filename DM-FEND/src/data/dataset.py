# src/data/dataset.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class FakeNewsDataset(Dataset):
    """
    读取 preprocess_features.py 生成的离线缓存特征

    cache_root/
      meta.jsonl
      <video_id>/global.pt
      <video_id>/seg_0001.pt
      <video_id>/seg_0002.pt
      ...
    """

    def __init__(
        self,
        cache_root: str,
        default_video_tokens: int = 1,
        default_video_feat_dim: int = 1408,
        default_audio_tokens: int = 64,
        default_audio_feat_dim: int = 768,
        default_text_tokens: int = 1,
        default_text_feat_dim: int = 768,
    ) -> None:
        super().__init__()
        self.cache_root = Path(cache_root)
        self.meta_path = self.cache_root / "meta.jsonl"

        if not self.meta_path.exists():
            raise FileNotFoundError(f"meta.jsonl not found: {self.meta_path}")

        self.default_video_tokens = default_video_tokens
        self.default_video_feat_dim = default_video_feat_dim
        self.default_audio_tokens = default_audio_tokens
        self.default_audio_feat_dim = default_audio_feat_dim
        self.default_text_tokens = default_text_tokens
        self.default_text_feat_dim = default_text_feat_dim

        self.items: List[Dict[str, Any]] = []
        with open(self.meta_path, "r", encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                self.items.append(x)

    def __len__(self) -> int:
        return len(self.items)

    def _build_dummy_global(self, video_id: str) -> Dict[str, Any]:
        return {
            "video_id": video_id,
            "global_text": "",
            "global_text_feat": torch.zeros(
                self.default_text_tokens,
                self.default_text_feat_dim,
                dtype=torch.float32,
            ),
            "global_text_attn_mask": torch.zeros(
                self.default_text_tokens,
                dtype=torch.long,
            ),
        }

    def _build_dummy_segment(self, video_id: str, seg_idx: int = 1) -> Dict[str, Any]:
        return {
            "video_id": video_id,
            "segment_index": seg_idx,
            "start": 0.0,
            "end": 4.0,

            "video_feat": torch.zeros(
                self.default_video_tokens,
                self.default_video_feat_dim,
                dtype=torch.float32,
            ),
            "audio_tokens": torch.zeros(
                self.default_audio_tokens,
                self.default_audio_feat_dim,
                dtype=torch.float32,
            ),

            "segment_text": "",
            "danmaku_text": "",

            "segment_text_feat": torch.zeros(
                self.default_text_tokens,
                self.default_text_feat_dim,
                dtype=torch.float32,
            ),
            "segment_text_attn_mask": torch.zeros(
                self.default_text_tokens,
                dtype=torch.long,
            ),

            "danmaku_feat": torch.zeros(
                self.default_text_tokens,
                self.default_text_feat_dim,
                dtype=torch.float32,
            ),
            "danmaku_attn_mask": torch.zeros(
                self.default_text_tokens,
                dtype=torch.long,
            ),
        }

    def _safe_feat_2d(
        self,
        x: Any,
        default_tokens: int,
        feat_dim: int,
    ) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            return torch.zeros(default_tokens, feat_dim, dtype=torch.float32)

        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.dim() != 2:
            return torch.zeros(default_tokens, feat_dim, dtype=torch.float32)

        return x.float()

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        video_id = item["video_id"]

        global_rel = item.get("global_file", None)
        if global_rel is None:
            global_obj = self._build_dummy_global(video_id)
        else:
            global_path = self.cache_root / global_rel
            if not global_path.exists():
                global_obj = self._build_dummy_global(video_id)
            else:
                try:
                    global_obj = torch.load(global_path, map_location="cpu")
                except Exception:
                    global_obj = self._build_dummy_global(video_id)

        if not isinstance(global_obj, dict):
            global_obj = self._build_dummy_global(video_id)

        global_obj["video_id"] = global_obj.get("video_id", video_id)
        global_obj["global_text"] = global_obj.get("global_text", item.get("global_text", ""))

        seg_objs = []
        segment_files = item.get("segment_files", [])

        for k, rel_path in enumerate(segment_files, start=1):
            seg_path = self.cache_root / rel_path

            if not seg_path.exists():
                seg_obj = self._build_dummy_segment(video_id=video_id, seg_idx=k)
                seg_objs.append(seg_obj)
                continue

            try:
                seg_obj = torch.load(seg_path, map_location="cpu")
            except Exception:
                seg_obj = self._build_dummy_segment(video_id=video_id, seg_idx=k)

            if not isinstance(seg_obj, dict):
                seg_obj = self._build_dummy_segment(video_id=video_id, seg_idx=k)

            seg_obj["video_feat"] = self._safe_feat_2d(
                seg_obj.get("video_feat", None),
                default_tokens=self.default_video_tokens,
                feat_dim=self.default_video_feat_dim,
            )

            seg_obj["audio_tokens"] = self._safe_feat_2d(
                seg_obj.get("audio_tokens", None),
                default_tokens=self.default_audio_tokens,
                feat_dim=self.default_audio_feat_dim,
            )

            seg_obj.setdefault("video_id", video_id)
            seg_obj.setdefault("segment_index", k)
            seg_obj.setdefault("start", 0.0)
            seg_obj.setdefault("end", 4.0)
            seg_obj.setdefault("segment_text", "")
            seg_obj.setdefault("danmaku_text", "")

            seg_objs.append(seg_obj)

        if len(seg_objs) == 0:
            seg_objs = [self._build_dummy_segment(video_id=video_id, seg_idx=1)]

        return {
            "video_id": video_id,
            "label": item.get("label", None),
            "global": global_obj,
            "segments": seg_objs,
        }


def _pad_2d_list(
    tensors: List[torch.Tensor],
    feat_dim: int,
    default_tokens: int,
) -> Tuple[List[torch.Tensor], int]:
    valid_list = []
    max_len = 0

    for x in tensors:
        if x is None or not isinstance(x, torch.Tensor):
            x = torch.zeros(default_tokens, feat_dim, dtype=torch.float32)

        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.dim() != 2:
            x = torch.zeros(default_tokens, feat_dim, dtype=torch.float32)

        x = x.float()
        max_len = max(max_len, x.size(0))
        valid_list.append(x)

    if max_len == 0:
        max_len = default_tokens

    out = []
    for x in valid_list:
        if x.size(0) < max_len:
            pad = torch.zeros(max_len - x.size(0), x.size(1), dtype=x.dtype)
            x = torch.cat([x, pad], dim=0)
        elif x.size(0) > max_len:
            x = x[:max_len]
        out.append(x)

    return out, max_len


def build_fake_news_collate_fn(
    bert_name: str = "bert-base-uncased",
    max_global_len: int = 128,
    max_seg_len: int = 64,
    max_dm_len: int = 64,
    audio_feat_dim: int = 768,
    video_feat_dim: int = 1408,
    default_audio_tokens: int = 64,
    default_video_tokens: int = 1,
):
    tokenizer = AutoTokenizer.from_pretrained(bert_name)

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch_video_id = [x["video_id"] for x in batch]
        batch_labels = []

        # -------------------------
        # global text
        # -------------------------
        global_texts = []
        for sample in batch:
            label = sample.get("label", None)
            if label is None:
                label = -1
            batch_labels.append(label)

            g = sample.get("global", {})
            global_texts.append(g.get("global_text", "") or "")

        global_inputs = tokenizer(
            global_texts,
            padding=True,
            truncation=True,
            max_length=max_global_len,
            return_tensors="pt",
        )

        # -------------------------
        # segments
        # 每个 sample 单独 tokenize，避免不同 sample 的 segment 数不同而难处理
        # -------------------------
        batch_segments = []

        for sample in batch:
            segments = sample.get("segments", [])
            if len(segments) == 0:
                segments = [{
                    "segment_text": "",
                    "danmaku_text": "",
                    "video_feat": torch.zeros(default_video_tokens, video_feat_dim, dtype=torch.float32),
                    "audio_tokens": torch.zeros(default_audio_tokens, audio_feat_dim, dtype=torch.float32),
                }]

            seg_texts = []
            dm_texts = []
            video_feat_list = []
            audio_list = []

            for s in segments:
                seg_texts.append((s.get("segment_text", "") or "").strip())
                dm_texts.append((s.get("danmaku_text", "") or "").strip())

                vf = s.get("video_feat", None)
                if vf is None or not isinstance(vf, torch.Tensor):
                    vf = torch.zeros(default_video_tokens, video_feat_dim, dtype=torch.float32)
                if vf.dim() == 1:
                    vf = vf.unsqueeze(0)
                if vf.dim() != 2:
                    vf = torch.zeros(default_video_tokens, video_feat_dim, dtype=torch.float32)

                af = s.get("audio_tokens", None)
                if af is None or not isinstance(af, torch.Tensor):
                    af = torch.zeros(default_audio_tokens, audio_feat_dim, dtype=torch.float32)
                if af.dim() == 1:
                    af = af.unsqueeze(0)
                if af.dim() != 2:
                    af = torch.zeros(default_audio_tokens, audio_feat_dim, dtype=torch.float32)

                video_feat_list.append(vf.float())
                audio_list.append(af.float())

            seg_inputs = tokenizer(
                seg_texts,
                padding=True,
                truncation=True,
                max_length=max_seg_len,
                return_tensors="pt",
            )

            dm_inputs = tokenizer(
                dm_texts,
                padding=True,
                truncation=True,
                max_length=max_dm_len,
                return_tensors="pt",
            )

            video_feat_list, _ = _pad_2d_list(
                video_feat_list,
                feat_dim=video_feat_dim,
                default_tokens=default_video_tokens,
            )
            audio_list, _ = _pad_2d_list(
                audio_list,
                feat_dim=audio_feat_dim,
                default_tokens=default_audio_tokens,
            )

            batch_segments.append({
                "seg_inputs": seg_inputs,                    # dict, [T, Ls]
                "dm_inputs": dm_inputs,                      # dict, [T, Ld]
                "video_feat": torch.stack(video_feat_list, dim=0),   # [T, Tv, Dv]
                "audio_feat": torch.stack(audio_list, dim=0),        # [T, Ta, Da]
            })

        return {
            "video_id": batch_video_id,
            "label": torch.tensor(batch_labels, dtype=torch.long),
            "global_inputs": global_inputs,         # dict, [B, Lg]
            "segments": batch_segments,             # list, len=B
        }

    return collate_fn