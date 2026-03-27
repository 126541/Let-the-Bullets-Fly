from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import FakeNewsDataset, build_fake_news_collate_fn
from src.models.fake_news_model import FakeNewsModel


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_cache_root", type=str, required=True)
    parser.add_argument("--test_cache_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--result_csv", type=str, default="./checkpoints/test_metrics_by_epoch.csv")

    parser.add_argument("--bert_name", type=str, default="bert-base-uncased")

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--test_batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)

    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--bert_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--audio_in_dim", type=int, default=768)
    parser.add_argument("--video_in_dim", type=int, default=1408)

    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_temporal_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--use_video", action="store_true")
    parser.add_argument("--use_audio", action="store_true")
    parser.add_argument("--use_segment_text", action="store_true")
    parser.add_argument("--use_global_text", action="store_true")

    parser.add_argument("--mask_ratio_rec", type=float, default=0.30)
    parser.add_argument("--mask_ratio_inv", type=float, default=0.30)

    parser.add_argument("--w_cls", type=float, default=1.0)
    parser.add_argument("--w_rec_video", type=float, default=0.05)
    parser.add_argument("--w_inv_video", type=float, default=0.05)
    parser.add_argument("--w_prior_video", type=float, default=0.01)
    parser.add_argument("--w_rec_audio", type=float, default=0.05)
    parser.add_argument("--w_inv_audio", type=float, default=0.05)
    parser.add_argument("--w_prior_audio", type=float, default=0.01)

    parser.add_argument("--w_cmcl", type=float, default=0.0)
    parser.add_argument("--cmcl_temperature", type=float, default=0.07)

    # new
    parser.add_argument("--w_video_similarity", type=float, default=0.0)
    parser.add_argument("--video_similarity_temperature", type=float, default=0.10)

    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--max_audio_tokens", type=int, default=64)
    parser.add_argument("--max_video_tokens", type=int, default=8)

    parser.add_argument("--max_global_len", type=int, default=128)
    parser.add_argument("--max_seg_len", type=int, default=64)
    parser.add_argument("--max_dm_len", type=int, default=64)

    parser.add_argument("--default_video_tokens", type=int, default=1)
    parser.add_argument("--default_audio_tokens", type=int, default=64)
    parser.add_argument("--default_text_tokens", type=int, default=1)

    parser.add_argument("--scheduler_type", type=str, default="cosine", choices=["none", "cosine", "step"])
    parser.add_argument("--scheduler_eta_min", type=float, default=1e-6)
    parser.add_argument("--scheduler_step_size", type=int, default=2)
    parser.add_argument("--scheduler_gamma", type=float, default=0.8)

    return parser.parse_args()


def _safe_item(x):
    if isinstance(x, torch.Tensor):
        if x.dim() > 0:
            x = x.mean()
        return float(x.detach().cpu().item())
    return float(x)


def build_optimizer(model: torch.nn.Module, args) -> AdamW:
    text_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("text_encoder"):
            text_params.append(param)
        else:
            other_params.append(param)

    param_groups = []

    if len(text_params) > 0:
        param_groups.append(
            {
                "params": text_params,
                "lr": args.bert_lr if args.bert_lr is not None else args.lr,
                "weight_decay": args.weight_decay,
            }
        )

    if len(other_params) > 0:
        param_groups.append(
            {
                "params": other_params,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            }
        )

    optimizer = AdamW(param_groups)
    return optimizer


def build_scheduler(optimizer: torch.optim.Optimizer, args):
    if args.scheduler_type == "none":
        return None

    if args.scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.scheduler_eta_min,
        )

    if args.scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.scheduler_step_size,
            gamma=args.scheduler_gamma,
        )

    raise ValueError(f"Unsupported scheduler_type: {args.scheduler_type}")


def print_current_lrs(optimizer: torch.optim.Optimizer):
    lrs = [group["lr"] for group in optimizer.param_groups]
    print(f"Current LRs: {lrs}")


def print_trainable_parameters(model: torch.nn.Module, max_lines: int = 200):
    trainable = []
    frozen = []

    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable.append((name, tuple(p.shape)))
        else:
            frozen.append((name, tuple(p.shape)))

    print("\n========== Trainable Parameters ==========")
    for name, shape in trainable[:max_lines]:
        print(f"[T] {name}  {shape}")
    if len(trainable) > max_lines:
        print(f"... ({len(trainable) - max_lines} more trainable params not shown)")
    print(f"Total trainable parameter tensors: {len(trainable)}")

    print("\n========== Frozen Parameters ==========")
    for name, shape in frozen[:max_lines]:
        print(f"[F] {name}  {shape}")
    if len(frozen) > max_lines:
        print(f"... ({len(frozen) - max_lines} more frozen params not shown)")
    print(f"Total frozen parameter tensors: {len(frozen)}")

    total_numel = sum(p.numel() for p in model.parameters())
    trainable_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_numel = total_numel - trainable_numel

    print("\n========== Parameter Counts ==========")
    print(f"Total params:      {total_numel:,}")
    print(f"Trainable params:  {trainable_numel:,}")
    print(f"Frozen params:     {frozen_numel:,}")
    print("======================================\n")


def unfreeze_all_parameters(model: torch.nn.Module):
    for _, p in model.named_parameters():
        p.requires_grad = True


def run_train_one_epoch(model, loader, optimizer, device, args):
    model.train()

    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_danmaku_enhanced = 0.0
    total_loss_cmcl = 0.0
    total_loss_video_similarity = 0.0

    total_pair_danmaku_text_video = 0.0
    total_pair_danmaku_text_audio = 0.0
    total_pair_danmaku_video_audio = 0.0

    total_correct = 0
    total_count = 0

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    pbar = tqdm(loader, desc="train")
    for batch in pbar:
        with torch.set_grad_enabled(True):
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(
                    batch=batch,
                    mask_ratio_rec=args.mask_ratio_rec,
                    mask_ratio_inv=args.mask_ratio_inv,
                    w_cls=args.w_cls,
                    w_rec_video=args.w_rec_video,
                    w_inv_video=args.w_inv_video,
                    w_prior_video=args.w_prior_video,
                    w_rec_audio=args.w_rec_audio,
                    w_inv_audio=args.w_inv_audio,
                    w_prior_audio=args.w_prior_audio,
                    w_cmcl=args.w_cmcl,
                    w_video_similarity=args.w_video_similarity,
                )

                loss = out["loss"]
                if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                    loss = loss.mean()

                loss_cls = out["loss_cls"]
                if isinstance(loss_cls, torch.Tensor) and loss_cls.dim() > 0:
                    loss_cls = loss_cls.mean()

                loss_danmaku_enhanced = out["loss_danmaku_enhanced"]
                if isinstance(loss_danmaku_enhanced, torch.Tensor) and loss_danmaku_enhanced.dim() > 0:
                    loss_danmaku_enhanced = loss_danmaku_enhanced.mean()

                loss_cmcl = out["loss_cross_modal_consistency"]
                if isinstance(loss_cmcl, torch.Tensor) and loss_cmcl.dim() > 0:
                    loss_cmcl = loss_cmcl.mean()

                loss_video_similarity = out["loss_video_similarity"]
                if isinstance(loss_video_similarity, torch.Tensor) and loss_video_similarity.dim() > 0:
                    loss_video_similarity = loss_video_similarity.mean()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()

            if args.grad_clip is not None and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

        labels = batch["label"].to(device)
        preds = out["pred_labels"]

        valid = labels >= 0
        if valid.any():
            batch_valid = int(valid.sum().item())
            total_correct += int((preds[valid] == labels[valid]).sum().item())
            total_count += batch_valid

            total_loss += float(loss.item()) * batch_valid
            total_loss_cls += float(loss_cls.item()) * batch_valid
            total_loss_danmaku_enhanced += float(loss_danmaku_enhanced.item()) * batch_valid
            total_loss_cmcl += float(loss_cmcl.item()) * batch_valid
            total_loss_video_similarity += float(loss_video_similarity.item()) * batch_valid

            total_pair_danmaku_text_video += _safe_item(out["loss_cmcl_danmaku_text_video"]) * batch_valid
            total_pair_danmaku_text_audio += _safe_item(out["loss_cmcl_danmaku_text_audio"]) * batch_valid
            total_pair_danmaku_video_audio += _safe_item(out["loss_cmcl_danmaku_video_audio"]) * batch_valid

        pbar.set_postfix(
            loss=f"{total_loss / max(total_count, 1):.4f}",
            cls=f"{total_loss_cls / max(total_count, 1):.4f}",
            vsim=f"{total_loss_video_similarity / max(total_count, 1):.4f}",
            acc=f"{total_correct / max(total_count, 1):.4f}",
        )

    return {
        "loss": total_loss / max(total_count, 1),
        "loss_cls": total_loss_cls / max(total_count, 1),
        "loss_danmaku_enhanced": total_loss_danmaku_enhanced / max(total_count, 1),
        "loss_cross_modal_consistency": total_loss_cmcl / max(total_count, 1),
        "loss_video_similarity": total_loss_video_similarity / max(total_count, 1),

        "loss_cmcl_danmaku_text_video": total_pair_danmaku_text_video / max(total_count, 1),
        "loss_cmcl_danmaku_text_audio": total_pair_danmaku_text_audio / max(total_count, 1),
        "loss_cmcl_danmaku_video_audio": total_pair_danmaku_video_audio / max(total_count, 1),

        "acc": total_correct / max(total_count, 1),
    }


def run_test_one_epoch(model, loader, device, args):
    model.eval()

    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_danmaku_enhanced = 0.0
    total_loss_cmcl = 0.0
    total_loss_video_similarity = 0.0

    total_pair_danmaku_text_video = 0.0
    total_pair_danmaku_text_audio = 0.0
    total_pair_danmaku_video_audio = 0.0

    total_count = 0

    all_labels = []
    all_preds = []
    all_prob1 = []

    pbar = tqdm(loader, desc="test")
    with torch.no_grad():
        for batch in pbar:
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(
                    batch=batch,
                    mask_ratio_rec=args.mask_ratio_rec,
                    mask_ratio_inv=args.mask_ratio_inv,
                    w_cls=args.w_cls,
                    w_rec_video=args.w_rec_video,
                    w_inv_video=args.w_inv_video,
                    w_prior_video=args.w_prior_video,
                    w_rec_audio=args.w_rec_audio,
                    w_inv_audio=args.w_inv_audio,
                    w_prior_audio=args.w_prior_audio,
                    w_cmcl=args.w_cmcl,
                    w_video_similarity=args.w_video_similarity,
                )

                loss = out["loss"]
                if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                    loss = loss.mean()

                loss_cls = out["loss_cls"]
                if isinstance(loss_cls, torch.Tensor) and loss_cls.dim() > 0:
                    loss_cls = loss_cls.mean()

                loss_danmaku_enhanced = out["loss_danmaku_enhanced"]
                if isinstance(loss_danmaku_enhanced, torch.Tensor) and loss_danmaku_enhanced.dim() > 0:
                    loss_danmaku_enhanced = loss_danmaku_enhanced.mean()

                loss_cmcl = out["loss_cross_modal_consistency"]
                if isinstance(loss_cmcl, torch.Tensor) and loss_cmcl.dim() > 0:
                    loss_cmcl = loss_cmcl.mean()

                loss_video_similarity = out["loss_video_similarity"]
                if isinstance(loss_video_similarity, torch.Tensor) and loss_video_similarity.dim() > 0:
                    loss_video_similarity = loss_video_similarity.mean()

            labels = batch["label"].to(device)
            preds = out["pred_labels"]
            probs = out["probs"]

            valid = labels >= 0
            if valid.any():
                valid_labels = labels[valid].detach().cpu().numpy()
                valid_preds = preds[valid].detach().cpu().numpy()
                valid_prob1 = probs[valid, 1].detach().cpu().numpy()

                all_labels.extend(valid_labels.tolist())
                all_preds.extend(valid_preds.tolist())
                all_prob1.extend(valid_prob1.tolist())

                batch_valid = int(valid.sum().item())
                total_count += batch_valid

                total_loss += float(loss.item()) * batch_valid
                total_loss_cls += float(loss_cls.item()) * batch_valid
                total_loss_danmaku_enhanced += float(loss_danmaku_enhanced.item()) * batch_valid
                total_loss_cmcl += float(loss_cmcl.item()) * batch_valid
                total_loss_video_similarity += float(loss_video_similarity.item()) * batch_valid

                total_pair_danmaku_text_video += _safe_item(out["loss_cmcl_danmaku_text_video"]) * batch_valid
                total_pair_danmaku_text_audio += _safe_item(out["loss_cmcl_danmaku_text_audio"]) * batch_valid
                total_pair_danmaku_video_audio += _safe_item(out["loss_cmcl_danmaku_video_audio"]) * batch_valid

            if total_count > 0:
                cur_acc = accuracy_score(all_labels, all_preds)
                pbar.set_postfix(
                    loss=f"{total_loss / total_count:.4f}",
                    cls=f"{total_loss_cls / total_count:.4f}",
                    vsim=f"{total_loss_video_similarity / total_count:.4f}",
                    acc=f"{cur_acc:.4f}",
                )

    if total_count == 0:
        return {
            "loss": 0.0,
            "loss_cls": 0.0,
            "loss_danmaku_enhanced": 0.0,
            "loss_cross_modal_consistency": 0.0,
            "loss_video_similarity": 0.0,
            "loss_cmcl_danmaku_text_video": 0.0,
            "loss_cmcl_danmaku_text_audio": 0.0,
            "loss_cmcl_danmaku_video_audio": 0.0,
            "acc": 0.0,
            "f1": 0.0,
            "f1_label_0": 0.0,
            "f1_label_1": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "auc": 0.0,
        }

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob1 = np.array(all_prob1)

    test_loss = total_loss / total_count
    test_loss_cls = total_loss_cls / total_count
    test_loss_danmaku_enhanced = total_loss_danmaku_enhanced / total_count
    test_loss_cmcl = total_loss_cmcl / total_count
    test_loss_video_similarity = total_loss_video_similarity / total_count

    test_acc = accuracy_score(y_true, y_pred)
    test_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    f1_per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    f1_label_0 = float(f1_per_class[0]) if len(f1_per_class) > 0 else 0.0
    f1_label_1 = float(f1_per_class[1]) if len(f1_per_class) > 1 else 0.0

    test_recall = recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    test_precision = precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)

    try:
        test_auc = roc_auc_score(y_true, y_prob1)
    except Exception:
        test_auc = 0.0

    return {
        "loss": float(test_loss),
        "loss_cls": float(test_loss_cls),
        "loss_danmaku_enhanced": float(test_loss_danmaku_enhanced),
        "loss_cross_modal_consistency": float(test_loss_cmcl),
        "loss_video_similarity": float(test_loss_video_similarity),

        "loss_cmcl_danmaku_text_video": float(total_pair_danmaku_text_video / total_count),
        "loss_cmcl_danmaku_text_audio": float(total_pair_danmaku_text_audio / total_count),
        "loss_cmcl_danmaku_video_audio": float(total_pair_danmaku_video_audio / total_count),

        "acc": float(test_acc),
        "f1": float(test_f1),
        "f1_label_0": float(f1_label_0),
        "f1_label_1": float(f1_label_1),
        "recall": float(test_recall),
        "precision": float(test_precision),
        "auc": float(test_auc),
    }


def append_metrics_to_csv(csv_path: str, row: dict):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = csv_path.exists()
    fieldnames = [
        "epoch",
        "test_loss",
        "test_loss_cls",
        "test_loss_video_similarity",
        "test_acc",
        "test_macro_f1",
        "test_f1_label_0",
        "test_f1_label_1",
        "test_recall",
        "test_precision",
        "test_auc",
    ]

    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def is_better_by_test(cur_metrics: dict, best_metrics: dict | None) -> bool:
    if best_metrics is None:
        return True

    cur_f1 = cur_metrics["f1"]
    cur_acc = cur_metrics["acc"]
    cur_loss_cls = cur_metrics["loss_cls"]

    best_f1 = best_metrics["f1"]
    best_acc = best_metrics["acc"]
    best_loss_cls = best_metrics["loss_cls"]

    if cur_f1 > best_f1:
        return True
    if cur_f1 == best_f1 and cur_acc > best_acc:
        return True
    if cur_f1 == best_f1 and cur_acc == best_acc and cur_loss_cls < best_loss_cls:
        return True
    return False


def build_loader(dataset, batch_size, shuffle, args):
    collate_fn = build_fake_news_collate_fn(
        bert_name=args.bert_name,
        max_global_len=args.max_global_len,
        max_seg_len=args.max_seg_len,
        max_dm_len=args.max_dm_len,
        audio_feat_dim=args.audio_in_dim,
        video_feat_dim=args.video_in_dim,
        default_audio_tokens=args.default_audio_tokens,
        default_video_tokens=args.default_video_tokens,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = FakeNewsDataset(
        cache_root=args.train_cache_root,
        default_video_tokens=args.default_video_tokens,
        default_video_feat_dim=args.video_in_dim,
        default_audio_tokens=args.default_audio_tokens,
        default_audio_feat_dim=args.audio_in_dim,
        default_text_tokens=args.default_text_tokens,
        default_text_feat_dim=768,
    )
    test_dataset = FakeNewsDataset(
        cache_root=args.test_cache_root,
        default_video_tokens=args.default_video_tokens,
        default_video_feat_dim=args.video_in_dim,
        default_audio_tokens=args.default_audio_tokens,
        default_audio_feat_dim=args.audio_in_dim,
        default_text_tokens=args.default_text_tokens,
        default_text_feat_dim=768,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")
    print(f"Main LR: {args.lr}")
    print(f"BERT LR: {args.bert_lr}")
    print(f"Scheduler: {args.scheduler_type}")
    print(f"CMCL weight: {args.w_cmcl}")
    print(f"Video similarity weight: {args.w_video_similarity}")
    print(f"CMCL temperature: {args.cmcl_temperature}")
    print(f"Video similarity temperature: {args.video_similarity_temperature}")
    print(f"Grad clip: {args.grad_clip}")
    print(f"Video dim: {args.video_in_dim}")
    print(f"Audio dim: {args.audio_in_dim}")
    print(f"BERT name: {args.bert_name}")
    print(f"Dropout: {args.dropout}")
    print(f"Max global len: {args.max_global_len}")
    print(f"Max seg len: {args.max_seg_len}")
    print(f"Max dm len: {args.max_dm_len}")

    train_loader = build_loader(train_dataset, args.batch_size, True, args)
    test_loader = build_loader(test_dataset, args.test_batch_size, False, args)

    model = FakeNewsModel(
        bert_name=args.bert_name,
        d_model=args.d_model,
        nhead=args.nhead,
        num_temporal_layers=args.num_temporal_layers,
        use_video=args.use_video,
        use_audio=args.use_audio,
        use_segment_text=args.use_segment_text,
        use_global_text=args.use_global_text,
        audio_in_dim=args.audio_in_dim,
        video_in_dim=args.video_in_dim,
        dropout=args.dropout,
        freeze_text_encoder=False,
        max_audio_tokens=args.max_audio_tokens,
        max_video_tokens=args.max_video_tokens,
        cmcl_temperature=args.cmcl_temperature,
        video_similarity_temperature=args.video_similarity_temperature,
    ).to(device)

    unfreeze_all_parameters(model)
    print_trainable_parameters(model)

    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)

    with open(Path(args.save_dir) / "train_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    best_test_metrics = None
    best_epoch = -1

    result_csv_path = Path(args.result_csv)
    if result_csv_path.exists():
        result_csv_path.unlink()

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")
        print_current_lrs(optimizer)

        train_metrics = run_train_one_epoch(model, train_loader, optimizer, device, args)
        print("[Train]", train_metrics)

        test_metrics = run_test_one_epoch(model, test_loader, device, args)
        print("[Test]", test_metrics)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "args": vars(args),
        }

        torch.save(ckpt, Path(args.save_dir) / "last.pt")

        if is_better_by_test(test_metrics, best_test_metrics):
            best_test_metrics = dict(test_metrics)
            best_epoch = epoch

            torch.save(ckpt, Path(args.save_dir) / "best.pt")
            print(
                f"Saved best checkpoint by TEST macro-f1. "
                f"epoch={best_epoch}, "
                f"test_f1={best_test_metrics['f1']:.4f}, "
                f"test_acc={best_test_metrics['acc']:.4f}, "
                f"test_loss_cls={best_test_metrics['loss_cls']:.4f}"
            )

        append_metrics_to_csv(
            args.result_csv,
            {
                "epoch": epoch,
                "test_loss": test_metrics["loss"],
                "test_loss_cls": test_metrics["loss_cls"],
                "test_loss_video_similarity": test_metrics["loss_video_similarity"],
                "test_acc": test_metrics["acc"],
                "test_macro_f1": test_metrics["f1"],
                "test_f1_label_0": test_metrics["f1_label_0"],
                "test_f1_label_1": test_metrics["f1_label_1"],
                "test_recall": test_metrics["recall"],
                "test_precision": test_metrics["precision"],
                "test_auc": test_metrics["auc"],
            },
        )

        if scheduler is not None:
            scheduler.step()

    if best_test_metrics is None:
        print("\nTraining finished, but no best checkpoint was selected.")
    else:
        print(
            f"\nTraining finished. "
            f"Best checkpoint selected by TEST macro-f1 at epoch {best_epoch}."
        )
        print(
            f"Best-TEST metrics: "
            f"macro_f1={best_test_metrics['f1']:.4f}, "
            f"acc={best_test_metrics['acc']:.4f}, "
            f"loss_cls={best_test_metrics['loss_cls']:.4f}, "
            f"loss_video_similarity={best_test_metrics['loss_video_similarity']:.4f}, "
            f"auc={best_test_metrics['auc']:.4f}"
        )

    print(f"Per-epoch test metrics saved to: {args.result_csv}")


if __name__ == "__main__":
    main()