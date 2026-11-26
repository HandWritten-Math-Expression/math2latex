"""
Training script for Math2LaTeX.

Implements:
- Teacher-forcing training with shifted input/label targets
- Label smoothing and cross-entropy loss (ignoring PAD_ID)
- Mixed precision training (AMP) on CUDA devices
- AdamW optimizer with warmup + cosine scheduling
- Memory padding mask support via original image widths
- Validation evaluation (loss + ExpRate exact match metric)
- Robust checkpoint saving & resumption
- Overfit mode (--overfit_n N) for fast verification on toy batches
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import time
import pickle
import logging
import argparse
from typing import Dict, Any, Optional, Tuple, List

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.math2latex import Math2LaTeX
from data.dataset import CROHMEDataset, create_dataloader, collate_fn
from data.vocab import Vocabulary, PAD_ID, SOS_ID, EOS_ID
from data.normalize_latex import normalize_latex
from utils.metrics import compute_exprate

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Learning Rate Scheduler with Warmup
# ---------------------------------------------------------------------------

def create_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    eta_min: float = 1e-6,
    base_lr: float = 3e-4,
    scheduler_type: str = "cosine_warm_restarts",
    T_0_epochs: int = 30,
    steps_per_epoch: int = 1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Builds a learning rate scheduler with linear warmup followed by cosine decay."""
    min_lr_ratio = max(1e-7, eta_min / base_lr)

    if scheduler_type == "cosine_warm_restarts":
        T_0_steps = max(1, T_0_epochs * steps_per_epoch)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            # Cosine warm restarts after warmup
            step_since_warmup = step - warmup_steps
            cycle = step_since_warmup % T_0_steps
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * cycle / T_0_steps))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    else:
        # Standard cosine decay to total_steps
        decay_steps = max(1, total_steps - warmup_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Validation Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_epoch(
    model: Math2LaTeX,
    val_loader: DataLoader,
    criterion: nn.Module,
    vocab: Vocabulary,
    device: torch.device,
    max_decode_len: int = 200,
    max_eval_samples: int = 200,
) -> Tuple[float, float]:
    """Evaluates validation loss and ExpRate (exact match recognition rate)."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    all_preds: List[str] = []
    all_targets: List[str] = []

    samples_decoded = 0

    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        token_ids = batch["token_ids"].to(device, non_blocking=True)
        widths = batch["widths"].to(device, non_blocking=True)
        raw_labels = batch["labels"]

        # Shift convention:
        #   tgt_input: SOS..token_{T-1} (shifted right)
        #   tgt_label: token_1..EOS
        tgt_input = token_ids[:, :-1]
        tgt_label = token_ids[:, 1:]

        logits, _ = model(images, tgt_input, widths=widths)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_label.reshape(-1),
        )

        n_tokens = (tgt_label != PAD_ID).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

        # Greedy decode a subset to compute ExpRate without taking too long
        if samples_decoded < max_eval_samples:
            to_decode = min(images.size(0), max_eval_samples - samples_decoded)
            gen_ids = model.greedy_decode(
                images[:to_decode],
                widths=widths[:to_decode],
                max_len=max_decode_len,
            )

            for i in range(to_decode):
                pred_str = vocab.decode(gen_ids[i].tolist())
                all_preds.append(normalize_latex(pred_str))
                all_targets.append(normalize_latex(raw_labels[i]))

            samples_decoded += to_decode

    avg_loss = total_loss / max(1, total_tokens)
    exprate = compute_exprate(all_preds, all_targets) if all_preds else 0.0
    return avg_loss, exprate


# ---------------------------------------------------------------------------
# Checkpoint Helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    save_path: str,
    epoch: int,
    global_step: int,
    model: Math2LaTeX,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.cuda.amp.GradScaler],
    val_loss: float,
    exprate: float,
    config: Dict[str, Any],
) -> None:
    """Saves complete checkpoint dictionary."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "val_loss": val_loss,
        "exprate": exprate,
        "config": config,
    }
    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved to {save_path} (epoch {epoch}, exprate {exprate:.4f})")


def load_checkpoint(
    checkpoint_path: str,
    model: Math2LaTeX,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, int, float, float]:
    """Loads a checkpoint, restoring model and training states."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    logger.info(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = checkpoint.get("epoch", 0) + 1
    global_step = checkpoint.get("global_step", 0)
    val_loss = checkpoint.get("val_loss", float("inf"))
    exprate = checkpoint.get("exprate", 0.0)

    logger.info(
        f"Resumed from epoch {start_epoch - 1} (step {global_step}), "
        f"val_loss={val_loss:.4f}, exprate={exprate:.4f}"
    )
    return start_epoch, global_step, val_loss, exprate


# ---------------------------------------------------------------------------
# Main Training Routine
# ---------------------------------------------------------------------------

def train(
    config_path: str,
    resume_path: Optional[str] = None,
    overfit_n: Optional[int] = None,
    override_epochs: Optional[int] = None,
    device_str: Optional[str] = None,
) -> Math2LaTeX:
    """Main training function."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    cfg_data = config["data"]
    cfg_model = config["model"]
    cfg_train = config["training"]
    cfg_inf = config.get("inference", {})
    cfg_ckpt = config.get("checkpoint", {})

    # Determine device
    if device_str:
        device = torch.device(device_str)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using compute device: {device}")

    # Set random seed
    torch.manual_seed(42)

    # 1. Load Data / Vocabulary
    cache_dir = cfg_data["cache_dir"]
    vocab_path = os.path.join(cache_dir, "vocab.json")
    train_pkl = os.path.join(cache_dir, "train.pkl")
    val_pkl = os.path.join(cache_dir, "val.pkl")

    if not os.path.exists(vocab_path) or not os.path.exists(train_pkl):
        raise FileNotFoundError(
            f"Cached dataset files not found in {cache_dir}. "
            "Please run `python scripts/cache_dataset.py` first."
        )

    vocab = Vocabulary.load(vocab_path)
    logger.info(f"Loaded vocabulary size: {len(vocab)}")

    with open(train_pkl, "rb") as f:
        train_samples = pickle.load(f)

    if os.path.exists(val_pkl):
        with open(val_pkl, "rb") as f:
            val_samples = pickle.load(f)
    else:
        logger.warning("val.pkl not found, using small split from train_samples")
        val_samples = train_samples[-min(200, len(train_samples)):]
        train_samples = train_samples[:-len(val_samples)]

    # Overfit mode handling
    if overfit_n is not None and overfit_n > 0:
        logger.info(f"=== OVERFIT MODE: using first {overfit_n} samples ===")
        train_samples = train_samples[:overfit_n]
        val_samples = train_samples
        batch_size = min(overfit_n, cfg_train["batch_size"])
        epochs = override_epochs or 300
        num_workers = 0
        augment = False
        cfg_train["warmup_steps"] = 10
        cfg_train["learning_rate"] = 1e-3
        cfg_train["label_smoothing"] = 0.0
        cfg_model["dropout"] = 0.0
        cfg_ckpt["save_every_epoch"] = False
    else:
        batch_size = cfg_train["batch_size"]
        epochs = override_epochs or cfg_train["epochs"]
        num_workers = cfg_data.get("num_workers", 4)
        augment = cfg_train.get("augment", True)

    # Build DataLoaders
    train_loader = create_dataloader(
        samples=train_samples,
        vocab=vocab,
        batch_size=batch_size,
        height=cfg_data.get("height", 128),
        max_seq_len=cfg_data.get("max_seq_len", 200),
        augment=augment,
        shuffle=True,
        num_workers=num_workers,
        num_buckets=cfg_train.get("num_buckets", 10),
    )

    val_loader = create_dataloader(
        samples=val_samples,
        vocab=vocab,
        batch_size=batch_size,
        height=cfg_data.get("height", 128),
        max_seq_len=cfg_data.get("max_seq_len", 200),
        augment=False,
        shuffle=False,
        num_workers=num_workers,
        num_buckets=cfg_train.get("num_buckets", 10),
    )

    # 2. Build Model
    model = Math2LaTeX.from_config(config, vocab_size=len(vocab)).to(device)
    param_counts = model.count_parameters()
    logger.info(
        f"Model parameters: Encoder={param_counts['encoder']:,}, "
        f"Decoder={param_counts['decoder']:,}, Total={param_counts['total']:,}"
    )

    # 3. Criterion with Label Smoothing & ignore_index=PAD_ID
    label_smoothing = cfg_train.get("label_smoothing", 0.1)
    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID,
        label_smoothing=label_smoothing,
    )

    # 4. Optimizer & Scaler
    learning_rate = float(cfg_train.get("learning_rate", 3e-4))
    weight_decay = float(cfg_train.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    use_amp = cfg_train.get("use_amp", False) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 5. Scheduler
    warmup_steps = cfg_train.get("warmup_steps", 500)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    scheduler = create_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        eta_min=float(cfg_train.get("eta_min", 1e-6)),
        base_lr=learning_rate,
        scheduler_type=cfg_train.get("scheduler", "cosine_warm_restarts"),
        T_0_epochs=cfg_train.get("T_0", 30),
        steps_per_epoch=steps_per_epoch,
    )

    # 6. Resume if requested
    start_epoch = 0
    global_step = 0
    best_exprate = -1.0
    save_dir = cfg_ckpt.get("save_dir", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    resume_target = resume_path or cfg_ckpt.get("resume")
    if resume_target:
        start_epoch, global_step, _, best_exprate = load_checkpoint(
            checkpoint_path=resume_target,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )

    # 7. Training Loop
    gradient_clip = cfg_train.get("gradient_clip", 1.0)
    save_every_epoch = cfg_ckpt.get("save_every_epoch", True)
    max_decode_len = cfg_inf.get("max_decode_len", 200)

    logger.info(f"Starting training: {epochs} epochs, {len(train_loader)} batches/epoch")

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            images = batch["images"].to(device, non_blocking=True)
            token_ids = batch["token_ids"].to(device, non_blocking=True)
            widths = batch["widths"].to(device, non_blocking=True)

            # Shift convention:
            #   tgt_input: SOS..token_{T-1}
            #   tgt_label: token_1..EOS
            tgt_input = token_ids[:, :-1]
            tgt_label = token_ids[:, 1:]

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, _ = model(images, tgt_input, widths=widths)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_label.reshape(-1),
                )

            scaler.scale(loss).backward()

            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            n_tok = (tgt_label != PAD_ID).sum().item()
            epoch_loss += loss.item() * n_tok
            epoch_tokens += n_tok
            global_step += 1

            if step > 0 and step % 50 == 0:
                curr_lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Epoch {epoch:3d} [{step:4d}/{len(train_loader):4d}] | "
                    f"Loss: {loss.item():.4f} | LR: {curr_lr:.2e}"
                )

        elapsed = time.time() - t0
        avg_train_loss = epoch_loss / max(1, epoch_tokens)

        # Validation
        val_loss, exprate = evaluate_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            vocab=vocab,
            device=device,
            max_decode_len=max_decode_len,
        )

        logger.info(
            f"--> Epoch {epoch:3d} Complete in {elapsed:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"ExpRate: {exprate * 100:.2f}%"
        )

        # Save latest checkpoint
        latest_path = os.path.join(save_dir, "latest.pt")
        save_checkpoint(
            save_path=latest_path,
            epoch=epoch,
            global_step=global_step,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            val_loss=val_loss,
            exprate=exprate,
            config=config,
        )

        # Save best checkpoint
        if exprate > best_exprate:
            best_exprate = exprate
            best_path = os.path.join(save_dir, "best.pt")
            save_checkpoint(
                save_path=best_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                val_loss=val_loss,
                exprate=exprate,
                config=config,
            )

        # Save per-epoch checkpoint if requested
        if save_every_epoch:
            epoch_path = os.path.join(save_dir, f"epoch_{epoch:03d}.pt")
            save_checkpoint(
                save_path=epoch_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                val_loss=val_loss,
                exprate=exprate,
                config=config,
            )

    logger.info("Training complete!")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Math2LaTeX model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training YAML configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--overfit_n",
        type=int,
        default=None,
        help="Number of samples to overfit on (smoke testing mode).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total epochs from config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda', 'mps', 'cpu').",
    )
    args = parser.parse_args()

    train(
        config_path=args.config,
        resume_path=args.resume,
        overfit_n=args.overfit_n,
        override_epochs=args.epochs,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
