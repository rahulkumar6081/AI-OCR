"""
train.py — Training Loop with Loss & Metrics Curve Saving
==========================================================

"""

import os
import json
import yaml
import torch
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

from data_loader import build_dataloaders
from model import HierarchicalDocumentClassifier

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

LABEL_NAMES = ["letter", "form", "email", "resume"]


# ══════════════════════════════════════════════════════════════════
# TRAINING HISTORY TRACKER
# ══════════════════════════════════════════════════════════════════

class TrainingHistory:
    """
    Lightweight container that accumulates all training signals and
    can save them as JSON + publication-quality PNG plots.

    Tracked series
    ──────────────
    train_loss_steps   : global step index for each train loss point
    train_loss_values  : raw per-step train loss (before smoothing)
    train_loss_smooth  : EMA-smoothed train loss (alpha=0.9)

    eval_steps         : global step at each validation checkpoint
    val_loss           : validation loss at each checkpoint
    val_micro_f1       : val micro-F1 at each checkpoint
    val_macro_f1       : val macro-F1 at each checkpoint
    val_hamming        : val hamming loss at each checkpoint
    val_f1_<class>     : per-class F1 for each of the 4 target labels

    epoch_boundaries   : global step where each epoch ended
                         (drawn as vertical dashed lines on plots)

    """

    EMA_ALPHA = 0.9   # smoothing factor for train loss

    def __init__(self):
        self.train_loss_steps:  List[int]   = []
        self.train_loss_values: List[float] = []
        self.train_loss_smooth: List[float] = []
        self._ema_state: Optional[float]    = None   # running EMA state

        self.eval_steps:   List[int]   = []
        self.val_loss:     List[float] = []
        self.val_micro_f1: List[float] = []
        self.val_macro_f1: List[float] = []
        self.val_hamming:  List[float] = []
        self.val_f1:       Dict[str, List[float]] = defaultdict(list)  # per-class

        self.epoch_boundaries: List[int] = []   # step index at each epoch end

    # ── Recording helpers ─────────────────────────────────────────

    def record_train_loss(self, step: int, loss: float):
        """Record one raw train loss value and update EMA."""
        self.train_loss_steps.append(step)
        self.train_loss_values.append(loss)

        # Exponential moving average
        if self._ema_state is None:
            self._ema_state = loss         # initialise on first call
        else:
            self._ema_state = (
                self.EMA_ALPHA * self._ema_state
                + (1 - self.EMA_ALPHA) * loss
            )
        self.train_loss_smooth.append(self._ema_state)

    def record_eval(self, step: int, metrics: Dict[str, float]):
        """Record all validation metrics returned by evaluate()."""
        self.eval_steps.append(step)
        self.val_loss.append(metrics["loss"])
        self.val_micro_f1.append(metrics["micro_f1"])
        self.val_macro_f1.append(metrics["macro_f1"])
        self.val_hamming.append(metrics["hamming"])
        for name in LABEL_NAMES:
            self.val_f1[name].append(metrics.get(f"f1_{name}", 0.0))

    def record_epoch_end(self, step: int):
        """Mark the global step where an epoch ended (for vertical lines)."""
        self.epoch_boundaries.append(step)

    # ── Serialise to JSON ─────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "train": {
                "steps":  self.train_loss_steps,
                "loss_raw":    self.train_loss_values,
                "loss_smooth": self.train_loss_smooth,
            },
            "eval": {
                "steps":    self.eval_steps,
                "loss":     self.val_loss,
                "micro_f1": self.val_micro_f1,
                "macro_f1": self.val_macro_f1,
                "hamming":  self.val_hamming,
                "per_class_f1": dict(self.val_f1),
            },
            "epoch_boundaries": self.epoch_boundaries,
        }

    def save_json(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"  Training history JSON → {path}")


# ══════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════

def plot_training_curves(history: TrainingHistory, output_dir: Path):
    """
    Produce and save two PNG files:
      1. loss_curve.png     — train loss (raw + smoothed) + val loss
      2. metrics_curve.png  — val Micro-F1, Macro-F1, Hamming, per-class F1

    Design choices:
      • Grid lines (alpha=0.3): subtle reference without clutter.
      • Shaded region on train loss: shows raw variance around the EMA.
      • Vertical dashed epoch lines: immediately shows per-epoch trends.
      • Legend outside plot area: never obscures data.
      • 150 dpi: sharp on screen and when embedded in a PDF report.
    """
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    steps_train = history.train_loss_steps
    steps_eval  = history.eval_steps
    boundaries  = history.epoch_boundaries

    # ── Helper: draw epoch boundary lines ─────────────────────────
    def _draw_epoch_lines(ax, boundaries, ymin, ymax):
        for i, s in enumerate(boundaries):
            ax.axvline(
                x=s, color="gray", linestyle="--",
                linewidth=0.8, alpha=0.6,
                label="Epoch end" if i == 0 else None,
            )

    # ═══════════════════════════════════════════════════════════════
    # FIGURE 1 — LOSS CURVE
    # ═══════════════════════════════════════════════════════════════
    fig1, ax = plt.subplots(figsize=(10, 5))

    if steps_train:
        raw    = np.array(history.train_loss_values)
        smooth = np.array(history.train_loss_smooth)

        # Shaded raw variance band (raw ± 0) — fill between raw and smooth
        ax.fill_between(
            steps_train, raw, smooth,
            alpha=0.15, color="#2196F3", label="Train loss (raw)"
        )
        ax.plot(
            steps_train, smooth,
            color="#2196F3", linewidth=2.0,
            label=f"Train loss (EMA α={TrainingHistory.EMA_ALPHA})"
        )

    if steps_eval and history.val_loss:
        ax.plot(
            steps_eval, history.val_loss,
            color="#F44336", linewidth=2.0,
            marker="o", markersize=5,
            label="Val loss"
        )

    # Epoch boundary lines
    if steps_train or steps_eval:
        all_y = (history.train_loss_values or [0]) + (history.val_loss or [0])
        _draw_epoch_lines(ax, boundaries, min(all_y) * 0.95, max(all_y) * 1.05)

    ax.set_xlabel("Global Gradient Step", fontsize=12)
    ax.set_ylabel("Loss (Asymmetric Focal Loss)", fontsize=12)
    ax.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    fig1.tight_layout()

    loss_path = plots_dir / "loss_curve.png"
    fig1.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    logger.info(f"  Loss curve saved     → {loss_path}")

    # ═══════════════════════════════════════════════════════════════
    # FIGURE 2 — METRICS CURVE  (2-panel layout)
    # Panel A (top):    Micro-F1, Macro-F1, Hamming Loss
    # Panel B (bottom): Per-class F1 for all 4 labels
    # ═══════════════════════════════════════════════════════════════
    fig2 = plt.figure(figsize=(12, 9))
    gs   = gridspec.GridSpec(2, 1, figure=fig2, hspace=0.45)

    # ── Panel A: aggregate metrics ────────────────────────────────
    ax_a = fig2.add_subplot(gs[0])

    if steps_eval:
        ax_a.plot(
            steps_eval, history.val_micro_f1,
            color="#4CAF50", linewidth=2.2, marker="o", markersize=5,
            label="Micro-F1 (primary)"
        )
        ax_a.plot(
            steps_eval, history.val_macro_f1,
            color="#FF9800", linewidth=2.0, marker="s", markersize=5,
            linestyle="--", label="Macro-F1"
        )
        ax_a.plot(
            steps_eval, history.val_hamming,
            color="#9C27B0", linewidth=1.8, marker="^", markersize=5,
            linestyle=":", label="Hamming Loss (↓ better)"
        )

        # Annotate best micro-F1
        best_idx = int(np.argmax(history.val_micro_f1))
        best_val = history.val_micro_f1[best_idx]
        ax_a.annotate(
            f"Best: {best_val:.4f}",
            xy=(steps_eval[best_idx], best_val),
            xytext=(steps_eval[best_idx], best_val + 0.03),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
            ha="center",
        )

        _draw_epoch_lines(ax_a, boundaries, 0, 1)

    ax_a.set_xlabel("Global Gradient Step", fontsize=11)
    ax_a.set_ylabel("Score", fontsize=11)
    ax_a.set_title("Validation Aggregate Metrics", fontsize=12, fontweight="bold")
    ax_a.set_ylim(0, 1.05)
    ax_a.grid(True, alpha=0.3, linestyle="--")
    ax_a.legend(loc="lower right", fontsize=10, framealpha=0.9)

    # ── Panel B: per-class F1 ─────────────────────────────────────
    ax_b = fig2.add_subplot(gs[1])

    # Distinct colours + line styles for the 4 classes
    class_styles = {
        "letter": dict(color="#E91E63", linestyle="-",  marker="o"),
        "form":   dict(color="#2196F3", linestyle="--", marker="s"),
        "email":  dict(color="#FF9800", linestyle="-.", marker="^"),
        "resume": dict(color="#4CAF50", linestyle=":",  marker="D"),
    }

    if steps_eval:
        for name in LABEL_NAMES:
            f1_vals = history.val_f1.get(name, [])
            if f1_vals:
                ax_b.plot(
                    steps_eval, f1_vals,
                    linewidth=2.0, markersize=5,
                    label=f"F1 — {name}",
                    **class_styles[name],
                )

        _draw_epoch_lines(ax_b, boundaries, 0, 1)

    ax_b.set_xlabel("Global Gradient Step", fontsize=11)
    ax_b.set_ylabel("F1 Score", fontsize=11)
    ax_b.set_title("Per-Class Validation F1 Score", fontsize=12, fontweight="bold")
    ax_b.set_ylim(0, 1.05)
    ax_b.grid(True, alpha=0.3, linestyle="--")
    ax_b.legend(loc="lower right", fontsize=10, framealpha=0.9)

    metrics_path = plots_dir / "metrics_curve.png"
    fig2.savefig(metrics_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    logger.info(f"  Metrics curve saved  → {metrics_path}")

    return loss_path, metrics_path


# ══════════════════════════════════════════════════════════════════
# OPTIMIZER & SCHEDULER
# ══════════════════════════════════════════════════════════════════

def build_optimizer_and_scheduler(
    model: HierarchicalDocumentClassifier,
    config: dict,
    total_steps: int,
) -> Tuple[torch.optim.Optimizer, object]:
    """
    AdamW with layer-wise learning rates + cosine warmup schedule.

    WHY differential LR?
      LayoutLMv3 backbone already encodes rich document representations
      from pre-training. A small LR (2e-5) fine-tunes it gently.
      The aggregator + classifier head are randomly initialized and
      need a larger LR (1e-4) to train from scratch in the same steps.
    """
    base_lr = config["training"]["learning_rate"]
    wd      = config["training"]["weight_decay"]

    backbone_params = list(model.layoutlmv3.parameters())
    head_params = (
        list(model.aggregator.parameters()) +
        list(model.classifier.parameters())
    )

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": base_lr,     "name": "backbone"},
            {"params": head_params,     "lr": base_lr * 5, "name": "head"},
        ],
        weight_decay=wd,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    warmup_steps = int(total_steps * config["training"]["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    logger.info(
        f"Optimizer: AdamW | backbone_lr={base_lr} | head_lr={base_lr*5} | "
        f"warmup={warmup_steps} | total={total_steps} steps"
    )
    return optimizer, scheduler


# ══════════════════════════════════════════════════════════════════
# STEP-BASED EVALUATION
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(
    model: HierarchicalDocumentClassifier,
    loader,
    device: torch.device,
    max_steps: Optional[int] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Run validation over at most `max_steps` streaming batches.
    Returns a metrics dict that TrainingHistory.record_eval() can consume.
    """
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_steps    = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False, total=max_steps):
        if max_steps is not None and n_steps >= max_steps:
            break

        batch = {k: v.to(device) for k, v in batch.items()}
        loss, logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            bbox=batch["bbox"],
            pixel_values=batch["pixel_values"],
            num_chunks=batch["num_chunks"],
            labels=batch["labels"],
        )
        total_loss += loss.item()
        probs  = torch.sigmoid(logits)
        preds  = (probs >= threshold).int().cpu().numpy()
        labels = batch["labels"].int().cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels)
        n_steps += 1

    all_preds  = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    micro_f1  = f1_score(all_labels, all_preds, average="micro", zero_division=0)
    macro_f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class = f1_score(all_labels, all_preds, average=None,    zero_division=0)
    hamming   = float(np.mean(all_preds != all_labels))
    avg_loss  = total_loss / max(n_steps, 1)

    metrics = {
        "loss":     avg_loss,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "hamming":  hamming,
    }
    for i, name in enumerate(LABEL_NAMES):
        metrics[f"f1_{name}"] = float(per_class[i]) if i < len(per_class) else 0.0

    return metrics


# ══════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════

def train(config: dict) -> HierarchicalDocumentClassifier:
    torch.manual_seed(config["training"]["seed"])
    np.random.seed(config["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # ── Streaming DataLoaders ────────────────────────────────────────
    train_loader, val_loader, _, steps_per_epoch = build_dataloaders(config)
    train_steps = steps_per_epoch["train"]
    val_steps   = steps_per_epoch["val"]

    # ── Model ────────────────────────────────────────────────────────
    model = HierarchicalDocumentClassifier(config)
    model = model.to(device)

    # ── Optimizer & Scheduler ────────────────────────────────────────
    epochs    = config["training"]["epochs"]
    acc_steps = config["training"]["gradient_accumulation_steps"]
    total_steps = (train_steps // acc_steps) * epochs
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    # ── Mixed Precision ──────────────────────────────────────────────
    use_fp16 = config["training"]["fp16"] and torch.cuda.is_available()
    scaler   = GradScaler(enabled=use_fp16)

    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── History tracker ──────────────────────────────────────────────
    # Instantiated once; accumulates records across ALL epochs
    history = TrainingHistory()

    best_micro_f1 = 0.0
    global_step   = 0

    # ════════════════════════════════════════════════════════════════
    # EPOCH LOOP
    # ════════════════════════════════════════════════════════════════
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss    = 0.0
        step_in_epoch = 0
        optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{epochs}",
            total=train_steps,
        )

        for step, batch in enumerate(pbar):
            if step >= train_steps:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            # ── Forward ──────────────────────────────────────────────
            with autocast(device_type=str(device),enabled=use_fp16):
                loss, _ = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    bbox=batch["bbox"],
                    pixel_values=batch["pixel_values"],
                    num_chunks=batch["num_chunks"],
                    labels=batch["labels"],
                )
                loss = loss / acc_steps

            scaler.scale(loss).backward()

            # ── Optimizer step ────────────────────────────────────────
            if (step + 1) % acc_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["training"]["max_grad_norm"]
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            step_in_epoch += 1
            raw_loss = loss.item() * acc_steps   # unscale for logging
            epoch_loss += raw_loss

            # ── Record train loss every optimizer step ────────────────
            # We record at optimizer steps (not micro-steps) so the x-axis
            # of loss_curve.png aligns with the eval checkpoints on the
            # same x-axis (both use global_step).
            if (step + 1) % acc_steps == 0:
                history.record_train_loss(global_step, raw_loss)

            pbar.set_postfix({
                "loss": f"{epoch_loss / step_in_epoch:.4f}",
                "step": global_step,
                "lr":   f"{scheduler.get_last_lr()[0]:.2e}",
            })

            # ── Mid-epoch eval checkpoint ─────────────────────────────
            eval_every = config["training"]["eval_steps"]
            if global_step > 0 and global_step % eval_every == 0:
                metrics = evaluate(
                    model, val_loader, device, max_steps=val_steps
                )

                # Record into history ← KEY ADDITION
                history.record_eval(global_step, metrics)

                logger.info(
                    f"\n[Step {global_step}] "
                    f"val_loss={metrics['loss']:.4f} | "
                    f"micro_f1={metrics['micro_f1']:.4f} | "
                    f"macro_f1={metrics['macro_f1']:.4f} | "
                    f"hamming={metrics['hamming']:.4f}"
                )
                logger.info(
                    f"  Per-class → "
                    f"letter={metrics['f1_letter']:.3f}  "
                    f"form={metrics['f1_form']:.3f}  "
                    f"email={metrics['f1_email']:.3f}  "
                    f"resume={metrics['f1_resume']:.3f}"
                )

                if metrics["micro_f1"] > best_micro_f1:
                    best_micro_f1 = metrics["micro_f1"]
                    save_path = output_dir / "best_model.pt"
                    torch.save({
                        "epoch":           epoch,
                        "step":            global_step,
                        "model_state":     model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_micro_f1":   best_micro_f1,
                        "config":          config,
                    }, save_path)
                    logger.info(
                        f"  ✓ New best micro_f1={best_micro_f1:.4f} → {save_path}"
                    )

                model.train()

        # ── End-of-epoch ──────────────────────────────────────────────
        logger.info(f"\n{'='*65}")
        logger.info(f"Epoch {epoch} complete — full val pass...")

        metrics = evaluate(model, val_loader, device, max_steps=None)

        # Record end-of-epoch eval and epoch boundary ← KEY ADDITIONS
        history.record_eval(global_step, metrics)
        history.record_epoch_end(global_step)

        logger.info(
            f"[Epoch {epoch}] "
            f"micro_f1={metrics['micro_f1']:.4f} | "
            f"macro_f1={metrics['macro_f1']:.4f} | "
            f"hamming={metrics['hamming']:.4f}"
        )
        logger.info("="*65)

        # Save epoch checkpoint
        torch.save(model.state_dict(), output_dir / f"epoch_{epoch}.pt")

        # ── Save curves after every epoch (not just at the end) ───────
        # This way, if training crashes mid-run you still have charts
        # up to the last completed epoch.
        _save_all_outputs(history, output_dir)

    # ── Final saves ──────────────────────────────────────────────────
    final_path = output_dir / "final_model.pt"
    torch.save(model.state_dict(), final_path)

    _save_all_outputs(history, output_dir)

    logger.info(f"\n✓ Training complete. Best val micro-F1: {best_micro_f1:.4f}")
    logger.info(f"  Outputs in: {output_dir}/")
    return model


def _save_all_outputs(history: TrainingHistory, output_dir: Path):
    """Helper called after each epoch AND at the very end of training."""
    # 1. Raw history as JSON (can be loaded for custom analysis)
    history.save_json(output_dir / "plots" / "training_history.json")

    # 2. PNG plots
    loss_path, metrics_path = plot_training_curves(history, output_dir)

    logger.info(
        f"  Plots updated:\n"
        f"    {loss_path}\n"
        f"    {metrics_path}"
    )


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    trained_model = train(cfg)
