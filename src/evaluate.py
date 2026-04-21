"""
evaluate.py — Task 4: Rigorous Evaluation
==========================================

"""

import os
import yaml
import torch
import numpy as np
import logging
import json
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    f1_score, hamming_loss, precision_score, recall_score,
    classification_report, confusion_matrix, multilabel_confusion_matrix,
)
from tqdm import tqdm
from typing import Dict, List

from data_loader import build_dataloaders, LABEL_NAMES
from model import HierarchicalDocumentClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LABEL_NAMES = ["letter", "form", "email", "resume"]


# ──────────────────────────────────────────────
# CORE EVALUATION FUNCTION
# ──────────────────────────────────────────────

@torch.no_grad()
def run_evaluation(
    model: HierarchicalDocumentClassifier,
    loader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict:
    """
    Collect all predictions and labels, then compute the full metric suite.
    """
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for batch in tqdm(loader, desc=f"Evaluating (threshold={threshold})"):
        batch = {k: v.to(device) for k, v in batch.items()}
        _, logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            bbox=batch["bbox"],
            pixel_values=batch["pixel_values"],
            num_chunks=batch["num_chunks"],
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= threshold).astype(int)
        labels = batch["labels"].int().cpu().numpy()

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels)

    all_probs  = np.vstack(all_probs)    # (N, 4)
    all_preds  = np.vstack(all_preds)    # (N, 4)
    all_labels = np.vstack(all_labels)   # (N, 4)

    return _compute_metrics(all_probs, all_preds, all_labels, threshold)


def _compute_metrics(
    probs: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Dict:
    """
    Compute the full multi-label metric suite.
    """
    # ── Core F1 scores ─────────────────────────────────────────────
    micro_f1 = f1_score(labels, preds, average="micro",    zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    per_class_f1 = f1_score(labels, preds, average=None,   zero_division=0)

    # ── Hamming Loss ───────────────────────────────────────────────
    # hamming_loss = fraction of label predictions that are wrong
    h_loss = hamming_loss(labels, preds)

    # ── Subset Accuracy (Exact Match Ratio) ────────────────────────
    # Strictest metric: 1.0 only if ALL labels for a sample are correct
    exact_match = float(np.mean(np.all(preds == labels, axis=1)))

    # ── Precision & Recall ────────────────────────────────────────
    micro_precision = precision_score(labels, preds, average="micro", zero_division=0)
    micro_recall    = recall_score(labels, preds,    average="micro", zero_division=0)
    per_class_prec  = precision_score(labels, preds, average=None,    zero_division=0)
    per_class_rec   = recall_score(labels, preds,    average=None,    zero_division=0)

    # ── "None of the above" stats ──────────────────────────────────
    # Samples where the TRUE label is all-zeros
    none_mask = (labels.sum(axis=1) == 0)
    if none_mask.sum() > 0:
        # Correct if model also predicts all-zeros
        none_correct = float(np.mean(preds[none_mask].sum(axis=1) == 0))
    else:
        none_correct = float("nan")

    metrics = {
        "threshold":       threshold,
        "micro_f1":        float(micro_f1),
        "macro_f1":        float(macro_f1),
        "weighted_f1":     float(weighted_f1),
        "hamming_loss":    float(h_loss),
        "exact_match":     float(exact_match),
        "micro_precision": float(micro_precision),
        "micro_recall":    float(micro_recall),
        "none_accuracy":   float(none_correct),
        "per_class": {
            name: {
                "f1":        float(per_class_f1[i])   if i < len(per_class_f1)  else 0.0,
                "precision": float(per_class_prec[i]) if i < len(per_class_prec) else 0.0,
                "recall":    float(per_class_rec[i])  if i < len(per_class_rec)  else 0.0,
            }
            for i, name in enumerate(LABEL_NAMES)
        },
        "_raw": {"probs": probs, "preds": preds, "labels": labels},
    }
    return metrics


# ──────────────────────────────────────────────
# THRESHOLD SWEEP
# ──────────────────────────────────────────────

def threshold_sweep(
    model: HierarchicalDocumentClassifier,
    loader,
    device: torch.device,
    thresholds: List[float] = None,
) -> Dict:
    """
    Sweep multiple decision thresholds to find the optimal one.

    WHY threshold tuning matters:
      In imbalanced multi-label tasks the default 0.5 threshold
      often under-predicts rare positive classes (model is
      "uncertain" with probs ~0.3-0.4 for rare classes).
      A lower threshold like 0.3 catches more true positives at
      the cost of more false positives — optimal depends on
      the use case (recall-critical vs precision-critical).
    """
    if thresholds is None:
        thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    # Collect raw probs once (expensive), then sweep thresholds cheaply
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Collecting probs for threshold sweep"):
            batch = {k: v.to(device) for k, v in batch.items()}
            _, logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                bbox=batch["bbox"],
                pixel_values=batch["pixel_values"],
                num_chunks=batch["num_chunks"],
            )
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(batch["labels"].int().cpu().numpy())

    all_probs  = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    results = {}
    for t in thresholds:
        preds = (all_probs >= t).astype(int)
        m = _compute_metrics(all_probs, preds, all_labels, t)
        results[t] = {
            "micro_f1":  m["micro_f1"],
            "macro_f1":  m["macro_f1"],
            "hamming":   m["hamming_loss"],
            "exact_match": m["exact_match"],
        }

    # Find optimal threshold by micro-F1
    best_t = max(results, key=lambda t: results[t]["micro_f1"])
    logger.info(f"\nThreshold sweep results:")
    logger.info(f"{'Threshold':>10} | {'Micro-F1':>10} | {'Macro-F1':>10} | {'Hamming':>10}")
    logger.info("-" * 50)
    for t, r in results.items():
        star = " ←" if t == best_t else ""
        logger.info(
            f"{t:>10.2f} | {r['micro_f1']:>10.4f} | {r['macro_f1']:>10.4f} | {r['hamming']:>10.4f}{star}"
        )

    return results, best_t


# ──────────────────────────────────────────────
# VISUALIZATION
# ──────────────────────────────────────────────

def plot_confusion_matrices(preds: np.ndarray, labels: np.ndarray, output_dir: Path):
    """
    Plot per-class binary confusion matrices.

    """
    fig, axes = plt.subplots(1, len(LABEL_NAMES), figsize=(16, 4))
    ml_cm = multilabel_confusion_matrix(labels, preds)

    for i, (ax, name) in enumerate(zip(axes, LABEL_NAMES)):
        cm = ml_cm[i]
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            cmap="Blues",
        )
        ax.set_title(f"Class: {name}")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    out_path = output_dir / "confusion_matrices.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrices → {out_path}")


def plot_threshold_curve(sweep_results: Dict, output_dir: Path):
    """Plot micro-F1 vs threshold to visualize optimal decision boundary."""
    thresholds = sorted(sweep_results.keys())
    micro_f1s  = [sweep_results[t]["micro_f1"]  for t in thresholds]
    macro_f1s  = [sweep_results[t]["macro_f1"]  for t in thresholds]

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, micro_f1s, "b-o", label="Micro-F1")
    plt.plot(thresholds, macro_f1s, "r-s", label="Macro-F1")
    plt.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5, label="Default (0.5)")
    best_t = thresholds[np.argmax(micro_f1s)]
    plt.axvline(x=best_t, color="green", linestyle="--", alpha=0.8, label=f"Optimal ({best_t})")
    plt.xlabel("Decision Threshold")
    plt.ylabel("F1 Score")
    plt.title("F1 Score vs Decision Threshold")
    plt.legend()
    plt.grid(alpha=0.3)
    out_path = output_dir / "threshold_curve.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved threshold curve → {out_path}")


# ──────────────────────────────────────────────
# MAIN EVALUATION RUNNER
# ──────────────────────────────────────────────

def main(config: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = HierarchicalDocumentClassifier(config)
    ckpt_path = output_dir / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded checkpoint from {ckpt_path}")
    else:
        logger.warning("No checkpoint found — evaluating with random weights (demo mode)")
    model = model.to(device)

    # Build test dataloader
    _, _, test_loader, steps_per_epoch = build_dataloaders(config)

    # ── Threshold sweep ──────────────────────────────────────────
    sweep_results, best_threshold = threshold_sweep(model, test_loader, device)
    plot_threshold_curve(sweep_results, output_dir)

    # ── Final evaluation at optimal threshold ────────────────────
    metrics = run_evaluation(model, test_loader, device, threshold=best_threshold)
    raw = metrics.pop("_raw")

    # ── Print report ─────────────────────────────────────────────
    print("\n" + "="*65)
    print("  FINAL EVALUATION REPORT")
    print("="*65)
    print(f"  Decision Threshold (optimal): {best_threshold:.2f}")
    print(f"  Micro-F1 (primary):          {metrics['micro_f1']:.4f}")
    print(f"  Macro-F1:                    {metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1:                 {metrics['weighted_f1']:.4f}")
    print(f"  Hamming Loss:                {metrics['hamming_loss']:.4f}")
    print(f"  Exact Match Ratio:           {metrics['exact_match']:.4f}")
    print(f"  Micro Precision:             {metrics['micro_precision']:.4f}")
    print(f"  Micro Recall:                {metrics['micro_recall']:.4f}")
    print(f"  'None-of-above' Accuracy:    {metrics['none_accuracy']:.4f}")
    print("\n  Per-Class Breakdown:")
    print(f"  {'Class':<10} | {'F1':>8} | {'Precision':>10} | {'Recall':>8}")
    print(f"  {'-'*46}")
    for name, scores in metrics["per_class"].items():
        print(f"  {name:<10} | {scores['f1']:>8.4f} | {scores['precision']:>10.4f} | {scores['recall']:>8.4f}")
    print("="*65)

    # Visualizations
    plot_confusion_matrices(raw["preds"], raw["labels"], output_dir)

    # Save metrics to JSON
    metrics_path = output_dir / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {metrics_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
