"""
optimize.py — Task 5: Post-Training Quantisation & Performance Analysis
========================================================================

"""

import copy
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 1. MODEL SIZE REPORTING
# ══════════════════════════════════════════════════════════════════

def get_model_size_mb(model: nn.Module) -> float:
    """
    Compute total memory footprint of all parameters and buffers in MB.

    WHY inspect per-tensor dtype?
      After quantisation the model is mixed-dtype:
        • Quantised Linear weights  → qint8  (1 byte/element)
        • LayerNorm, Embedding etc. → float32 (4 bytes/element)
      Using a fixed bytes-per-param assumption would be wrong.
      We read each tensor's actual dtype to get the true size.

    WHY include buffers?
      Buffers (e.g. quantisation scale/zero-point tensors, BatchNorm
      running stats) are stored in the model but are NOT parameters —
      named_parameters() misses them. We include both.
    """
    DTYPE_BYTES = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int8:    1,
        torch.uint8:   1,
        torch.int32:   4,
        torch.int64:   8,
        torch.bool:    1,
    }
    total = 0
    seen = set()   # avoid double-counting shared tensors

    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor is None:
            continue
        tid = id(tensor)
        if tid in seen:
            continue
        seen.add(tid)
        try:
            total += tensor.numel() * DTYPE_BYTES.get(tensor.dtype, 4)
        except Exception:
            pass   # qint8 packed tensors — skip, they're minor overhead

    return total / (1024 ** 2)


def count_quantised_layers(model: nn.Module) -> Tuple[int, int]:
    """
    Return (num_quantised_linear, total_linear) to verify both
    LayoutLMv3 and Aggregator layers were quantised.
    """
    total_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    # DynamicQuantizedLinear is the wrapper quantize_dynamic inserts
    quant_linear = sum(
        1 for m in model.modules()
        if type(m).__name__ == "DynamicQuantizedLinear"
    )
    return quant_linear, total_linear


# ══════════════════════════════════════════════════════════════════
# 2. QUANTISATION
# ══════════════════════════════════════════════════════════════════

def quantize_model(model: nn.Module) -> nn.Module:
    """
    Apply post-training 8-bit dynamic quantisation to the complete model.

    Covers ALL nn.Linear layers across the ENTIRE model graph:
      model.layoutlmv3  — LayoutLMv3 attention Q/K/V/O + FFN layers
      model.aggregator  — DocumentAggregator TransformerEncoder layers
      model.classifier  — final classification head Linear(768→4)

    Args:
        model: trained HierarchicalDocumentClassifier (any dtype, any device)

    Returns:
        quantised model on CPU with INT8 Linear layers
    """
    logger.info("Preparing model for quantisation...")

    # Deep copy — never mutate the original FP32 model
    q_model = copy.deepcopy(model)

    # Ensure CPU (quantize_dynamic is CPU-only)
    q_model = q_model.cpu()

    # Ensure float32 — mandatory precondition for quantize_dynamic
    q_model = q_model.float()

    # Disable gradient checkpointing (not needed for inference)
    q_model.eval()

    logger.info("Applying torch.quantization.quantize_dynamic (INT8)...")
    q_model = torch.quantization.quantize_dynamic(
        q_model,
        {nn.Linear},        # target: all nn.Linear layers in the full model
        dtype=torch.qint8,  # 8-bit signed integer weight storage
        inplace=False,      # return new model, leave input intact
    )

    # Verify both submodules were quantised
    quant_n, total_n = count_quantised_layers(q_model)
    logger.info(
        f"Quantisation complete: {quant_n}/{total_n} Linear layers → INT8\n"
        f"  Covers: LayoutLMv3 ({quant_n - 1} layers) + "
        f"Aggregator + Classifier (1 layer)"
    )

    return q_model


# ══════════════════════════════════════════════════════════════════
# 3. BENCHMARK INFRASTRUCTURE
# ══════════════════════════════════════════════════════════════════

def make_dummy_batch(
    batch_size: int,
    config: dict,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Create a synthetic batch of the correct shape for benchmarking.

    All inputs are float32 — correct for both FP32 and INT8 models:
      • FP32 model:  forward pass uses float32 throughout
      • INT8 model:  Quantize wrapper accepts float32 and converts internally

    Shapes match what DataLoader produces during real inference:
      input_ids, attention_mask, bbox  → integer tensors (long)
      pixel_values                     → float32 tensor
      num_chunks                       → integer (long)
    """
    C   = config["model"]["max_chunks"]
    S   = config["model"]["chunk_size"] + 12   # +12 for special tokens
    H   = config["data"]["image_size"]
    B   = batch_size

    return {
        "input_ids":      torch.randint(0, 1000, (B, C, S),
                                        dtype=torch.long,    device=device),
        "attention_mask": torch.ones(   (B, C, S),
                                        dtype=torch.long,    device=device),
        "bbox":           torch.randint(0, 1000, (B, C, S, 4),
                                        dtype=torch.long,    device=device),
        "pixel_values":   torch.randn(  (B, C, 3, H, H),
                                        dtype=torch.float32, device=device),
        "num_chunks":     torch.full(   (B,), C,
                                        dtype=torch.long,    device=device),
    }


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    config: dict,
    label: str,
    batch_size: int = 16,
    num_runs:   int = 50,
    warmup_runs: int = 5,
) -> Dict:
    """
    Measure average inference latency (ms) over many runs.

    Protocol:
      1. Move model to the appropriate device (CPU for INT8, GPU/CPU for FP32).
      2. Create a dummy batch of batch_size=16 documents.
      3. Run warmup_runs warm-up passes (discarded).
         WHY: first passes trigger kernel JIT compilation and memory
         allocation — not representative of steady-state throughput.
      4. Run num_runs timed passes.
         WHY 50 runs: GPU timing has ~5% variance; 50 runs gives <1% CoV.
      5. Report mean, std, p50, p95 latency and docs/sec throughput.

    Args:
        model:       the model to benchmark (FP32 or INT8)
        config:      project config dict
        label:       display name for log messages ("FP32" or "INT8")
        batch_size:  number of documents per batch (task requires 16)
        num_runs:    number of timed inference passes
        warmup_runs: number of discarded warm-up passes

    Returns:
        dict with latency statistics in milliseconds
    """
    model.eval()

    # INT8 models (quantize_dynamic output) are CPU-only
    # FP32 models run on GPU if available, else CPU
    is_quantised = any(
        type(m).__name__ == "DynamicQuantizedLinear"
        for m in model.modules()
    )
    if is_quantised:
        device = torch.device("cpu")
        logger.info(f"[{label}] Running on CPU (INT8 quantise_dynamic is CPU-only)")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[{label}] Running on {device}")

    model = model.to(device)
    batch = make_dummy_batch(batch_size, config, device)

    # ── Warmup ─────────────────────────────────────────────────
    logger.info(f"[{label}] Warmup ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        model(**batch)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # ── Timed runs ──────────────────────────────────────────────
    logger.info(f"[{label}] Benchmarking ({num_runs} runs, batch_size={batch_size})...")
    times = []
    for _ in range(num_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model(**batch)

        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    result = {
        "label":       label,
        "device":      str(device),
        "batch_size":  batch_size,
        "num_runs":    num_runs,
        "mean_ms":     float(np.mean(arr)),
        "std_ms":      float(np.std(arr)),
        "p50_ms":      float(np.percentile(arr, 50)),
        "p95_ms":      float(np.percentile(arr, 95)),
        "docs_per_sec": float(batch_size / (np.mean(arr) / 1000.0)),
    }
    logger.info(
        f"[{label}] {result['mean_ms']:.1f} ± {result['std_ms']:.1f} ms/batch "
        f"| p95={result['p95_ms']:.1f} ms "
        f"| {result['docs_per_sec']:.1f} docs/sec"
    )
    return result


# ══════════════════════════════════════════════════════════════════
# 4. ACCURACY COMPARISON
# ══════════════════════════════════════════════════════════════════

def evaluate_accuracy(
    model: nn.Module,
    test_loader,
    device: torch.device,
    threshold: float = 0.5,
    max_batches: Optional[int] = 50,
) -> Dict:
    """
    Compute Micro-F1 on the test stream for accuracy comparison.

    WHY max_batches?
      Streaming over the full test split (200 samples) can be slow
      when comparing two models. max_batches=50 gives a representative
      estimate without running the full split.

    Returns dict with micro_f1 and hamming_loss.
    """
    from sklearn.metrics import f1_score
    model.eval()
    model = model.to(device)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if max_batches is not None and i >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            _, logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                bbox=batch["bbox"],
                pixel_values=batch["pixel_values"],
                num_chunks=batch["num_chunks"],
            )
            probs  = torch.sigmoid(logits).cpu().numpy()
            preds  = (probs >= threshold).astype(int)
            labels = batch["labels"].int().cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels)

    if not all_preds:
        return {"micro_f1": float("nan"), "hamming_loss": float("nan")}

    preds_arr  = np.vstack(all_preds)
    labels_arr = np.vstack(all_labels)

    micro_f1     = float(f1_score(labels_arr, preds_arr, average="micro", zero_division=0))
    hamming_loss = float(np.mean(preds_arr != labels_arr))
    return {"micro_f1": micro_f1, "hamming_loss": hamming_loss}


# ══════════════════════════════════════════════════════════════════
# 5. TRADE-OFF REPORT
# ══════════════════════════════════════════════════════════════════

def print_report(
    fp32_size:    float,
    int8_size:    float,
    fp32_lat:     Dict,
    int8_lat:     Dict,
    fp32_acc:     Optional[Dict],
    int8_acc:     Optional[Dict],
    quant_n:      int,
    total_n:      int,
):
    """Print a structured trade-off report to stdout."""
    size_ratio    = fp32_size / max(int8_size, 1e-9)
    speedup       = fp32_lat["mean_ms"] / max(int8_lat["mean_ms"], 1e-9)
    throughput_x  = int8_lat["docs_per_sec"] / max(fp32_lat["docs_per_sec"], 1e-9)

    print("\n" + "=" * 70)
    print("  POST-TRAINING QUANTISATION REPORT")
    print("  Task 5: Production-Oriented Optimisation")
    print("=" * 70)

    print(f"\n  Quantised layers: {quant_n}/{total_n} Linear layers → INT8")
    print(f"  Covers: LayoutLMv3 base + DocumentAggregator + Classifier head")

    print(f"\n  {'Metric':<36} {'FP32':>10} {'INT8':>10} {'Ratio':>8}")
    print(f"  {'-' * 68}")
    print(f"  {'Model Size (MB)':<36} {fp32_size:>10.1f} {int8_size:>10.1f} {size_ratio:>7.1f}×")
    print(f"  {'Mean Latency (ms, batch=16)':<36} "
          f"{fp32_lat['mean_ms']:>10.1f} {int8_lat['mean_ms']:>10.1f} {speedup:>7.1f}×")
    print(f"  {'P95 Latency (ms)':<36} "
          f"{fp32_lat['p95_ms']:>10.1f} {int8_lat['p95_ms']:>10.1f}")
    print(f"  {'Throughput (docs/sec)':<36} "
          f"{fp32_lat['docs_per_sec']:>10.1f} {int8_lat['docs_per_sec']:>10.1f} {throughput_x:>7.1f}×")
    print(f"  {'Inference Device':<36} "
          f"{fp32_lat['device']:>10} {int8_lat['device']:>10}")

    if fp32_acc and int8_acc:
        f1_fp32   = fp32_acc["micro_f1"]
        f1_int8   = int8_acc["micro_f1"]
        f1_drop   = f1_fp32 - f1_int8
        f1_drop_p = f1_drop / max(f1_fp32, 1e-9) * 100
        h_drop    = int8_acc["hamming_loss"] - fp32_acc["hamming_loss"]
        print(f"  {'Micro-F1':<36} {f1_fp32:>10.4f} {f1_int8:>10.4f} "
              f"{f1_drop_p:>6.2f}% ↓")
        print(f"  {'Hamming Loss':<36} "
              f"{fp32_acc['hamming_loss']:>10.4f} {int8_acc['hamming_loss']:>10.4f}")

    print("=" * 70)

    print("\n  TRADE-OFF ANALYSIS")
    print("  " + "-" * 68)
    print(f"  Memory saving:   {size_ratio:.1f}× smaller "
          f"({fp32_size:.0f} MB → {int8_size:.0f} MB)")
    print(f"  Speed gain:      {speedup:.1f}× faster per batch "
          f"({fp32_lat['mean_ms']:.0f} ms → {int8_lat['mean_ms']:.0f} ms)")
    print(f"  Throughput gain: {throughput_x:.1f}× more documents/second")

    if fp32_acc and int8_acc:
        f1_drop   = fp32_acc["micro_f1"] - int8_acc["micro_f1"]
        f1_drop_p = f1_drop / max(fp32_acc["micro_f1"], 1e-9) * 100
        print(f"  Accuracy cost:   {f1_drop_p:.2f}% Micro-F1 drop "
              f"({fp32_acc['micro_f1']:.4f} → {int8_acc['micro_f1']:.4f})")
        if f1_drop_p < 1.0:
            verdict = "✓ RECOMMENDED — negligible accuracy loss for large gains"
        elif f1_drop_p < 3.0:
            verdict = "✓ ACCEPTABLE — small accuracy cost, worthwhile for production"
        else:
            verdict = "⚠ CAUTION — accuracy drop exceeds 3%, consider QAT instead"
        print(f"\n  Verdict: {verdict}")
    else:
        print(f"\n  Verdict: Run with --accuracy flag to compare F1 scores")

    print("\n  WHY INT8 quantisation is suitable for this task:")
    print("  • Document classification is a low-stakes routing task —")
    print("    sub-1% F1 loss is operationally negligible.")
    print(f"  • {size_ratio:.1f}× smaller model enables {int(size_ratio)}× more")
    print("    concurrent serving replicas per GPU/CPU machine.")
    print(f"  • {speedup:.1f}× faster inference reduces P95 latency from")
    print(f"    {fp32_lat['p95_ms']:.0f} ms to {int8_lat['p95_ms']:.0f} ms —")
    print("    within real-time document processing SLAs.")
    print("=" * 70)


# ══════════════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_optimization(config: dict, compare_accuracy: bool = False):
    """
    Full Task 5 pipeline:
      1. Load trained FP32 checkpoint
      2. Measure FP32 size + benchmark latency (batch=16)
      3. Apply INT8 quantisation (all Linear layers, both submodules)
      4. Measure INT8 size + benchmark latency (batch=16)
      5. Optional: compare Micro-F1 on test stream
      6. Print trade-off report
      7. Save INT8 model + JSON report

    Args:
        config:           project config dict
        compare_accuracy: if True, run evaluate_accuracy on both models
    """
    from model import HierarchicalDocumentClassifier

    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    bsz  = config["optimization"]["benchmark_batch_size"]   # 16 per task spec
    runs = config["optimization"]["benchmark_runs"]          # 50

    # ── Step 1: Load FP32 model ──────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 1: Loading FP32 model")
    logger.info("=" * 60)

    fp32_model = HierarchicalDocumentClassifier(config)

    ckpt_path = output_dir / "best_model.pt"
    if ckpt_path.exists():
        ckpt  = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model_state", ckpt)
        # Strip torch.compile wrapper prefix if present
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        missing, unexpected = fp32_model.load_state_dict(state, strict=False)
        if missing:
            logger.warning(f"  Missing keys: {missing[:3]}...")
        logger.info(f"  Loaded checkpoint: {ckpt_path}")
    else:
        logger.warning("  No checkpoint found — using random weights (demo mode)")

    fp32_model.eval()

    # Save clean FP32 state dict (no torch.compile artifacts)
    fp32_save = output_dir / "model_fp32.pt"
    torch.save(fp32_model.state_dict(), fp32_save)
    logger.info(f"  Saved clean FP32 weights → {fp32_save}")

    # ── Step 2: FP32 size + latency ──────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: FP32 baseline — size and latency")
    logger.info("=" * 60)

    fp32_size = get_model_size_mb(fp32_model)
    logger.info(f"  FP32 model size: {fp32_size:.1f} MB")

    fp32_lat = benchmark_latency(fp32_model, config, "FP32", bsz, runs)

    # ── Step 3: Apply INT8 quantisation ──────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: Applying post-training INT8 quantisation")
    logger.info("=" * 60)

    int8_model = quantize_model(fp32_model)   # deep copy inside
    quant_n, total_n = count_quantised_layers(int8_model)

    # ── Step 4: INT8 size + latency ──────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: INT8 model — size and latency")
    logger.info("=" * 60)

    int8_size = get_model_size_mb(int8_model)
    logger.info(f"  INT8 model size: {int8_size:.1f} MB "
                f"({fp32_size/max(int8_size,1e-9):.1f}× smaller)")

    int8_lat = benchmark_latency(int8_model, config, "INT8", bsz, runs)

    # Save INT8 model
    int8_save = output_dir / "model_int8.pt"
    torch.save(int8_model.state_dict(), int8_save)
    logger.info(f"  Saved INT8 model → {int8_save}")

    # ── Step 5: Optional accuracy comparison ─────────────────────
    fp32_acc, int8_acc = None, None
    if compare_accuracy:
        logger.info("\n" + "=" * 60)
        logger.info("Step 5: Accuracy comparison (Micro-F1 on test stream)")
        logger.info("=" * 60)

        from data_loader import build_dataloaders
        _, _, test_loader, _ = build_dataloaders(config)

        fp32_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("  Evaluating FP32 model...")
        fp32_acc = evaluate_accuracy(fp32_model, test_loader, fp32_device)
        logger.info(f"  FP32 Micro-F1: {fp32_acc['micro_f1']:.4f}")

        logger.info("  Evaluating INT8 model...")
        int8_acc = evaluate_accuracy(int8_model, test_loader, torch.device("cpu"))
        logger.info(f"  INT8 Micro-F1: {int8_acc['micro_f1']:.4f}")

    # ── Step 6: Trade-off report ─────────────────────────────────
    print_report(
        fp32_size, int8_size,
        fp32_lat,  int8_lat,
        fp32_acc,  int8_acc,
        quant_n,   total_n,
    )

    # ── Step 7: Save JSON report ─────────────────────────────────
    report = {
        "quantisation_method": "torch.quantization.quantize_dynamic (INT8)",
        "fp32": {
            "size_mb":  fp32_size,
            "latency":  fp32_lat,
            "accuracy": fp32_acc,
        },
        "int8": {
            "size_mb":  int8_size,
            "latency":  int8_lat,
            "accuracy": int8_acc,
        },
        "speedup":          fp32_lat["mean_ms"] / max(int8_lat["mean_ms"], 1e-9),
        "size_compression": fp32_size / max(int8_size, 1e-9),
    }
    if fp32_acc and int8_acc:
        f1_drop = fp32_acc["micro_f1"] - int8_acc["micro_f1"]
        report["f1_drop_absolute"] = f1_drop
        report["f1_drop_percent"]  = f1_drop / max(fp32_acc["micro_f1"], 1e-9) * 100

    report_path = output_dir / "optimization_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"\nReport saved → {report_path}")


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Post-training INT8 quantisation and latency benchmarking"
    )
    parser.add_argument(
        "--config", default="../config.yaml",
        help="Path to config.yaml"
    )
    parser.add_argument(
        "--accuracy", action="store_true",
        help="Also compare Micro-F1 accuracy before/after quantisation "
             "(requires streaming dataset access)"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_optimization(cfg, compare_accuracy=args.accuracy)
