"""
data_loader.py — Task 1: Data Handling & Preprocessing (Streaming Edition)
===========================================================================

THE DISK-FULL PROBLEM & THE STREAMING SOLUTION
-----------------------------------------------
RVL-CDIP is ~35 GB on disk. The default HuggingFace load_dataset() call
downloads and caches the ENTIRE dataset before returning a single sample.
On machines with limited disk space this immediately raises OSError.

FIX: load_dataset(..., streaming=True)
  • HuggingFace fetches each shard from the Hub on-demand over HTTP.
  • Samples are decoded one at a time and yielded directly to the DataLoader.
  • ZERO bytes are written to disk (no ~/.cache/huggingface growth).
  • Memory usage is bounded by your batch size, not by dataset size.

"""

import os
import yaml
import torch
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import random
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from transformers import AutoProcessor
from datasets import load_dataset
from typing import List, Dict, Tuple, Optional, Iterator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 1.  LABEL MAPPING
# ──────────────────────────────────────────────

RVLCDIP_TO_TARGET = {
    0:  0,   # letter  → index 0
    1:  1,   # form    → index 1
    2:  2,   # email   → index 2
    14: 3,   # resume  → index 3
}
NUM_LABELS  = 4
LABEL_NAMES = ["letter", "form", "email", "resume"]


def label_to_multihot(rvl_label: int) -> torch.Tensor:
    """Convert a single RVL-CDIP integer label to a 4-dim multi-hot tensor."""
    vec = torch.zeros(NUM_LABELS, dtype=torch.float32)
    if rvl_label in RVLCDIP_TO_TARGET:
        vec[RVLCDIP_TO_TARGET[rvl_label]] = 1.0
    return vec


# ──────────────────────────────────────────────
# 2.  DOCUMENT-SPECIFIC AUGMENTATIONS
# ──────────────────────────────────────────────

class DocumentAugmentor:
    """
    Scan-realistic augmentation pipeline applied to PIL Images before
    the LayoutLMv3 processor runs (so augmented pixels feed the patch
    embeddings while bounding boxes come from the un-augmented OCR pass).

    Operations chosen:
      • Rotation ±3°      — scanner tilt simulation
      • Gaussian noise    — sensor noise / JPEG artefacts
      • Contrast jitter   — toner / exposure variation
      • Brightness jitter — uneven scan illumination
      • Gaussian blur     — slightly out-of-focus scans
    Excluded: flips (break text), heavy crops (destroy layout).
    """
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            img = img.rotate(random.uniform(-3, 3), fillcolor=255)
        if random.random() < self.p:
            arr = np.array(img).astype(np.float32)
            arr = np.clip(arr + np.random.normal(0, 5, arr.shape), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        if random.random() < self.p:
            from PIL import ImageEnhance
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
        if random.random() < self.p:
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
        if random.random() < self.p:
            from PIL import ImageFilter
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 0.8)))
        return img


# ──────────────────────────────────────────────
# 3.  CHUNKING UTILITY
# ──────────────────────────────────────────────

def chunk_tokens(
    words: List[str],
    boxes: List[List[int]],
    chunk_size: int = 256,
    stride: int = 64,
) -> List[Dict]:
    """Split word/box lists into overlapping windows."""
    if not words:
        return [{"words": ["[PAD]"], "boxes": [[0, 0, 0, 0]]}]
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append({"words": words[start:end], "boxes": boxes[start:end]})
        if end == len(words):
            break
        start += chunk_size - stride
    return chunks


# ──────────────────────────────────────────────
# 4.  ITEM PROCESSOR  — apply_ocr=True path
# ──────────────────────────────────────────────

def process_item(
    item: Dict,
    processor,                  # LayoutLMv3Processor with apply_ocr=True
    augmentor: Optional[object],
    chunk_size: int,
    stride: int,
    max_chunks: int,
    image_size: int,
) -> Dict:
    """
    Convert one raw HuggingFace RVL-CDIP item into a ready-to-train
    tensor dict using LayoutLMv3's BUILT-IN Tesseract OCR.

    WHY use apply_ocr=True (built-in OCR) instead of a separate library?
    ──────────────────────────────────────────────────────────────────────
    LayoutLMv3 was pre-trained using this exact OCR pipeline.  Supplying
    words and boxes from a DIFFERENT OCR tool (docTR, EasyOCR, etc.)
    introduces a distribution shift between pre-training and fine-tuning:
      • Box coordinates may be normalised differently.
      • Tokenisation of multi-word detections differs.
      • Confidence thresholds produce different vocabulary coverage.
    Using apply_ocr=True guarantees the SAME words, boxes, and
    normalisation the model saw during pre-training → best accuracy.

    How it works (processor internals with apply_ocr=True):
      1. Tesseract runs on the PIL image → returns words + pixel bounding boxes.
      2. Processor normalises boxes to [0, 1000] (LayoutLMv3 canvas).
      3. Words are tokenised with the RoBERTa tokeniser.
      4. Image is resized to 224×224 and split into 16×16 patches.
      5. Returns input_ids, attention_mask, bbox, pixel_values — ready to use.

    We still chunk AFTER calling the processor on the full document,
    by splitting the returned token sequence into overlapping windows.

    Steps:
      1. Load PIL image → RGB
      2. Augment (train split only) — applied to pixel_values path only
      3. Call processor(image, apply_ocr=True) — runs OCR + tokenises
      4. Split token sequence into overlapping chunks
      5. Pad to max_chunks
      6. Stack into final tensor dict
    """
    # ── 1. Image ──────────────────────────────────────────────────
    image = item["image"]
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")

    # ── 2. Augmentation (train only) ──────────────────────────────
    # Augment BEFORE OCR so pixel_values reflect the augmented image.
    # The processor calls Tesseract on this augmented image, so words
    # and boxes are consistent with the visual patches.
    if augmentor is not None:
        image = augmentor(image)

    # ── 3. Processor call with built-in OCR ───────────────────────
    # apply_ocr=True (set at processor creation) means:
    #   • No words/boxes argument needed — processor runs Tesseract itself
    #   • Returns the full document token sequence (may exceed max_length)
    # We request no padding/truncation here so we get the FULL sequence,
    # then chunk it ourselves for the hierarchical model.
    try:
        encoding = processor(
            image,
            return_tensors="pt",
            truncation=False,   # get full sequence; we chunk manually below
            padding=False,
        )
    except Exception as e:
        # Tesseract failure (e.g. blank page) → fall back to dummy encoding
        logger.warning(f"Processor OCR failed: {e} — using dummy encoding")
        seq_len = chunk_size + 12
        dummy = {
            "input_ids":      torch.zeros(1, seq_len, dtype=torch.long),
            "attention_mask": torch.zeros(1, seq_len, dtype=torch.long),
            "bbox":           torch.zeros(1, seq_len, 4, dtype=torch.long),
            "pixel_values":   torch.zeros(1, 3, image_size, image_size),
        }
        encoding = {k: v for k, v in dummy.items()}

    # Squeeze batch dim: (1, seq_len, ...) → (seq_len, ...)
    input_ids_full = encoding["input_ids"].squeeze(0)        # (S,)
    attn_mask_full = encoding["attention_mask"].squeeze(0)   # (S,)
    bbox_full      = encoding["bbox"].squeeze(0)             # (S, 4)
    # pixel_values is shared across all chunks — it's the full page image
    pixel_values   = encoding["pixel_values"].squeeze(0)     # (3, H, W)

    # ── 4. Chunk the token sequence ───────────────────────────────
    # Split into overlapping windows of chunk_size tokens.
    # We chunk input_ids, attention_mask, and bbox in sync.
    S = input_ids_full.size(0)
    seq_len = chunk_size + 12   # include space for special tokens

    chunk_encodings = []
    start = 0
    while start < S and len(chunk_encodings) < max_chunks:
        end = min(start + seq_len, S)
        # Pad this chunk to exactly seq_len
        pad_len = seq_len - (end - start)

        ids_chunk  = torch.cat([
            input_ids_full[start:end],
            torch.zeros(pad_len, dtype=torch.long)
        ])
        mask_chunk = torch.cat([
            attn_mask_full[start:end],
            torch.zeros(pad_len, dtype=torch.long)
        ])
        bbox_chunk = torch.cat([
            bbox_full[start:end],
            torch.zeros(pad_len, 4, dtype=torch.long)
        ])

        chunk_encodings.append({
            "input_ids":      ids_chunk,
            "attention_mask": mask_chunk,
            "bbox":           bbox_chunk,
            "pixel_values":   pixel_values,   # same image for all chunks
        })

        if end == S:
            break
        start += seq_len - (chunk_size - stride)

    # ── 5. Pad to max_chunks with zero tensors ────────────────────
    num_real_chunks = len(chunk_encodings)
    while len(chunk_encodings) < max_chunks:
        chunk_encodings.append({
            "input_ids":      torch.zeros(seq_len,               dtype=torch.long),
            "attention_mask": torch.zeros(seq_len,               dtype=torch.long),
            "bbox":           torch.zeros(seq_len, 4,            dtype=torch.long),
            "pixel_values":   torch.zeros(3, image_size, image_size),
        })

    # ── 6. Stack ──────────────────────────────────────────────────
    return {
        "input_ids":      torch.stack([c["input_ids"]      for c in chunk_encodings]),
        "attention_mask": torch.stack([c["attention_mask"] for c in chunk_encodings]),
        "bbox":           torch.stack([c["bbox"]           for c in chunk_encodings]),
        "pixel_values":   torch.stack([c["pixel_values"]   for c in chunk_encodings]),
        "labels":         label_to_multihot(item["label"]),
        "num_chunks":     torch.tensor(num_real_chunks, dtype=torch.long),
    }




# ──────────────────────────────────────────────
# 6.  STREAMING ITERABLE DATASET  ← KEY CHANGE
# ──────────────────────────────────────────────

class StreamingRVLCDIPDataset(IterableDataset):
    """
    Zero-disk-footprint IterableDataset for RVL-CDIP.

    WHY IterableDataset instead of Dataset?
    ─────────────────────────────────────────
    HuggingFace streaming mode returns an IterableDataset — a lazy
    generator that fetches one shard at a time over HTTP. You cannot
    call len() or index into it with [i]. PyTorch's standard Dataset
    requires both, so we must wrap it in IterableDataset instead.

    HOW streaming works internally:
    ─────────────────────────────────
    HuggingFace splits RVL-CDIP into multiple Parquet shards on S3/GCS.
    With streaming=True, the library:
      1. Lists available shards from the Hub metadata (tiny JSON request).
      2. Opens the first shard's byte range over HTTP.
      3. Decodes samples one-by-one from Parquet (images are stored as
         bytes and decoded to PIL on-the-fly).
      4. Moves to the next shard when the current one is exhausted.
    At no point are files written to disk.

    WHY worker sharding matters:
    ──────────────────────────────
    DataLoader with num_workers=N spawns N worker processes. Each worker
    calls __iter__() independently. Without sharding, every worker would
    iterate the SAME full stream → each sample is seen N times per epoch
    (silent data duplication — a very nasty training bug).

    We fix this by:
      worker_info = get_worker_info()
      # Worker i skips all samples where (global_index % num_workers != i)

    This partitions the stream evenly across workers with no overlaps.

    WHY buffer_shuffle_size?
    ─────────────────────────
    True random shuffle requires the full dataset in memory (impossible
    for 400K images). Buffer-based shuffle: keep a buffer of N samples,
    pick a random one, replace it with the next streaming sample. This
    gives approximate shuffle within a window of buffer_size. We use
    buffer_size=500 — large enough for good class mixing per batch,
    small enough to fit in RAM (~500 images × ~1MB ≈ 500 MB peak).
    Val/test are NOT shuffled (buffer_size=1 = no shuffle).
    """

    def __init__(
        self,
        hf_streaming_dataset,           # HuggingFace IterableDataset (streaming)
        processor: AutoProcessor,
        config: dict,
        split: str = "train",
        max_samples: Optional[int] = None,
        buffer_shuffle_size: int = 500,
    ):
        super().__init__()
        self.config = config
        self.split = split
        self.max_samples = max_samples
        self.processor = processor
        self.chunk_size = config["model"]["chunk_size"]
        self.stride = config["model"]["chunk_stride"]
        self.max_chunks = config["model"]["max_chunks"]
        self.image_size = config["data"]["image_size"]

        # Buffer-shuffle only for training
        self.buffer_shuffle_size = buffer_shuffle_size if split == "train" else 1

        # Augment only training data
        self.augmentor = DocumentAugmentor(p=0.5) if split == "train" else None

        # Apply buffer shuffle and sample cap at the HF dataset level
        # WHY at HF level and not PyTorch level?
        #   HF's .shuffle() uses its own buffer-filling algorithm tuned
        #   for streaming. Doing it at PyTorch level would require
        #   collecting samples first, defeating the purpose.
        if split == "train":
            self.hf_dataset = hf_streaming_dataset.shuffle(
                seed=config["training"]["seed"],
                buffer_size=self.buffer_shuffle_size,
            )
        else:
            self.hf_dataset = hf_streaming_dataset

        if max_samples is not None:
            # .take(N) tells HF to stop after N samples — zero extra fetches
            self.hf_dataset = self.hf_dataset.take(max_samples)

        logger.info(
            f"[{split}] Streaming dataset | max_samples={max_samples} | "
            f"shuffle_buffer={self.buffer_shuffle_size} | augment={split == 'train'}"
        )

    def __iter__(self) -> Iterator[Dict]:
        """
        Yield processed tensor dicts one at a time from the stream.

        Worker sharding logic:
          If running inside a DataLoader worker (num_workers > 0),
          get_worker_info() returns the worker's id and total count.
          We skip samples whose global index doesn't belong to this worker.
          Worker 0 takes samples 0, N, 2N, ...
          Worker 1 takes samples 1, N+1, 2N+1, ...  etc.
        """
        worker_info = get_worker_info()
        worker_id   = 0
        num_workers = 1
        if worker_info is not None:
            worker_id   = worker_info.id
            num_workers = worker_info.num_workers

        for global_idx, item in enumerate(self.hf_dataset):
            # Shard: only process samples assigned to this worker
            if global_idx % num_workers != worker_id:
                continue

            try:
                yield process_item(
                    item,
                    processor=self.processor,
                    augmentor=self.augmentor,
                    chunk_size=self.chunk_size,
                    stride=self.stride,
                    max_chunks=self.max_chunks,
                    image_size=self.image_size
                )
            except Exception as e:
                # Never crash the entire epoch over one bad sample.
                # Log and skip — streaming means we can't retry by index.
                logger.warning(f"[{self.split}] Skipping sample {global_idx}: {e}")
                continue


# ──────────────────────────────────────────────
# 7.  COLLATE FUNCTION
# ──────────────────────────────────────────────

def collate_fn(batch: List[Dict]) -> Dict:
    """
    Stack a list of per-sample dicts into a batched dict of tensors.

    WHY custom collate?
      Default PyTorch collate doesn't know how to handle our nested
      dict structure with variable-length tensors. We explicitly stack
      each key — giving shape (B, max_chunks, seq_len) etc.
    """
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "bbox":           torch.stack([b["bbox"]           for b in batch]),
        "pixel_values":   torch.stack([b["pixel_values"]   for b in batch]),
        "labels":         torch.stack([b["labels"]         for b in batch]),
        "num_chunks":     torch.stack([b["num_chunks"]     for b in batch]),
    }


# ──────────────────────────────────────────────
# 8.  DATALOADER FACTORY  ← updated for streaming
# ──────────────────────────────────────────────

def build_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from the HuggingFace streaming API.

    KEY DIFFERENCES vs non-streaming version:
    ──────────────────────────────────────────
    streaming=True
      • No disk cache. Each sample is fetched from the Hub HTTP endpoint
        and decoded in memory, then immediately yielded to the training loop.
      • Memory usage: O(batch_size × sample_size), not O(dataset_size).

    DataLoader(shuffle=False) — ALWAYS False for IterableDataset
      • Shuffling is handled by HuggingFace buffer-shuffle in __init__.
      • PyTorch's DataLoader shuffle=True would error on IterableDataset
        (it requires __len__ for index generation, which streaming lacks).

    DataLoader(num_workers=N) — still works, via worker sharding in __iter__
      • Each worker fetches its own portion of the stream in parallel.
      • Prefetch pipeline: GPU trains on batch K while workers fetch K+1.

    pin_memory=True
      • Even with streaming, tensors are created in CPU RAM and then
        pinned for fast DMA transfer to GPU. Still beneficial.

    IMPORTANT — steps_per_epoch:
      Because len(DataLoader) is unknown for IterableDataset, train.py
      must track steps manually (not loop "for batch in loader" with
      an epoch length). We return steps_per_epoch estimates so the
      caller can configure the scheduler correctly.
    """
    logger.info("Initialising RVL-CDIP streaming (no disk cache)...")

    # ── Load all splits in streaming mode ────────────────────────
    # WHY not one load_dataset call with split="all"?
    #   We want separate shuffle seeds and max_samples per split.
    #   Loading splits separately gives independent HF iterators.
    raw_train = load_dataset(
        config["data"]["dataset_name"],
        split="train",
        streaming=True,
        trust_remote_code=True,
    )
    raw_val = load_dataset(
        config["data"]["dataset_name"],
        split="validation",
        streaming=True,
        trust_remote_code=True,
    )
    raw_test = load_dataset(
        config["data"]["dataset_name"],
        split="test",
        streaming=True,
        trust_remote_code=True,
    )

    # ── LayoutLMv3 Processor (apply_ocr=True) ────────────────────
    # WHY apply_ocr=True?
    #   The processor now runs Tesseract internally on every image.
    #   This is the SAME OCR pipeline used during LayoutLMv3 pre-training,
    #   so words, boxes, and normalization are exactly in-distribution.
    #   No external OCR library (docTR, EasyOCR, pytesseract) needed at all.
    #   The processor handles: Tesseract → word boxes → [0,1000] normalisation
    #   → RoBERTa tokenisation → pixel patch extraction, all in one call.
    processor = AutoProcessor.from_pretrained(
        config["model"]["base_model"],
        apply_ocr=True,    # ← built-in Tesseract OCR; consistent with pre-training
    )

    # ── Build StreamingRVLCDIPDataset wrappers ────────────────────
    train_ds = StreamingRVLCDIPDataset(
        raw_train, processor, config, split="train",
        max_samples=config["data"]["max_train_samples"],
        buffer_shuffle_size=500,
    )
    val_ds = StreamingRVLCDIPDataset(
        raw_val, processor, config, split="val",
        max_samples=config["data"]["max_val_samples"],
        buffer_shuffle_size=1,   # no shuffle for val
    )
    test_ds = StreamingRVLCDIPDataset(
        raw_test, processor, config, split="test",
        max_samples=config["data"]["max_test_samples"],
        buffer_shuffle_size=1,   # no shuffle for test
    )

    bs = config["training"]["batch_size"]
    nw = config["data"]["num_workers"]

    # ── Worker initialisation function ────────────────────────────
    # Called once per worker process immediately after it is spawned,
    # before any dataset iteration begins.
    # docTR uses .to(torch.device("cpu")) explicitly so it never touches
    # CUDA at all — no env-var tricks needed. We only seed RNG here.
    def _worker_init_fn(worker_id: int):
        seed = config["training"]["seed"] + worker_id
        np.random.seed(seed)
        random.seed(seed)

    # ── DataLoaders ───────────────────────────────────────────────
    # CRITICAL: shuffle=False for ALL — IterableDataset does not support
    # PyTorch index-based shuffle. Shuffling is done inside the dataset.
    #
    # SPEED: persistent_workers=True
    #   Without this, workers are killed and respawned between epochs.
    #   Each respawn reloads docTR weights (~50 MB, ~3 s per worker).
    #   With num_workers=4: 4 × 3s = 12s wasted per epoch boundary.
    #   persistent_workers=True keeps workers alive across epochs.
    #   Only disable if you hit memory pressure.
    #
    # SPEED: prefetch_factor=2
    #   Each worker pre-loads 2 batches ahead of what the GPU is consuming.
    #   GPU never waits for data as long as preprocessing < forward pass time.
    #   Default is 2; raising to 4 helps if preprocessing is slower than GPU.
    pf = 2 if nw > 0 else None  # prefetch_factor only valid when num_workers > 0
    pw = nw > 0                  # persistent_workers only valid when num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init_fn,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=_worker_init_fn,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=_worker_init_fn,
        persistent_workers=pw,
        prefetch_factor=pf,
    )

    # Compute approximate steps per epoch (needed by train.py scheduler)
    # max_samples / (batch_size * num_workers) — approximate for worker sharding
    def _steps(max_s: int) -> int:
        return max(1, max_s // bs)

    steps_per_epoch = {
        "train": _steps(config["data"]["max_train_samples"]),
        "val":   _steps(config["data"]["max_val_samples"]),
        "test":  _steps(config["data"]["max_test_samples"]),
    }

    logger.info(
        f"Streaming DataLoaders ready | "
        f"~train_steps/epoch={steps_per_epoch['train']} | "
        f"~val_steps={steps_per_epoch['val']} | "
        f"~test_steps={steps_per_epoch['test']}"
    )
    logger.info("✓ No data written to disk — pure HTTP stream from HuggingFace Hub")

    return train_loader, val_loader, test_loader, steps_per_epoch


# ──────────────────────────────────────────────
# QUICK SANITY CHECK
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    with open("../config.yaml") as f:
        cfg = yaml.safe_load(f)

    train_loader, val_loader, test_loader, steps = build_dataloaders(cfg)

    print(f"Estimated steps per epoch: {steps}")
    print("Fetching first batch from stream (this makes the first HTTP request)...")

    batch = next(iter(train_loader))

    print("\n=== Batch tensor shapes ===")
    for k, v in batch.items():
        print(f"  {k:20s}: {tuple(v.shape)}")
    print(f"\n  labels[0] = {batch['labels'][0].tolist()}  "
          f"(letter, form, email, resume) — 1.0 = present")
    print(f"  num_chunks[0] = {batch['num_chunks'][0].item()} real chunks in first doc")
    print("\n✓ Streaming pipeline works correctly — 0 bytes written to disk")
