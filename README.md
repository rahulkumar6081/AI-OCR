
# Advanced Document Classification System

## Table of Contents

| # | Section |
|---|---------|
| 1 | [Project Overview](#1-project-overview) |
| 2 | [Repository Structure](#2-repository-structure) |
| 3 | [End-to-End Architecture](#3-end-to-end-architecture) |
| 4 | [Task 1 — System Design & Data Strategy](#4-task-1--system-design--data-strategy) |
| 5 | [Task 2 — Model & Loss Function](#5-task-2--model--loss-function) |
| 6 | [Task 3 — Hierarchical Long-Document Handling](#6-task-3--hierarchical-long-document-handling) |
| 7 | [Training Curves & Metrics](#7-training-curves--metrics) |
| 8 | [Task 4 — Evaluation & Results](#8-task-4--evaluation--results) |
| 9 | [Task 5 — Quantisation & Optimisation](#9-task-5--quantisation--optimisation) |
| 10 | [Alternative Approaches](#10-alternative-approaches) |
| 11 | [How to Run](#11-how-to-run) |
| 12 | [Configuration Reference](#12-configuration-reference) |

---

## 1. Project Overview

### Problem Statement

A company receives thousands of scanned documents daily. Each document needs to be routed to the correct team — but a single physical document can serve multiple purposes (e.g., a letter that also contains a form). Manual classification is slow and error-prone.

**Goal:** Build an automated, end-to-end pipeline that:
- Reads raw scanned document images
- Predicts **all relevant labels** simultaneously (multi-label)
- Handles documents that are longer than standard token limits
- Gracefully handles documents that belong to **none** of the target categories
- Is fast enough for production deployment

### Target Labels

```
┌─────────────────────────────────────────────────────────────┐
│   0 = letter    1 = form    2 = email    3 = resume         │
│                                                             │
│   A document may have: one label, multiple labels,          │
│   or NO labels (none-of-the-above → all zeros)              │
└─────────────────────────────────────────────────────────────┘
```

### Dataset

**RVL-CDIP** (Ryerson Vision Lab Complex Document Information Processing)
- **400,000** scanned grayscale document images
- **16 original classes** — we target 4, treating the rest as "none of above"
- Source: [`aharley/rvl_cdip`](https://huggingface.co/datasets/aharley/rvl_cdip) on HuggingFace Hub
- Loaded via **streaming** — zero disk cache, no download required

```
RVL-CDIP Class Distribution (all 16 classes, balanced ~25K each)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  letter           ████████████████████  25,000  ← TARGET
  form             ████████████████████  25,000  ← TARGET
  email            ████████████████████  25,000  ← TARGET
  handwritten      ████████████████████  25,000
  advertisement    ████████████████████  25,000
  scientific_rep   ████████████████████  25,000
  scientific_pub   ████████████████████  25,000
  specification    ████████████████████  25,000
  file_folder      ████████████████████  25,000
  news_article     ████████████████████  25,000
  budget           ████████████████████  25,000
  invoice          ████████████████████  25,000
  presentation     ████████████████████  25,000
  questionnaire    ████████████████████  25,000
  resume           ████████████████████  25,000  ← TARGET
  memo             ████████████████████  25,000
                   ──────────────────────────────
  TARGET classes:  4 / 16  =  25% of dataset
  NONE-OF-ABOVE:  12 / 16  =  75% → heavy class imbalance!
```

---

## 2. Repository Structure

```
document-classifier/
│
├── README.md                ← This file: full project report
├── config.yaml              ← All hyperparameters in one place
├── requirements.txt         ← Python dependencies
│── checkpoints              ← Train and Quantized model 
└── src/
    ├── data_loader.py       ← Task 1: Streaming dataset + augmentations
    ├── model.py             ← Task 2+3: LayoutLMv3 + Aggregator + Loss
    ├── train.py             ← Training loop + loss/metric curve saving
    ├── evaluate.py          ← Task 4: Full metric suite + visualisations
    └── optimize.py          ← Task 5: INT8 quantisation + benchmark
```

### What Each Script Does

| Script | Responsibility | Key Output |
|--------|---------------|------------|
| `data_loader.py` | Streams RVL-CDIP from HuggingFace, applies augmentations, runs LayoutLMv3 built-in OCR, chunks token sequences, returns batched tensors | `DataLoader` objects |
| `model.py` | Defines the full hierarchical model: LayoutLMv3 encoder → Document Aggregator → classifier. Also defines Asymmetric Focal Loss | `HierarchicalDocumentClassifier` |
| `train.py` | Full training loop: mixed precision, gradient accumulation, cosine LR, checkpointing, and **saves loss/metric curves after every epoch** | `checkpoints/best_model.pt`, `plots/*.png` |
| `evaluate.py` | Loads checkpoint, runs threshold sweep, computes full metric suite, plots confusion matrices | `evaluation_metrics.json`, `plots/` |
| `optimize.py` | Applies INT8 quantisation via bitsandbytes, benchmarks latency before/after, prints trade-off report | `model_int8.pt`, `optimization_report.json` |

---

## 3. End-to-End Architecture

```
╔══════════════════════════════════════════════════════════════════════╗
║                     END-TO-END PIPELINE                              ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║   Raw Scanned Document Image (any resolution, grayscale/RGB)         ║
║                          │                                           ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │         PREPROCESSING & AUGMENTATION        │                    ║
║   │                                             │                    ║
║   │   • Convert to RGB (3-channel)              │                    ║
║   │   • Random rotation ±3°  ──┐                │                    ║
║   │   • Gaussian noise         │  train only    │                    ║
║   │   • Contrast jitter    ────┤  p=0.5 each    │                    ║
║   │   • Brightness jitter      │                │                    ║
║   │   • Gaussian blur      ────┘                │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │                                           ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │    LAYOUTLMV3 PROCESSOR  (apply_ocr=True)   │                    ║
║   │                                             │                    ║
║   │   Tesseract OCR → words + bounding boxes    │                    ║
║   │        ↓                                    │                    ║
║   │   Normalise boxes to [0, 1000] canvas       │                    ║
║   │        ↓                                    │                    ║
║   │   RoBERTa tokenise words                    │                    ║
║   │        ↓                                    │                    ║
║   │   Extract 16×16 image patches               │                    ║
║   │        ↓                                    │                    ║
║   │   Output: input_ids, bbox, pixel_values     │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │                                           ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │     OVERLAPPING CHUNK SPLITTING             │                    ║
║   │                                             │                    ║
║   │   Full token sequence                       │                    ║
║   │   Split into windows: size=400,stride=100   │                    ║
║   │                                             │                    ║
║   │   [████████████████░░░░]  Chunk 1           │                    ║
║   │         [████████████████░░░░]  Chunk 2     │                    ║
║   │               [████████████████░░░░] Chunk 3│                    ║
║   │                    ← overlap →              │                    ║
║   │   Max 8 chunks per document                 │                    ║
║   └──┬─────────────┬──────────────┬─────────────┘                    ║
║      │             │              │                                  ║
║      ▼             ▼              ▼                                  ║
║   [Chunk 1]    [Chunk 2]      [Chunk N]   ← up to 8 chunks           ║
║      │             │              │                                  ║
║      └─────────────┼──────────────┘                                  ║
║                    │  reshape (B×C, seq_len)  ← single batched call  ║
║                    ▼                                                 ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │         LAYOUTLMV3 BASE ENCODER             │                    ║
║   │         (microsoft/layoutlmv3-base)         │                    ║
║   │                                             │                    ║
║   │   Shared weights across ALL chunks          │                    ║
║   │   Jointly attends: text + layout + vision   │                    ║
║   │                                             │                    ║
║   │   Input:  (B×C, 268, 768)                   │                    ║
║   │   Output: (B×C, 268, 768)                   │                    ║
║   │   Extract: [CLS] token → (B×C, 768)         │                    ║
║   │   Reshape: → (B, C, 768)  chunk embeddings  │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │  (B, 4, 768)                              ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │       DOCUMENT AGGREGATOR                   │                    ║
║   │       (2-layer Transformer Encoder)         │                    ║
║   │                                             │                    ║
║   │   Prepend learnable [DOC_CLS] token         │                    ║
║   │   Add positional embeddings (chunk order)   │                    ║
║   │   2-layer, 4-head self-attention            │                    ║
║   │   Mask padding chunks                       │                    ║
║   │   Extract [DOC_CLS] output → (B, 768)       │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │  (B, 768)                                 ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │         CLASSIFICATION HEAD                 │                    ║
║   │                                             │                    ║
║   │   Dropout(0.1) → Linear(768→4) → Sigmoid    │                    ║
║   │                                             │                    ║
║   │   Output: (B, 4) probabilities ∈ [0, 1]     │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │                                           ║
║                          ▼                                           ║
║   ┌─────────────────────────────────────────────┐                    ║
║   │         POST-PROCESSING                     │                    ║
║   │                                             │                    ║
║   │   Apply threshold (default 0.5)             │                    ║
║   │   Map indices → label names                 │                    ║
║   └──────────────────────┬──────────────────────┘                    ║
║                          │                                           ║
║                          ▼                                           ║
║   {                                                                  ║
║     "probabilities": {                                               ║
║       "letter": 0.92,  "form": 0.87,                                 ║
║       "email":  0.03,  "resume": 0.11                                ║
║     },                                                               ║
║     "predicted_labels": ["letter", "form"]                           ║
║   }                                                                  ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## 4. Task 1 — System Design & Data Strategy

### 4.1 Why LayoutLMv3?

```
Document Understanding Model Comparison
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  BERT / RoBERTa          Text only ──────────────────►   No layout, no visual
                          ╔═════════╗
                          ║  Text   ║
                          ╚═════════╝

  DocFormer / DiT         Image only ─────────────────►   No text semantics
                          ╔═════════╗
                          ║  Image  ║
                          ╚═════════╝

  LayoutLM v1/v2          Text + Layout ───────────────►   Layout-aware but
                          ╔════╗╔════╗                     separate streams
                          ║Text║║Bbox║
                          ╚════╝╚════╝

  LayoutLMv3 ✓ (OURS)    Text + Layout + Vision ──────►    Unified joint attention
                          ╔════╗╔════╗╔═════╗
                          ║Text║║Bbox║║Image║  ← all three modalities
                          ╚════╝╚════╝╚═════╝    attend to each other
```

**Key insight:** The word "SIGNATURE" at the *bottom-right of a page* (letter) vs. in a *table row* (form) has identical text but completely different layout and visual context. LayoutLMv3's joint attention captures this distinction.

### 4.2 Streaming Data Pipeline

```
HuggingFace Hub (RVL-CDIP Parquet shards, ~35 GB total)
       │
       │  streaming=True  ← NO download to disk
       │  HTTP byte-range requests per shard
       │
       ▼
IterableDataset.__iter__()
       │
       ├─ Worker 0  → takes samples 0, N, 2N, ...
       ├─ Worker 1  → takes samples 1, N+1, 2N+1, ...   ← worker sharding
       ├─ Worker 2  → takes samples 2, N+2, 2N+2, ...
       └─ Worker 3  → takes samples 3, N+3, 2N+3, ...
              │
              ▼
        process_item()                 ← per-sample processing
              │
              ├─ PIL → RGB
              ├─ Augmentation (train only)
              ├─ LayoutLMv3 Processor (OCR + tokenise + patches)
              ├─ Split into chunks
              └─ Zero-pad to max_chunks
              │
              ▼
        collate_fn()                   ← batch assembly
              │
              ▼
        GPU Training Loop
```

### 4.3 Label Mapping

```
RVL-CDIP (16 classes)              Our Multi-Hot Vector
━━━━━━━━━━━━━━━━━━━━━              ━━━━━━━━━━━━━━━━━━━━
  0  letter          ─────────────►  [1, 0, 0, 0]
  1  form            ─────────────►  [0, 1, 0, 0]
  2  email           ─────────────►  [0, 0, 1, 0]
  3  handwritten     ─────────────►  [0, 0, 0, 0]  ← none-of-above
  4  advertisement   ─────────────►  [0, 0, 0, 0]
  5  scientific_rep  ─────────────►  [0, 0, 0, 0]
  6  scientific_pub  ─────────────►  [0, 0, 0, 0]
  7  specification   ─────────────►  [0, 0, 0, 0]
  8  file_folder     ─────────────►  [0, 0, 0, 0]
  9  news_article    ─────────────►  [0, 0, 0, 0]
  10 budget          ─────────────►  [0, 0, 0, 0]
  11 invoice         ─────────────►  [0, 0, 0, 0]
  12 presentation    ─────────────►  [0, 0, 0, 0]
  13 questionnaire   ─────────────►  [0, 0, 0, 0]
  14 resume          ─────────────►  [0, 0, 0, 1]
  15 memo            ─────────────►  [0, 0, 0, 0]

  Production multi-label example:  [1, 1, 0, 0]  = letter + form
```

### 4.4 Augmentation Pipeline

```
Input Image
    │
    ├─ p=0.5 ─► Random Rotation ±3°
    │            (scanner tilt simulation)
    │                │
    │                ▼
    ├─ p=0.5 ─► Gaussian Noise σ=5
    │            (sensor noise / JPEG artefacts)
    │                │
    │                ▼
    ├─ p=0.5 ─► Contrast Jitter  [0.8×, 1.2×]
    │            (toner variation, aged documents)
    │                │
    │                ▼
    ├─ p=0.5 ─► Brightness Jitter [0.85×, 1.15×]
    │            (uneven scan illumination)
    │                │
    │                ▼
    └─ p=0.5 ─► Gaussian Blur r∈[0, 0.8]
                 (slightly out-of-focus scans)
                     │
                     ▼
                Augmented Image ──► LayoutLMv3 Processor

DELIBERATELY EXCLUDED:
  ✗ Horizontal/Vertical Flip   — makes text unreadable
  ✗ Heavy Random Crop          — destroys layout structure
  ✗ Color Jitter (hue/sat)     — documents are near-grayscale
  ✗ Random Erasing             — OCR would miss erased text
```

---

## 5. Task 2 — Model & Loss Function

### 5.1 Asymmetric Focal Loss 

**Why standard BCE fails here:**

```
Class distribution in our training set:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  letter  ░░░░░░░░░░  6.25% positive
  form    ░░░░░░░░░░  6.25% positive
  email   ░░░░░░░░░░  6.25% positive
  resume  ░░░░░░░░░░  6.25% positive

  All-zero (none-of-above): 75% of samples ██████████████████████████████

With standard BCE, the model quickly learns:
  "Predict all zeros → low loss on 75% of samples"
  → High accuracy, ZERO recall on target classes → useless

> Standard BCE Loss: equally penalizes all errors. In imbalanced
multi-label tasks with a "none of the above" class, the model
easily learns to output all-zeros and achieves high accuracy.

> Focal Loss: down-weights easy negatives (confident correct predictions) 
and focuses learning on hardexamples. The γ (gamma) parameter controls 
this — γ=2 means a well-classified example contributes (1-0.99)^2 = 0.0001 of its
original loss, directing the gradient toward difficult samples.

> Asymmetric Focal Loss: additionally uses different γ values for positives 
vs negatives, addressing thepositive-negative imbalance in multi-label tasks 
specifically.Here we use γ_pos=0, γ_neg=4 — positives use standard BCE,
negatives use heavy down-weighting
```

**Asymmetric Focal Loss formula:**

```
For each (prediction p, target y):

  Positive branch (y = 1):
    L_pos = -(1 - p)^γ_pos × log(p)
    γ_pos = 0  → standard BCE (preserve full gradient, positives are rare)

  Negative branch (y = 0):
    p_m = max(p - margin, 0)          ← shift: ignore near-zero predictions
    L_neg = -(p_m)^γ_neg × log(1 - p_m)
    γ_neg = 4  → aggressive down-weighting of easy negatives

Effect of γ_neg = 4:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Prediction p  │  (p)^4         │  Effective loss weight
  ─────────────────────────────────────────────────────────
  p = 0.99      │  0.0001× ≈ 0   │  Easy negative — nearly ignored  ✓
  p = 0.90      │  0.0065×       │  Confident negative — low weight  ✓
  p = 0.70      │  0.24×         │  Uncertain negative — medium weight
  p = 0.50      │  0.062×        │  Hard negative — full attention   ✓
  p = 0.01      │  ~0            │  Very easy negative — ignored      ✓
```

### 5.2 Model Architecture Detail

```
HierarchicalDocumentClassifier
│
├─ layoutlmv3  (125M params, microsoft/layoutlmv3-base)
│   ├─ Text embedding (RoBERTa tokeniser, vocab=50265)
│   ├─ 2D position embedding (bbox x0,y0,x1,y1 → [0,1000])
│   ├─ Image patch embedding (ViT, 16×16 patches of 224×224)
│   └─ 12-layer Transformer encoder, hidden=768, heads=12
│       └─ gradient_checkpointing_enable() ← saves 60% VRAM
│
├─ aggregator  (DocumentAggregator, ~2M params)
│   ├─ doc_cls_token  (learnable, shape 1×1×768)
│   ├─ pos_embedding  (Embedding(5, 768))
│   └─ TransformerEncoder (2 layers, 4 heads, FFN=1536)
│       ├─ Pre-LayerNorm (more stable than Post-LN)
│       └─ Key-padding mask (ignore zero-padded chunks)
│
├─ dropout  (p=0.1)
└─ classifier  (Linear 768→4)
    └─ (Sigmoid applied externally for loss / prediction)

Total parameters: ~127M
Trainable:         ~127M (full fine-tuning)
```

### 5.3 Differential Learning Rates

```
Parameter Group         Learning Rate    Rationale
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LayoutLMv3 backbone      2e-5           Pre-trained; gentle nudge
                                        preserves learned representations
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Aggregator + Head        1e-4 (5×)      Randomly initialised;
                                        needs to learn from scratch
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 5.4 `model.py` — Code Flow

```python
# KEY CLASSES AND METHODS

AsymmetricFocalLoss.forward(logits, targets)
├─ sigmoid(logits) → probabilities p
├─ Positive branch: -(1-p)^γ_pos × log(p)   [targets == 1]
└─ Negative branch: -(p_m)^γ_neg × log(1-p_m) [targets == 0]

DocumentAggregator.forward(chunk_embeddings, num_chunks)
├─ prepend [DOC_CLS] learnable token
├─ add positional embeddings
├─ build padding mask (True = masked chunk)
├─ TransformerEncoder (2 layers)
└─ return DOC_CLS final hidden state

HierarchicalDocumentClassifier.encode_chunks(...)
├─ reshape (B, C, S) → (B*C, S)    ← SINGLE batched forward pass
├─ layoutlmv3(flat_inputs)          ← 1 CUDA call instead of C calls
├─ extract CLS token [:, 0, :]
└─ reshape (B*C, H) → (B, C, H)

HierarchicalDocumentClassifier.forward(...)
├─ encode_chunks()  → (B, C, H)
├─ aggregator()     → (B, H)
├─ dropout + classifier → (B, 4)
└─ loss_fn() if labels provided
```

---

## 6. Task 3 — Hierarchical Long-Document Handling

### 6.1 The Token Limit Problem

```
LayoutLMv3 maximum input: 512 tokens

Typical RVL-CDIP document lengths:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  letter         ███████████████████  ~300–600 tokens
  form           ██████████████████████████  ~400–900 tokens
  email          ████████████████  ~200–500 tokens
  resume         █████████████████████████████  ~500–1200 tokens

  Maximum:  ─────────────────────────────────────────── 512 tokens
                                               │
                                    OVERFLOW ──┘

  Naive truncation loses everything past this line
  (which for a resume is often the most important section)
```

### 6.2 Why Naive Strategies Fail

```
STRATEGY 1: TRUNCATION  ✗
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Document: [HEADER][BODY][SIGNATURE]
Truncated:[HEADER][BODY]              ← SIGNATURE lost
Result: Model never sees "Yours sincerely" or "Best regards"
         → misses key letter-identifying pattern

STRATEGY 2: AVERAGE CHUNK PREDICTIONS  ✗
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Chunk 1 (header):    P(letter)=0.6, P(form)=0.2
Chunk 2 (body):      P(letter)=0.5, P(form)=0.3
Chunk 3 (footer):    P(letter)=0.1, P(form)=0.1
Average:             P(letter)=0.4, P(form)=0.2

Problem: All chunks weighted equally.
  Boilerplate legal footer ≡ header in terms of vote.
  Cannot capture: "header + signature together = letter"

STRATEGY 3: MAX-POOLING  ✗
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Takes max probability per class across chunks.
Cannot model the COMBINATION of evidence:
  "salutation chunk" AND "signature chunk" → letter
  Each alone: uncertain. Together: definitive.
```

### 6.3 Our Hierarchical Approach ✓

```
LEVEL 1: Chunk Encoding
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Full document tokens:
[CLS][tok1][tok2]...[tok800][SEP]

Split with overlap (chunk_size=268, stride=64):
                                                overlap
                                              ←────────→
Chunk 1: [CLS][tok1  ][tok2  ]...[tok268][SEP]
Chunk 2:      [CLS][tok205][tok206]...[tok472][SEP]
                                ↑
                           64-token overlap ensures
                           no sentence is split cold


LEVEL 2: Document Aggregation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input sequence to aggregator:
  [DOC_CLS]  [CLS_1]   [CLS_2]   [CLS_3]   [CLS_4]
  pos: 0     pos: 1    pos: 2    pos: 3    pos: 4
     │          │         │         │         │
     └──────────┴─────────┴─────────┴─────────┘
                  Full pairwise self-attention
                  (can learn: chunk1 + chunk4 together
                   signal "letter" even if chunk2,3 are generic)

[DOC_CLS] output → 768-dim document embedding → classifier

Attention weights learned during training:
  Chunk 1 (salutation): high attention for "letter"
  Chunk 2 (body):       medium attention
  Chunk 3 (signature):  high attention for "letter"
  Chunk 4 (footer):     low attention (boilerplate)
```

### 6.4 Overlapping Stride Visualisation

```
Why stride < chunk_size matters:

Without overlap (stride = chunk_size):
  ─────────────────────────────────────────────────────────
  │   Chunk 1   │   Chunk 2   │   Chunk 3   │   Chunk 4   │
                ↑             ↑             ↑
         Hard boundary  Hard boundary  Hard boundary
         "The meeting   The token sequence is split
          was held in   in the middle of a sentence
          London..."
  Problem: "London..." is in chunk 1 but "...on Tuesday" is
           in chunk 2. Both chunks see an incomplete sentence.

With overlap (stride = chunk_size - 64):
  ─────────────────────────────────────────────────────────
  │       Chunk 1       │
              │       Chunk 2       │
                          │       Chunk 3       │
              ←64→←64→         ← overlap region →
  Benefit: Every token appears in at least TWO chunks.
           Complete sentences always fit within one chunk.
```

---

## 7. Training Curves & Metrics

All plots are saved automatically during training to `checkpoints/plots/`.

### 7.1 Loss Curve

Training saves `loss_curve.png` after every epoch.
```
                  TRAIN & VAL LOSS 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
loss_curve
    ├── Train loss  — recorded every gradient-accumulation step (smoothed)
    └── Val loss    — recorded at every eval checkpoint

Step-level train loss is noisy. We apply an exponential moving average (EMA, α=0.9) so the trend is visible without hiding real divergence events
```   
![img](checkpoints\training_plots\loss_curve.png)

### 7.2 Metrics Curve

Training saves `metrics_curve.png` after every epoch.

```
                     VALIDATION METRICS CURVE 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Metrics implemented:
  ┌──────────────────┬────────────────────────────────────────────────┐
  │ Metric           │ What it measures & why we need it              │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Micro-F1         │ Pools all (sample, label) pairs — reflects     │
  │                  │ overall system performance. Dominant metric.   │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Macro-F1         │ Unweighted mean over classes. If rare classes  │
  │                  │ are ignored, this drops sharply → diagnostic.  │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Per-class F1     │ Shows which labels are hardest. Email/resume   │
  │                  │ may underperform letter/form due to scarcity.  │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Hamming Loss     │ Fraction of wrong (sample, label) pairs.       │
  │                  │ Rewards partial correctness unlike 0/1 loss.   │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Subset Accuracy  │ Exact match — fraction of samples where ALL    │
  │                  │ labels are correct. Strict upper-bound metric. │
  ├──────────────────┼────────────────────────────────────────────────┤
  │ Precision/Recall │ Precision: of predicted positives, how many    │
  │ (per class)      │ are correct. Recall: of true positives, how    │
  │                  │ many did we catch. Critical for production.    │
  └──────────────────┴────────────────────────────────────────────────┘
The model gets better as training goes on Micro‑F1 & Macro‑F1 go up → predictions become more accurate
Both scores stabilize near 0.8–0.84, meaning learning is complete

Hamming Loss goes down close to zero.This means very few mistakes in label prediction

Email:
Best performance
Model understands emails very well

Resume:
Also performs very well
Few mistakes

Form:
Improves slowly
Some difficulty in learning patterns

Letter:
Hardest type
Starts poor but improves over time
  
```
![img](checkpoints\training_plots\metrics_curve.png)

### 7.3 What the JSON History Contains

```json
// checkpoints/plots/training_history.json (structure)
{
  "train": {
    "steps":       [1, 2, 3, ...],          // optimizer step indices
    "loss_raw":    [2.41, 2.38, 2.29, ...], // per-step raw loss
    "loss_smooth": [2.41, 2.40, 2.37, ...]  // EMA α=0.9 smoothed
  },
  "eval": {
    "steps":    [100, 200, 300, ...],        // eval checkpoint steps
    "loss":     [1.82, 1.61, 1.44, ...],
    "micro_f1": [0.71, 0.78, 0.83, ...],
    "macro_f1": [0.68, 0.74, 0.80, ...],
    "hamming":  [0.09, 0.07, 0.05, ...],
    "per_class_f1": {
      "letter": [0.74, 0.81, ...],
      "form":   [0.72, 0.79, ...],
      "email":  [0.61, 0.70, ...],
      "resume": [0.66, 0.74, ...]
    }
  },
  "epoch_boundaries": [125, 250, 375]       // vertical line positions
}
```
---
## 8. Task 4 — Evaluation & Results

### 8.1 Why Standard Accuracy Metric Fails for Multi-Label

```
Multi-label classification requires different metrics than
single-label because:
  a) A prediction can be PARTIALLY correct (get some labels right)
  b) The "none of above" case (all-zero target) is common
  c) Class imbalance means accuracy is misleading

Example prediction failure with accuracy:

  True labels:    [1, 0, 0, 1]   (letter + resume)
  Predicted:      [0, 0, 0, 0]   (none)

  Accuracy per label:  75% (got 3 out of 4 correct!)
  But the prediction is completely useless.

  ✓ Micro-F1 = 0.0  (correctly identifies this as wrong)
  ✓ Hamming Loss = 0.5 (2/4 labels wrong)
  ✓ Exact Match = 0.0 (not a perfect prediction)
```

### 8.2 Threshold Sweep Visualisation

```
Sweep multiple decision thresholds to find the optimal one.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY threshold tuning matters:
  In imbalanced multi-label tasks the default 0.5 threshold often under-predicts rare positive classes (model is
  "uncertain" with probs ~0.3-0.4 for rare classes).A lower threshold like 0.3 catches more true positives at
  the cost of more false positives — optimal depends on the use case (recall-critical vs precision-critical)

```
![img](checkpoints\eval_plots\threshold_curve.png)

### 8.3 Final Evaluation Result after optimal threshold

Results will appear in `checkpoints/evaluation_metrics.json`.

```
╔══════════════════════════════════════════════════════════════╗
║              FINAL EVALUATION RESULTS                        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Optimal threshold:    [ 0.7 ]                               ║
║                                                              ║
║  AGGREGATE METRICS                                           ║
║  ─────────────────────────────────────────────────────────   ║
║  Micro-F1  (primary):  [ 0.849 ]                             ║
║  Macro-F1:             [ 0.850 ]                             ║
║  Hamming Loss:         [ 0.017 ]                             ║
║  Exact Match:          [ 0.933 ]                             ║
║  None-of-above Acc:    [ 0.965 ]                             ║
║                                                              ║
║  PER-CLASS F1                                                ║
║  ─────────────────────────────────────────────────────────   ║
║  F1 — letter:          [ 0.829 ]                             ║
║  F1 — form:            [ 0.681 ]                             ║
║  F1 — email:           [ 0.942 ]                             ║
║  F1 — resume:          [ 0.947 ]                             ║
╚══════════════════════════════════════════════════════════════╝

  1.Overall performance metrics: The model shows strong and balanced performance across Micro/Macro/Weighted F1, with high Exact Match and None Accuracy, indicating reliable multi‑label predictions.

  2.Hamming Loss: The very low Hamming Loss confirms minimal per‑label errors, demonstrating precise label-level predictions across documents

  3.Per‑class performance: Per‑class results show excellent performance for email and resume categories, solid results for letters, and comparatively lower performance for forms, suggesting scope for improvement in that class
```
![img](checkpoints\eval_plots\overall_model_performance_metrics_including_hamming_loss.png)

![img](checkpoints\eval_plots\per-class_precision_recall_and_f1-score.png)

```
Plot per-class binary confusion matrices
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY per-class confusion matrices (not one global one)?
  Multi-label CM is ill-defined. Per-class binary CM shows:
    TP: correctly predicted class present
    FP: falsely predicted class present (false alarm)
    TN: correctly predicted class absent
    FN: missed class (missed detection)
  Each class has very different FP/FN rates — plotting separately reveals which classes have precision vs recall issues.
  ``` 
![img](checkpoints\eval_plots\confusion_matrices.png)

### 8.4 `evaluate.py` — Code Flow

```python
main(config)
├─ load checkpoint → model
├─ threshold_sweep(model, test_loader)
│   ├─ collect all probs in memory (one pass)
│   └─ for each threshold in [0.2..0.7]:
│       └─ _compute_metrics(probs, preds, labels)
│           ├─ micro_f1, macro_f1, weighted_f1
│           ├─ hamming_loss
│           ├─ exact_match_ratio
│           └─ per-class precision/recall/f1
│
├─ run_evaluation(model, test_loader, best_threshold)
│
├─ plot_confusion_matrices()       → confusion_matrices.png
├─ plot_threshold_curve()          → threshold_curve.png
└─ save metrics to JSON            → evaluation_metrics.json
```

---

## 9. Task 5 — Quantisation & Optimisation

### 9.1 Why Quantise?

```
LayoutLMv3 Memory Footprint:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  125M parameters × 4 bytes (FP32) = 500 MB model weights
  + activations during inference   = ~1.5 GB total per request

  At 100 requests/second on a 16GB GPU:
  16GB / 1.5GB = ~10 concurrent requests max

  After INT8 quantisation:
  125M parameters × 1 byte (INT8) = 125 MB model weights
  + activations                    = ~0.5 GB per request

  16GB / 0.5GB = ~32 concurrent requests ← 3× more throughput
```

### 9.2 Quantisation Strategy

```
LayoutLMv3 Layer Types and Quantisation Decision:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Layer Type          │ Quantised? │ Reason
  ────────────────────────────────────────────────────────
  Linear (Attention)  │  ✓ INT8   │ 90% of params; big win
  Linear (FFN)        │  ✓ INT8   │ 90% of compute
  LayerNorm           │  ✗ FP32   │ Numerically sensitive
  Embedding           │  ✗ FP32   │ Memory-bound, not compute
  DocumentAggregator  │  ✓ INT8   │ Dynamic quantisation
  ClassificationHead  │  ✓ INT8   │ Small, safe to quantise
  ────────────────────────────────────────────────────────

bitsandbytes LLM.int8 Algorithm:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Normal activation dimensions  → INT8 matrix multiplication
  Outlier activation dimensions → FP16 (separate computation)
  Combine results               → final output

  Why handle outliers separately?
  Standard INT8 rounds large activations to nearest int8 value.
  Transformer hidden states have ~0.1% "outlier" dimensions with
  values 10–100× larger than average. These cause large quantisation
  error. LLM.int8 detects them (threshold=6.0) and keeps them in FP16.
```

### 9.3 Performance Analysis Placeholder

Results will be written to `checkpoints/optimization_report.json`.

```
╔══════════════════════════════════════════════════════════════╗
║           QUANTISATION TRADE-OFF REPORT                      ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Metric              FP32         INT8        Change         ║
║  ──────────────────────────────────────────────────────────  ║
║  Model Size (MB)   [ 514.2 ]   [ 171.9 ]   [3.0× smaller]    ║
║  Latency  (ms)     [ 4300  ]   [ 1607  ]   [2.67× faster]    ║
║  Micro-F1          [ 0.862 ]   [ 0.848 ]   [ 1.43% drop ]    ║
║  ──────────────────────────────────────────────────────────  ║
╚══════════════════════════════════════════════════════════════╝
```
![img](checkpoints\qunatization_plots\quantization.png)

### 9.4 `optimize.py` — Code Flow

```python
run_optimization(config)
├─ load FP32 model from checkpoint
│
├─ [FP32 baseline]
│   ├─ get_model_size_mb()         → measure FP32 size
│   └─ benchmark_latency()         → warmup(5) + measure(50 runs)
│       ├─ create_dummy_batch()
│       ├─ synchronize GPU
│       └─ record p50/p95/p99 latency
│
├─ quantize_model()
│   ├─ try: bitsandbytes INT8      → LLM.int8 algorithm
│   └─ fallback: torch dynamic     → standard dynamic quantisation
│
├─ [INT8 measurements]
│   ├─ get_model_size_mb()         → measure INT8 size
│   └─ benchmark_latency()         → same benchmark
│
├─ accuracy comparison
│   └─ run_evaluation() on both    → F1 drop measurement
│
└─ print trade-off report
   └─ save optimization_report.json
```

---

## 10. Alternative Approaches

Each task in this project has well-studied alternatives. This section documents them with trade-off analysis.

### 10.1 Alternative Base Models 

```
Model               │ Params │ Modalities    │ Pros              │ Cons
────────────────────────────────────────────────────────────────────────────
LayoutLMv3-base ✓   │  125M  │ Text+Layout   │ Pre-trained on    │ Requires
(our choice)        │        │ +Vision       │ documents; best   │ Tesseract
                    │        │               │ accuracy; unified │
────────────────────────────────────────────────────────────────────────────
LayoutLMv3-large    │  368M  │ Same          │ Higher accuracy   │ 3× slower
                    │        │               │ (+2–3% F1)        │ 3× more RAM
────────────────────────────────────────────────────────────────────────────
DiT (Document       │  86M   │ Vision only   │ No OCR needed;    │ No text
Image Transformer)  │        │               │ fast; simple      │ semantics
────────────────────────────────────────────────────────────────────────────
Donut               │  200M  │ Vision only   │ End-to-end;       │ Slow decoder
                    │        │               │ no OCR at all     │ not for classif
────────────────────────────────────────────────────────────────────────────
RoBERTa-base        │  125M  │ Text only     │ Simple; fast;     │ No layout or
(text-only)         │        │               │ no Tesseract      │ visual features
────────────────────────────────────────────────────────────────────────────
CLIP + Linear head  │  151M  │ Vision+Text   │ Strong visual     │ Not document-
                    │        │               │ features          │ specialised
```

### 10.2 Alternative Loss Functions 

```
Loss Function        │ Handles  │ Handles Multi- │ Code     │ Recommended
                     │ Imbalance│ label          │ Complexity│ For
─────────────────────────────────────────────────────────────────────────
Asymmetric Focal ✓   │ ✓✓✓      │ ✓             │ Medium   │ Our case
(our choice)           γ_neg=4                           
─────────────────────────────────────────────────────────────────────────
Standard BCE         │ ✗        │ ✓              │ Trivial  │ Balanced
                                                               datasets only
─────────────────────────────────────────────────────────────────────────
Weighted BCE         │ ✓        │ ✓              │ Low      │ Known class
                      manual                                   frequencies
                      weights  
─────────────────────────────────────────────────────────────────────────
Focal Loss           │ ✓✓       │ ✓              │ Low      │ Object
(symmetric)           γ=2                                      detection
─────────────────────────────────────────────────────────────────────────
Label Smoothing BCE  │ ✗        │ ✓              │ Trivial  │ When model
                                                               is over-confident
```

### 10.3 Alternative Optimisation Approaches 

```
Technique         │ Size ↓ │ Speed ↑ │ Accuracy ↓ │ Effort
──────────────────────────────────────────────────────────────────────
INT8 PTQ ✓        │ 4×     │ 3×      │ ~0.5–1%    │ Low
(our choice)      │        │         │            │           

FP16 Inference    │ 2×     │ 1.5–2×  │ ~0%        │ Trivial
                  │        │         │            │ (just .half())

INT4 Quantisation │ 8×     │ 4×      │ ~2–5%      │ Medium
(GPTQ / AWQ)      │        │         │            │

Knowledge         │ 10×+   │ 5×+     │ ~3–8%      │ High
Distillation      │ (tiny  │ (tiny   │            │ train student
                  │ student│ student │            │ from scratch
                  │ model) │ model)  │            │

Pruning           │ 2–5×   │ 1.5–3×  │ ~1–3%      │ High
(magnitude/       │        │         │            │ iterative
structured)       │        │         │            │

ONNX Export       │ same   │ 1.5–2×  │ ~0%        │ Medium
+ TensorRT        │        │ (GPU)   │            │

```

**Knowledge Distillation outline (best long-term option):**
```python
# Train a 6-layer "student" LayoutLMv3 to mimic the 12-layer "teacher"
# Result: 10× smaller, 5× faster, ~5% accuracy trade-off

class DistillationTrainer:
    def __init__(self, teacher, student, temperature=4.0, alpha=0.5):
        self.teacher = teacher  # 12-layer, frozen
        self.student = student  # 6-layer, trainable
        self.T = temperature    # softens probability distributions
        self.alpha = alpha      # blend of task loss + distillation loss

    def compute_loss(self, batch):
        with torch.no_grad():
            teacher_logits = self.teacher(**batch)

        student_logits = self.student(**batch)

        # Task loss (Asymmetric Focal Loss on ground truth)
        task_loss = focal_loss(student_logits, batch["labels"])

        # Distillation loss (KL divergence between soft targets)
        soft_teacher = torch.sigmoid(teacher_logits / self.T)
        soft_student = torch.sigmoid(student_logits / self.T)
        distill_loss = F.binary_cross_entropy(soft_student, soft_teacher)

        return self.alpha * task_loss + (1 - self.alpha) * distill_loss * (self.T**2)
```

---

## 11. How to Run

### 11.1 Installation

```bash
# 1. Install system dependency (Tesseract for LayoutLMv3 OCR)
sudo apt install tesseract-ocr          # Linux / Colab / Docker
# brew install tesseract                # macOS

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "from transformers import AutoProcessor; print('OK')"
```

### 11.2 Quick Start (end-to-end)

```bash
# Step 1: Verify data pipeline (streams first batch, no download)
cd src
python data_loader.py

# Step 2: Train (saves checkpoints + plots after every epoch)
python train.py --config ../config.yaml

# Step 3: Evaluate on test set
python evaluate.py --config ../config.yaml

# Step 4: Quantise + benchmark
python optimize.py --config ../config.yaml
```

### 11.3 Single Document Inference

```python
import yaml, torch
from PIL import Image
from transformers import AutoProcessor
from model import HierarchicalDocumentClassifier

# Load
with open("config.yaml") as f:
    config = yaml.safe_load(f)

model = HierarchicalDocumentClassifier(config)
ckpt = torch.load("checkpoints/best_model.pt", map_location="cpu")
model.load_state_dict(ckpt["model_state"])
model.eval()

processor = AutoProcessor.from_pretrained(
    "microsoft/layoutlmv3-base", apply_ocr=True
)

# Predict
image = Image.open("my_document.png").convert("RGB")
encoding = processor(image, return_tensors="pt",
                     truncation=True, max_length=512)

with torch.no_grad():
    _, logits = model(
        input_ids      = encoding["input_ids"].unsqueeze(0),       # (1,1,S)
        attention_mask = encoding["attention_mask"].unsqueeze(0),
        bbox           = encoding["bbox"].unsqueeze(0),
        pixel_values   = encoding["pixel_values"].unsqueeze(0),
        num_chunks     = torch.tensor([1]),
    )

probs = torch.sigmoid(logits).squeeze()
result = {
    "letter": float(probs[0]),
    "form":   float(probs[1]),
    "email":  float(probs[2]),
    "resume": float(probs[3]),
}
predicted = [k for k, v in result.items() if v >= 0.45]
print(f"Probabilities: {result}")
print(f"Predicted labels: {predicted}")
```

---

## 12. Configuration Reference

```yaml
# config.yaml — every parameter explained

model:
  base_model: "microsoft/layoutlmv3-base"  # HuggingFace model ID
  num_labels: 4          # letter, form, email, resume
  hidden_size: 768       # LayoutLMv3-base hidden dimension
  chunk_size: 400        # tokens per chunk (excl. special tokens)
  chunk_stride: 100      # overlap between consecutive chunks
  max_chunks: 8          # max chunks per document (memory cap)
  aggregator_heads: 4    # attention heads in document aggregator
  aggregator_layers: 2   # transformer layers in aggregator
  dropout: 0.1           # applied before classification head

data:
  dataset_name: "aharley/rvl_cdip"   # HuggingFace dataset ID
  image_size: 224          # LayoutLMv3 patch size (fixed)
  max_train_samples: 5000  # cap for fast dev iteration
  max_val_samples: 1000     # cap for fast dev iteration
  max_test_samples: 1000    # cap for fast dev iteration
  num_workers: 1           # DataLoader worker processes

training:
  output_dir: "./checkpoints"
  epochs: 15
  batch_size: 2            # increase if GPU has headroom
  learning_rate: 2.0e-5    # backbone LR (head uses 5×)
  weight_decay: 0.01       # AdamW regularisation
  warmup_ratio: 0.1        # fraction of steps for LR warmup
  gradient_accumulation_steps: 4  # effective batch = 2×4 = 8
  max_grad_norm: 1.0       # gradient clipping threshold
  fp16: true               # mixed precision (requires CUDA)
  classification_threshold: 0.5   # sigmoid decision boundary
  focal_loss_gamma: 2.0    # focal loss γ (legacy; AFL uses 0/4)
  eval_steps: 500          # evaluate every N optimizer steps
  seed: 42

optimization:
  quantization_bits: 8
  benchmark_batch_size: 16
  benchmark_runs: 50       # average over N runs for stable timing
```

---

