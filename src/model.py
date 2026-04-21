"""
model.py — Task 2 & 3: Model Architecture + Loss Function
==========================================================

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LayoutLMv3Model, AutoConfig
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────
# TASK 2 — LOSS FUNCTION: Asymmetric Focal Loss
# ──────────────────────────────────────────────────────────

class AsymmetricFocalLoss(nn.Module):
    """
    Asymmetric Focal Loss for multi-label classification with class imbalance.

    Args:
        gamma_pos: focusing parameter for positives (default 0 = standard BCE)
        gamma_neg: focusing parameter for negatives (default 4 = heavy focus)
        clip:      probability margin to prevent over-easy negative learning
        reduction: "mean" or "sum"
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  raw model output (before sigmoid), shape (B, num_labels)
            targets: multi-hot float tensor,             shape (B, num_labels)
        Returns:
            scalar loss
        """
        # Apply sigmoid to get probabilities
        p = torch.sigmoid(logits)

        # ── Positive branch ───────────────────────────────────────────
        # For true positives: down-weight by (1-p)^γ_pos
        # γ_pos=0 → standard BCE (no focusing on positives, they're rare so we want all gradient)
        xs_pos = p
        loss_pos = targets * ((1 - xs_pos) ** self.gamma_pos) * torch.log(xs_pos.clamp(min=1e-8))

        # ── Negative branch ───────────────────────────────────────────
        # Apply probability margin: clip small probs to 0 (ignore very easy negatives)
        xs_neg = (p - self.clip).clamp(min=0)
        # For true negatives: down-weight by p_m^γ_neg
        loss_neg = (1 - targets) * (xs_neg ** self.gamma_neg) * torch.log((1 - xs_neg).clamp(min=1e-8))

        loss = -(loss_pos + loss_neg)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ──────────────────────────────────────────────────────────
# TASK 3 — DOCUMENT AGGREGATOR: Small Transformer Encoder
# ──────────────────────────────────────────────────────────

class DocumentAggregator(nn.Module):
    """
    Second-level model that aggregates chunk embeddings into a single
    document representation.

    WHY a Transformer (not bi-LSTM or simple attention)?
      • Bi-LSTM: recurrent, so position information is encoded
        sequentially. But document sections are not strictly sequential
        for classification — a signature at the end is equally as
        important as the header at the start.
      • Simple attention layer (weighted average): has no "interaction"
        between chunks. The weight of chunk i doesn't depend on chunk j.
      • Transformer: full pairwise attention means the model can learn
        that "a chunk with salutation + a chunk with signature = letter"
        holistically, capturing document-wide context.

    Architecture:
      Input:  (batch, num_chunks, hidden_size)   chunk [CLS] embeddings
              + a learnable [DOC_CLS] prepended
      Output: (batch, hidden_size)               [DOC_CLS] output
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 4,
        num_layers: int = 2,
        max_chunks: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Learnable [DOC_CLS] token — analogous to BERT's [CLS]
        # WHY learnable? It starts as a task-agnostic vector and is
        # trained to pool information from all chunk attention outputs.
        self.doc_cls_token = nn.Parameter(torch.randn(1, 1, hidden_size))

        # Positional encoding for chunks
        # WHY positional encoding?
        #   Chunk order matters (header before body before footer).
        #   Without positional encoding the Transformer is permutation-
        #   invariant and can't learn position-dependent importance.
        self.pos_embedding = nn.Embedding(max_chunks + 1, hidden_size)  # +1 for DOC_CLS

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True,  # (batch, seq, dim) convention
            norm_first=True,   # Pre-LN: more stable training than Post-LN
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        chunk_embeddings: torch.Tensor,   # (B, num_chunks, hidden_size)
        num_chunks: torch.Tensor,          # (B,) actual chunk counts (rest are padding)
    ) -> torch.Tensor:
        """
        Returns:
            doc_embedding: (B, hidden_size)
        """
        B, N, H = chunk_embeddings.shape

        # Prepend [DOC_CLS] token
        doc_cls = self.doc_cls_token.expand(B, 1, H)          # (B, 1, H)
        seq = torch.cat([doc_cls, chunk_embeddings], dim=1)   # (B, N+1, H)

        # Add positional embeddings
        positions = torch.arange(N + 1, device=seq.device).unsqueeze(0)  # (1, N+1)
        seq = seq + self.pos_embedding(positions)

        # Build key-padding mask:
        #   True  = position is MASKED (padding chunk → ignore)
        #   False = position is real
        # [DOC_CLS] at position 0 is always real (False).
        # Chunks beyond num_chunks[i] are padding (True).
        pad_mask = torch.ones(B, N + 1, dtype=torch.bool, device=seq.device)
        pad_mask[:, 0] = False  # DOC_CLS always unmasked
        for i in range(B):
            real_end = num_chunks[i].item() + 1   # +1 for DOC_CLS offset
            pad_mask[i, 1:int(real_end)] = False  # real chunks unmasked

        out = self.transformer(seq, src_key_padding_mask=pad_mask)  # (B, N+1, H)
        doc_embedding = self.norm(out[:, 0, :])                     # take DOC_CLS output
        return doc_embedding


# ──────────────────────────────────────────────────────────
# FULL MODEL: LayoutLMv3 + Aggregator + Classifier
# ──────────────────────────────────────────────────────────

class HierarchicalDocumentClassifier(nn.Module):
    """
    End-to-end hierarchical multi-label document classifier.

    Pipeline for a single document:
      1. Split into overlapping chunks (done in DataLoader).
      2. Each chunk is independently encoded by LayoutLMv3.
         (The SAME LayoutLMv3 weights are used for ALL chunks —
          weight sharing reduces parameters and enables the encoder
          to generalize across document positions.)
      3. [CLS] embeddings from all chunks are fed to DocumentAggregator.
      4. [DOC_CLS] output → Linear(768→4) → Sigmoid → multi-hot predictions.

    WHY shared weights across chunks?
      • Parameter efficiency: one 125M-param LayoutLMv3 handles all
        chunks, not N separate models.
      • Consistency: every chunk is encoded in the same semantic space,
        making aggregation meaningful.
      • Pre-training alignment: LayoutLMv3 was pre-trained on single
        document segments, so reusing it for each chunk respects the
        distribution it was trained on.
    """

    def __init__(self, config: dict):
        super().__init__()
        model_cfg = config["model"]

        # ── LayoutLMv3 base encoder ───────────────────────────────────
        self.layoutlmv3 = LayoutLMv3Model.from_pretrained(
            model_cfg["base_model"],
        )
        hidden_size = model_cfg["hidden_size"]

        # ── Document-level aggregator ─────────────────────────────────
        self.aggregator = DocumentAggregator(
            hidden_size=hidden_size,
            num_heads=model_cfg["aggregator_heads"],
            num_layers=model_cfg["aggregator_layers"],
            max_chunks=model_cfg["max_chunks"],
            dropout=model_cfg["dropout"],
        )

        # ── Classification head ───────────────────────────────────────
        # WHY Dropout before Linear?
        #   Prevents the classifier from over-fitting to a single feature.
        #   Especially important since the aggregator is small (2-layer)
        #   and may memorize training set patterns.
        self.dropout = nn.Dropout(model_cfg["dropout"])
        self.classifier = nn.Linear(hidden_size, model_cfg["num_labels"])

        # ── Loss function ─────────────────────────────────────────────
        self.loss_fn = AsymmetricFocalLoss(
            gamma_pos=0.0,   # positives: no focusing (they're already rare)
            gamma_neg=4.0,   # negatives: heavy focusing on hard examples
            clip=0.05,
        )

        logger.info(
            f"Model initialized: LayoutLMv3 ({self._count_params(self.layoutlmv3)/1e6:.1f}M params) "
            f"+ Aggregator ({self._count_params(self.aggregator)/1e6:.3f}M params)"
        )

    @staticmethod
    def _count_params(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    def encode_chunks(
        self,
        input_ids: torch.Tensor,      # (B, max_chunks, seq_len)
        attention_mask: torch.Tensor,  # (B, max_chunks, seq_len)
        bbox: torch.Tensor,            # (B, max_chunks, seq_len, 4)
        pixel_values: torch.Tensor,    # (B, max_chunks, 3, H, W)
    ) -> torch.Tensor:
        """
        Encode all chunks independently using the SHARED LayoutLMv3 encoder.

        WHY process chunk-by-chunk in a loop vs reshaping and batching?
          Reshaping to (B*max_chunks, seq_len) and doing one forward pass
          is faster but requires B*max_chunks to fit in GPU memory.
          For B=4, max_chunks=8: 32 simultaneous LayoutLMv3 forward
          passes would OOM most GPUs. The loop uses B=4 at a time.

        Returns:
          chunk_embeddings: (B, max_chunks, hidden_size)
        """
        B, max_chunks, seq_len = input_ids.shape
        H = self.layoutlmv3.config.hidden_size
        chunk_embeddings = torch.zeros(B, max_chunks, H, device=input_ids.device)

        for c in range(max_chunks):
            # Extract slice for chunk c across the batch
            out = self.layoutlmv3(
                input_ids=input_ids[:, c, :],           # (B, seq_len)
                attention_mask=attention_mask[:, c, :],  # (B, seq_len)
                bbox=bbox[:, c, :, :],                   # (B, seq_len, 4)
                pixel_values=pixel_values[:, c, :, :, :], # (B, 3, H, W)
                return_dict=True,
            )
            # [CLS] token is at position 0
            # WHY [CLS]? It is pre-trained to aggregate the full sequence
            # context — it's the canonical "sentence embedding" position
            # for BERT-style models.
            chunk_embeddings[:, c, :] = out.last_hidden_state[:, 0, :]

        return chunk_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        num_chunks: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Args:
            input_ids:      (B, max_chunks, seq_len)
            attention_mask: (B, max_chunks, seq_len)
            bbox:           (B, max_chunks, seq_len, 4)
            pixel_values:   (B, max_chunks, 3, H, W)
            num_chunks:     (B,)
            labels:         (B, num_labels) float multi-hot, or None at inference

        Returns:
            (loss, logits) where loss=None at inference time
        """
        # Step 1: Encode all chunks → (B, max_chunks, hidden_size)
        chunk_embeddings = self.encode_chunks(
            input_ids, attention_mask, bbox, pixel_values
        )

        # Step 2: Aggregate chunks → (B, hidden_size)
        doc_embedding = self.aggregator(chunk_embeddings, num_chunks)

        # Step 3: Classify
        logits = self.classifier(self.dropout(doc_embedding))  # (B, num_labels)

        # Step 4: Compute loss (training/eval only)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return loss, logits

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        num_chunks: torch.Tensor,
        threshold: float = 0.5,
    ) -> dict:
        """
        Inference method: returns a dict with probabilities and labels.

        WHY threshold=0.5?
          After sigmoid, 0.5 is the natural decision boundary. In
          practice you may tune this on a held-out validation set —
          a lower threshold increases recall (useful when missing a
          class label is costly), a higher threshold increases precision.
        """
        self.eval()
        with torch.no_grad():
            _, logits = self.forward(
                input_ids, attention_mask, bbox, pixel_values, num_chunks
            )
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).int()

        label_names = ["letter", "form", "email", "resume"]
        result = {
            "probabilities": {
                label_names[i]: float(probs[0, i]) for i in range(4)
            },
            "predicted_labels": [
                label_names[i] for i in range(4) if preds[0, i] == 1
            ],
        }
        return result


# ──────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    with open("../config.yaml") as f:
        cfg = yaml.safe_load(f)

    model = HierarchicalDocumentClassifier(cfg)
    B, C, S = 2, 3, 412  # batch=2, chunks=3, seq_len=412

    dummy = {
        "input_ids":      torch.randint(0, 1000, (B, C, S)),
        "attention_mask": torch.ones(B, C, S, dtype=torch.long),
        "bbox":           torch.randint(0, 1000, (B, C, S, 4)),
        "pixel_values":   torch.randn(B, C, 3, 224, 224),
        "num_chunks":     torch.tensor([3, 2]),
        "labels":         torch.tensor([[1., 0., 0., 0.], [0., 1., 1., 0.]]),
    }
    loss, logits = model(**dummy)
    print(f"Loss: {loss.item():.4f} | Logits shape: {logits.shape}")
    print(f"Probs: {torch.sigmoid(logits)}")
