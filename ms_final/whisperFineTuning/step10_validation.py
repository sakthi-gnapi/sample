# step10_validate.py
# Step 10: Validate During Training — track validation loss + WER,
#          save best checkpoint, early stopping.
#
# Input:
#   model         : PeftModel
#   val_dataloader: DataLoader     — batches of (audio_features, labels, raw_texts)
#   processor     : WhisperProcessor
#   optimizer     : AdamW
#   config        : WhisperFinetuneConfig
#   checkpoint_dir: str
#   current_step  : int
#
# Output:
#   val_loss      : float   — mean CE loss over validation set
#   val_wer       : float   — word error rate over validation set
#   improved      : bool    — whether this checkpoint is the new best
#   should_stop   : bool    — whether early stopping threshold was hit
from torch.cuda.amp import GradScaler
import os
import json
import torch
import numpy as np
from dataclasses import dataclass
from jiwer import wer as compute_wer
from peft import PeftModel
from transformers import WhisperProcessor
from torch.utils.data import DataLoader
from torch.optim import AdamW


# ---------------------------------------------------------------------------
# Early stopping state — carried across validation calls
# ---------------------------------------------------------------------------

@dataclass
class EarlyStoppingState:
    """
    Tracks best metric and patience counter across validation calls.

    Args:
        patience        : How many validations to wait for improvement
                          before triggering early stop.
        min_delta       : Minimum change in metric to count as improvement.
        best_metric     : Best WER seen so far (lower is better).
        counter         : Steps since last improvement.
        should_stop     : Set to True when patience is exhausted.
    """
    patience    : int   = 5
    min_delta   : float = 1e-4
    best_metric : float = float("inf")   # WER — lower is better
    counter     : int   = 0
    should_stop : bool  = False

    def step(self, current_wer: float) -> bool:
        """
        Call once per validation. Returns True if metric improved.
        """
        improved = current_wer < (self.best_metric - self.min_delta)

        if improved:
            self.best_metric = current_wer
            self.counter     = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return improved


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    model     : PeftModel,
    optimizer : AdamW,
    scaler    : GradScaler,        # ← add
    step      : int,
    metrics   : dict,              # ← replace val_loss + val_wer
    save_dir  : str,               # ← rename from checkpoint_dir
    tag       : str,
) -> None:
    path = os.path.join(save_dir, tag)
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    torch.save({
        "optimizer": optimizer.state_dict(),
        "scaler"   : scaler.state_dict(),    # ← add
        "step"     : step,
        "metrics"  : metrics,
    }, os.path.join(path, "trainer_state.pt"))
    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump({"step": step, **metrics}, f, indent=2)


def load_best_checkpoint_metadata(checkpoint_dir: str) -> dict:
    """
    Read metadata.json from the best checkpoint without loading weights.
    Useful for logging at end of training.
    """
    meta_path = os.path.join(checkpoint_dir, "best", "metadata.json")
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# WER computation
# ---------------------------------------------------------------------------

def decode_predictions(
    model    : PeftModel,
    features : torch.Tensor,       # (batch, 80, 3000)
    processor: WhisperProcessor,
    device   : str,
) -> list[str]:
    """
    Greedy decode a batch of audio features → transcript strings.
    No teacher forcing — pure autoregressive generation.
    Used during validation only (no gradients).
    """
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features=features.to(device),
            forced_decoder_ids=processor.get_decoder_prompt_ids(
                language="en",
                task="transcribe",
            ),
        )
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Main validation function
# ---------------------------------------------------------------------------

# Remove device from signature entirely
def validate(
    model          : PeftModel,
    val_dataloader : DataLoader,
    processor      : WhisperProcessor,
    optimizer      : AdamW,
    scaler         : GradScaler,           # add to match train.py
    early_stopping : EarlyStoppingState,
    checkpoint_dir : str,
    current_step   : int,
) -> tuple[float, float, bool, bool]:

    model.eval()
    device = next(model.parameters()).device   # always inferred, no parameter needed
    """
    Run full validation pass. Computes loss + WER, saves best checkpoint,
    updates early stopping state.

    val_dataloader must yield batches of:
        {
            "input_features": torch.Tensor (batch, 80, 3000),
            "labels"        : torch.Tensor (batch, seq_len),   pad=-100
            "raw_texts"     : list[str]                        ground truth strings
        }

    Returns:
        val_loss    : float — mean CE loss over full val set
        val_wer     : float — WER over full val set (0.0 = perfect)
        improved    : bool  — True if this is the new best checkpoint
        should_stop : bool  — True if early stopping triggered
    """


    all_losses      : list[float] = []
    all_predictions : list[str]   = []
    all_references  : list[str]   = []

    with torch.no_grad():
        for batch in val_dataloader:

            features  = batch["input_features"].to(device)  # (B, 80, 3000)
            labels    = batch["labels"].to(device)           # (B, seq_len)
            raw_texts = batch["raw_texts"]                   # list[str]

            # ── Validation loss ───────────────────────────────────────────────
            # Same forward pass as training but no backward.
            # Labels already have pad=-100 from the DataLoader collator.
            outputs   = model(
                input_features=features,
                labels=labels,
                return_dict=True,
            )
            all_losses.append(outputs.loss.item())

            # ── Greedy decode for WER ─────────────────────────────────────────
            # Teacher forcing (labels) is NOT used here.
            # The model generates autoregressively from scratch — this reflects
            # true inference quality, not just next-token accuracy.
            predictions = decode_predictions(model, features, processor, device)

            all_predictions.extend(predictions)
            all_references.extend(raw_texts)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    val_loss = float(np.mean(all_losses))

    # jiwer.wer handles normalization (lowercase, strip punctuation) internally
    val_wer  = compute_wer(all_references, all_predictions)

    # ── Early stopping + checkpoint ───────────────────────────────────────────
    improved = early_stopping.step(val_wer)

    if improved:
        save_checkpoint(
            model          = model,
            optimizer      = optimizer,
            step           = current_step,
            val_loss       = val_loss,
            val_wer        = val_wer,
            checkpoint_dir = checkpoint_dir,
            tag            = "best",
        )

    # Always save the latest checkpoint regardless of improvement
    save_checkpoint(
        model          = model,
        optimizer      = optimizer,
        step           = current_step,
        val_loss       = val_loss,
        val_wer        = val_wer,
        checkpoint_dir = checkpoint_dir,
        tag            = "latest",
    )

    return val_loss, val_wer, improved, early_stopping.should_stop